import json

import httpx
import pytest
import tenacity

from google import genai
from google.genai import errors

from app.services import llm as llm_module


REAL_CLIENT = genai.Client


SUCCESS_RESPONSE = {
    "candidates": [
        {
            "content": {
                "parts": [
                    {"text": "Test answer"}
                ],
                "role": "model",
            },
            "finishReason": "STOP",
        }
    ]
}


def error_response(code):

    statuses = {
        400: "INVALID_ARGUMENT",
        401: "UNAUTHENTICATED",
        403: "PERMISSION_DENIED",
        404: "NOT_FOUND",
        429: "RESOURCE_EXHAUSTED",
        500: "INTERNAL",
        502: "UNAVAILABLE",
        503: "UNAVAILABLE",
        504: "DEADLINE_EXCEEDED",
    }

    return {
        "error": {
            "code": code,
            "message": "Simulated provider error",
            "status": statuses[code],
        }
    }


@pytest.fixture
def transport_client(monkeypatch):

    monkeypatch.setenv(
        "ALLOW_EXTERNAL_GENERATION", "true"
    )

    monkeypatch.setenv(
        "GEMINI_API_KEY",
        "fake-transport-test-key",
    )

    monkeypatch.setenv(
        "GEMINI_MODEL",
        "test-gemini-model",
    )

    monkeypatch.setenv(
        "GOOGLE_GENAI_USE_VERTEXAI",
        "false",
    )

    # Disable real waiting during retry tests.
    monkeypatch.setattr(
        tenacity.nap.time,
        "sleep",
        lambda seconds: None,
    )

    clients = []

    def create_client(
        response_sequence,
        success_payload=None,
    ):

        requests = []
        sequence = list(response_sequence)

        def handler(request):

            requests.append(request)

            index = len(requests) - 1

            if index >= len(sequence):
                pytest.fail(
                    "Unexpected extra HTTP attempt."
                )

            outcome = sequence[index]

            if outcome == "connect_error":

                raise httpx.ConnectError(
                    "Simulated connection failure",
                    request=request,
                )

            if outcome == 200:

                payload = (
                    success_payload
                    if success_payload is not None
                    else SUCCESS_RESPONSE
                )

            else:
                payload = error_response(outcome)

            return httpx.Response(
                status_code=outcome,
                json=payload,
                request=request,
            )

        http_client = httpx.Client(
            transport=httpx.MockTransport(
                handler
            ),
            trust_env=False,
        )

        def client_factory(**kwargs):

            options = kwargs["http_options"]

            options.httpx_client = http_client

            client = REAL_CLIENT(
                api_key=kwargs["api_key"],
                vertexai=False,
                http_options=options,
            )

            clients.append(
                (client, http_client)
            )

            return client

        monkeypatch.setattr(
            llm_module.genai,
            "Client",
            client_factory,
        )

        service = llm_module.GeminiLLM()

        return service, requests

    yield create_client

    for client, http_client in clients:

        try:
            client.close()
        finally:
            http_client.close()


# ==========================================
# SUCCESS AND RETRY RECOVERY
# ==========================================


@pytest.mark.parametrize(
    "sequence",
    [
        [200],
        [503, 200],
        [503, 503, 200],
        [500, 200],
        [502, 200],
        [504, 200],
    ],
)
def test_success_and_retry_recovery(
    transport_client,
    sequence,
):

    service, requests = transport_client(
        sequence
    )

    answer = service.generate(
        "Synthetic test question"
    )

    assert answer == "Test answer"

    assert len(requests) == len(sequence)


# ==========================================
# RETRY EXHAUSTION
# ==========================================


def test_persistent_server_error(
    transport_client,
):

    service, requests = transport_client(
        [503, 503, 503]
    )

    with pytest.raises(
        errors.ServerError
    ) as captured:

        service.generate(
            "Synthetic test question"
        )

    assert captured.value.code == 503

    assert len(requests) == 3


# ==========================================
# NON-RETRYABLE CLIENT ERRORS
# ==========================================


@pytest.mark.parametrize(
    "code",
    [400, 401, 403, 404, 429],
)
def test_client_error_not_retried(
    transport_client,
    code,
):

    service, requests = transport_client(
        [code]
    )

    with pytest.raises(
        errors.ClientError
    ) as captured:

        service.generate(
            "Synthetic test question"
        )

    assert captured.value.code == code

    assert len(requests) == 1


# ==========================================
# TRANSIENT NETWORK ERROR
# ==========================================


def test_connection_error_recovery(
    transport_client,
):

    service, requests = transport_client(
        ["connect_error", 200]
    )

    answer = service.generate(
        "Synthetic test question"
    )

    assert answer == "Test answer"

    assert len(requests) == 2


# ==========================================
# STRUCTURED JSON GENERATION
# ==========================================


def test_structured_json_transport(
    transport_client,
):

    expected = {
        "evidence_status": "sufficient",
        "reason": "Evidence exists.",
        "answer": "Test answer [S1].",
        "citation_ids": ["S1"],
    }

    payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                expected
                            )
                        }
                    ],
                    "role": "model",
                },
                "finishReason": "STOP",
            }
        ]
    }

    service, requests = transport_client(
        [200],
        success_payload=payload,
    )

    answer = service.generate(
        "Synthetic test question",
        system_instruction="Use evidence.",
        json_mode=True,
    )

    assert json.loads(answer) == expected

    assert len(requests) == 1

    request_body = json.loads(
        requests[0].content
    )

    assert request_body[
        "generationConfig"
    ]["responseMimeType"] == "application/json"
