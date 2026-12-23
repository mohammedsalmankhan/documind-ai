import logging

from unittest.mock import MagicMock

import pytest

from google.genai import errors

from app.services.llm import (
    GeminiLLM,
    build_http_options,
)


@pytest.fixture
def llm_client(monkeypatch):

    monkeypatch.setenv(
        "GEMINI_API_KEY",
        "fake-test-api-key",
    )

    monkeypatch.setenv(
        "GEMINI_MODEL",
        "test-gemini-model",
    )

    client = MagicMock()

    constructor = MagicMock(
        return_value=client
    )

    monkeypatch.setattr(
        "app.services.llm.genai.Client",
        constructor,
    )

    llm = GeminiLLM()

    return llm, client, constructor


# ==========================================
# CONFIGURATION TESTS
# ==========================================


def test_retry_attempts():

    options = build_http_options()

    assert options.retry_options.attempts == 3


def test_retry_status_codes():

    options = build_http_options()

    assert options.retry_options.http_status_codes == [
        500, 502, 503, 504
    ]


def test_rate_limit_not_retried():

    options = build_http_options()

    assert 429 not in (
        options.retry_options.http_status_codes
    )


def test_retry_backoff_configuration():

    options = build_http_options()

    retry = options.retry_options

    assert retry.initial_delay == 2.0
    assert retry.max_delay == 10.0
    assert retry.exp_base == 2.0
    assert retry.jitter == 0.5


def test_request_timeout():

    options = build_http_options()

    assert options.timeout == 30_000


def test_client_receives_http_options(llm_client):

    llm, client, constructor = llm_client

    kwargs = constructor.call_args.kwargs

    assert kwargs["api_key"] == "fake-test-api-key"

    assert (
        kwargs["http_options"].retry_options.attempts
        == 3
    )

    assert llm.client is client


# ==========================================
# ENVIRONMENT VALIDATION TESTS
# ==========================================


def test_missing_api_key(monkeypatch):

    monkeypatch.delenv(
        "GEMINI_API_KEY",
        raising=False,
    )

    with pytest.raises(
        ValueError,
        match="API key is missing",
    ):
        GeminiLLM()


def test_missing_model(monkeypatch):

    monkeypatch.setenv(
        "GEMINI_API_KEY",
        "fake-test-api-key",
    )

    monkeypatch.delenv(
        "GEMINI_MODEL",
        raising=False,
    )

    with pytest.raises(
        ValueError,
        match="model is missing",
    ):
        GeminiLLM()


# ==========================================
# GENERATION TESTS
# ==========================================


def test_successful_generation(llm_client):

    llm, client, _ = llm_client

    client.models.generate_content.return_value.text = (
        "Generated answer"
    )

    result = llm.generate("Test question")

    assert result == "Generated answer"

    client.models.generate_content.assert_called_once()


def test_generation_configuration(llm_client):

    llm, client, _ = llm_client

    client.models.generate_content.return_value.text = (
        "Generated answer"
    )

    llm.generate(
        "Test question",
        system_instruction="Use document evidence.",
    )

    kwargs = (
        client.models.generate_content.call_args.kwargs
    )

    assert kwargs["model"] == "test-gemini-model"

    assert kwargs["contents"] == "Test question"

    config = kwargs["config"]

    assert config.temperature == 0.2
    assert config.max_output_tokens == 2048

    assert config.system_instruction == (
        "Use document evidence."
    )


def test_json_generation_mode(llm_client):

    llm, client, _ = llm_client

    client.models.generate_content.return_value.text = (
        '{"answer": "Test"}'
    )

    llm.generate(
        "Test question",
        json_mode=True,
    )

    config = (
        client.models.generate_content
        .call_args.kwargs["config"]
    )

    assert config.response_mime_type == (
        "application/json"
    )


def test_normal_generation_mode(llm_client):

    llm, client, _ = llm_client

    client.models.generate_content.return_value.text = (
        "Generated answer"
    )

    llm.generate("Test question")

    config = (
        client.models.generate_content
        .call_args.kwargs["config"]
    )

    assert config.response_mime_type is None


@pytest.mark.parametrize(
    "prompt",
    ["", "   "],
)
def test_empty_prompt(llm_client, prompt):

    llm, client, _ = llm_client

    with pytest.raises(
        ValueError,
        match="Prompt cannot be empty",
    ):
        llm.generate(prompt)

    client.models.generate_content.assert_not_called()


@pytest.mark.parametrize(
    "response_text",
    [None, ""],
)
def test_empty_provider_response(
    llm_client,
    response_text,
):

    llm, client, _ = llm_client

    client.models.generate_content.return_value.text = (
        response_text
    )

    with pytest.raises(
        RuntimeError,
        match="Gemini returned no text",
    ):
        llm.generate("Test question")


# ==========================================
# ERROR PROPAGATION TESTS
# ==========================================


def make_provider_error(error_class, code):

    return error_class(
        code,
        {
            "error": {
                "code": code,
                "message": "Simulated provider error",
                "status": "SIMULATED_ERROR",
            }
        },
    )


@pytest.mark.parametrize(
    "code",
    [500, 502, 503, 504],
)
def test_server_error_propagation(
    llm_client,
    code,
):

    llm, client, _ = llm_client

    error = make_provider_error(
        errors.ServerError,
        code,
    )

    client.models.generate_content.side_effect = (
        error
    )

    with pytest.raises(
        errors.ServerError
    ) as captured:

        llm.generate("Test question")

    assert captured.value is error

    # The SDK owns retries. No outer retry loop.
    client.models.generate_content.assert_called_once()


@pytest.mark.parametrize(
    "code",
    [400, 401, 403, 404, 429],
)
def test_client_error_propagation(
    llm_client,
    code,
):

    llm, client, _ = llm_client

    error = make_provider_error(
        errors.ClientError,
        code,
    )

    client.models.generate_content.side_effect = (
        error
    )

    with pytest.raises(
        errors.ClientError
    ) as captured:

        llm.generate("Test question")

    assert captured.value is error

    client.models.generate_content.assert_called_once()


# ==========================================
# SAFE LOGGING TESTS
# ==========================================


def test_success_logging(llm_client, caplog):

    llm, client, _ = llm_client

    client.models.generate_content.return_value.text = (
        "Private generated answer"
    )

    with caplog.at_level(
        logging.INFO,
        logger="app.services.llm",
    ):

        llm.generate("Private document contents")

    assert "Gemini generation completed" in caplog.text
    assert "latency_seconds=" in caplog.text

    assert "Private document contents" not in caplog.text
    assert "Private generated answer" not in caplog.text
    assert "fake-test-api-key" not in caplog.text


def test_error_logging(llm_client, caplog):

    llm, client, _ = llm_client

    client.models.generate_content.side_effect = (
        make_provider_error(
            errors.ServerError,
            503,
        )
    )

    with caplog.at_level(
        logging.WARNING,
        logger="app.services.llm",
    ):

        with pytest.raises(errors.ServerError):

            llm.generate(
                "Private document contents"
            )

    assert "Gemini generation failed" in caplog.text
    assert "status_code=503" in caplog.text

    assert "Private document contents" not in caplog.text
    assert "fake-test-api-key" not in caplog.text


@pytest.fixture(autouse=True)
def enable_external_generation_for_mocked_tests(monkeypatch):
    """Permit generation in this test module only."""
    monkeypatch.setenv(
        "ALLOW_EXTERNAL_GENERATION", "true"
    )
