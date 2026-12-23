import asyncio
import json
import logging
import uuid

import httpx
import pytest

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from app.core.middleware import (
    RequestTracingMiddleware,
)

from app.core.observability import (
    JSONFormatter,
    configure_logging,
    request_id_context,
)


@pytest.fixture
def application():

    app = FastAPI()

    app.add_middleware(
        RequestTracingMiddleware
    )

    @app.get("/test")
    def test_endpoint():

        return {
            "request_id": request_id_context.get()
        }

    @app.get("/delayed")
    async def delayed_endpoint():

        before = request_id_context.get()

        await asyncio.sleep(0.01)

        after = request_id_context.get()

        return {
            "before": before,
            "after": after,
        }

    @app.get("/unavailable")
    def unavailable():

        raise HTTPException(
            status_code=503,
            detail="Service unavailable.",
        )

    @app.get("/crash")
    def crash():

        raise RuntimeError(
            "PRIVATE_EXCEPTION_CONTENT"
        )

    return app


@pytest.fixture
def client(application):

    with TestClient(application) as client:

        yield client


@pytest.fixture
def records():

    logger = logging.getLogger(
        "app.core.middleware"
    )

    captured = []

    class CaptureHandler(logging.Handler):

        def emit(self, record):

            captured.append(record)

    handler = CaptureHandler()

    original_level = logger.level

    logger.setLevel(logging.INFO)

    logger.addHandler(handler)

    try:

        yield captured

    finally:

        logger.removeHandler(handler)

        logger.setLevel(original_level)


def test_request_id_header(client):

    response = client.get("/test")

    assert response.status_code == 200

    request_id = response.headers[
        "x-request-id"
    ]

    assert len(request_id) == 32

    assert uuid.UUID(
        request_id
    ).version == 4


def test_request_ids_are_unique(client):

    ids = {
        client.get("/test").headers[
            "x-request-id"
        ]
        for _ in range(10)
    }

    assert len(ids) == 10


def test_client_request_id_is_ignored(client):

    response = client.get(
        "/test",
        headers={
            "X-Request-ID": "untrusted-id"
        },
    )

    assert response.headers[
        "x-request-id"
    ] != "untrusted-id"


def test_sync_endpoint_context(client):

    response = client.get("/test")

    assert response.json()[
        "request_id"
    ] == response.headers[
        "x-request-id"
    ]


def test_concurrent_request_isolation(
    application,
):

    async def run():

        transport = httpx.ASGITransport(
            app=application
        )

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:

            responses = await asyncio.gather(
                *[
                    client.get("/delayed")
                    for _ in range(20)
                ]
            )

        ids = set()

        for response in responses:

            assert response.status_code == 200

            request_id = response.headers[
                "x-request-id"
            ]

            body = response.json()

            assert body["before"] == request_id

            assert body["after"] == request_id

            ids.add(request_id)

        assert len(ids) == 20

    asyncio.run(run())


def test_not_found_request_id(client):

    response = client.get("/missing")

    assert response.status_code == 404

    assert "x-request-id" in response.headers


def test_service_unavailable_request_id(client):

    response = client.get("/unavailable")

    assert response.status_code == 503

    assert "x-request-id" in response.headers


@pytest.mark.parametrize(
    "path,status,level,route",
    [
        (
            "/test",
            200,
            logging.INFO,
            "/test",
        ),
        (
            "/missing",
            404,
            logging.WARNING,
            "unmatched",
        ),
        (
            "/unavailable",
            503,
            logging.ERROR,
            "/unavailable",
        ),
    ],
)
def test_http_log_classification(
    client,
    records,
    path,
    status,
    level,
    route,
):

    response = client.get(path)

    record = records[-1]

    assert response.status_code == status

    assert record.status_code == status

    assert record.levelno == level

    assert record.route == route

    assert record.duration_ms >= 0

    assert record.method == "GET"

    assert record.event == (
        "http_request_completed"
    )


def test_log_request_correlation(
    client,
    records,
):

    payloads = []

    class JSONCapture(logging.Handler):

        def emit(self, record):

            payloads.append(
                json.loads(
                    self.format(record)
                )
            )

    logger = logging.getLogger(
        "app.core.middleware"
    )

    handler = JSONCapture()

    handler.setFormatter(JSONFormatter())

    logger.addHandler(handler)

    try:

        response = client.get("/test")

    finally:

        logger.removeHandler(handler)

    assert payloads[-1][
        "request_id"
    ] == response.headers[
        "x-request-id"
    ]


def test_query_parameters_not_logged(
    client,
    records,
):

    client.get(
        "/test?secret=PRIVATE_QUERY_CONTENT"
    )

    formatted = JSONFormatter().format(
        records[-1]
    )

    assert "PRIVATE_QUERY_CONTENT" not in formatted


def test_unmatched_path_not_logged(
    client,
    records,
):

    client.get("/PRIVATE_PATH_CONTENT")

    formatted = JSONFormatter().format(
        records[-1]
    )

    assert "PRIVATE_PATH_CONTENT" not in formatted

    assert records[-1].route == "unmatched"


def test_json_formatter():

    record = logging.LogRecord(
        name="app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Test event",
        args=(),
        exc_info=None,
    )

    record.event = "test_event"

    record.duration_ms = 12.5

    token = request_id_context.set(
        "test-request-id"
    )

    try:

        payload = json.loads(
            JSONFormatter().format(record)
        )

    finally:

        request_id_context.reset(token)

    assert payload["level"] == "INFO"

    assert payload["logger"] == "app.test"

    assert payload["message"] == "Test event"

    assert payload["request_id"] == (
        "test-request-id"
    )

    assert payload["event"] == "test_event"

    assert payload["duration_ms"] == 12.5

    assert "timestamp" in payload


def test_formatter_excludes_unknown_fields():

    record = logging.LogRecord(
        name="app.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Safe message",
        args=(),
        exc_info=None,
    )

    record.api_key = "PRIVATE_API_KEY"

    record.prompt = "PRIVATE_PROMPT"

    record.document_content = (
        "PRIVATE_DOCUMENT"
    )

    output = JSONFormatter().format(record)

    assert "PRIVATE_API_KEY" not in output

    assert "PRIVATE_PROMPT" not in output

    assert "PRIVATE_DOCUMENT" not in output


def test_formatter_excludes_exception_details():

    try:

        raise RuntimeError(
            "PRIVATE_EXCEPTION_CONTENT"
        )

    except RuntimeError:

        import sys

        record = logging.LogRecord(
            name="app.test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="Operation failed",
            args=(),
            exc_info=sys.exc_info(),
        )

    output = JSONFormatter().format(record)

    payload = json.loads(output)

    assert payload["exception_type"] == (
        "RuntimeError"
    )

    assert "PRIVATE_EXCEPTION_CONTENT" not in output

    assert "Traceback" not in output


def test_logging_configuration_is_idempotent():

    configure_logging()

    configure_logging()

    handlers = [
        handler
        for handler in logging.getLogger(
            "app"
        ).handlers
        if getattr(
            handler,
            "_documind_handler",
            False,
        )
    ]

    assert len(handlers) == 1


def test_context_cleanup(application):

    async def run():

        token = request_id_context.set(
            "outer-context"
        )

        try:

            transport = httpx.ASGITransport(
                app=application
            )

            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://test",
            ) as client:

                await client.get("/test")

                assert request_id_context.get() == (
                    "outer-context"
                )

        finally:

            request_id_context.reset(token)

    asyncio.run(run())


def test_context_cleanup_after_exception(
    application,
    records,
):

    async def run():

        token = request_id_context.set(
            "outer-context"
        )

        try:

            transport = httpx.ASGITransport(
                app=application
            )

            async with httpx.AsyncClient(
                transport=transport,
                base_url="http://test",
            ) as client:

                with pytest.raises(RuntimeError):

                    await client.get("/crash")

                assert request_id_context.get() == (
                    "outer-context"
                )

        finally:

            request_id_context.reset(token)

    asyncio.run(run())

    record = records[-1]

    assert record.status_code == 500

    assert record.levelno == logging.ERROR

    assert record.error_type == "RuntimeError"

    assert "PRIVATE_EXCEPTION_CONTENT" not in (
        JSONFormatter().format(record)
    )
