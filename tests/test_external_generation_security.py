from unittest.mock import Mock, patch

import pytest

from app.services.llm import (
    GeminiLLM,
    ExternalGenerationDisabled,
    external_generation_enabled,
)


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setenv(
        "GEMINI_API_KEY",
        "synthetic-test-key",
    )
    monkeypatch.setenv(
        "GEMINI_MODEL",
        "synthetic-test-model",
    )

    with patch("app.services.llm.genai.Client") as client:
        instance = GeminiLLM()
        yield instance, client.return_value


def test_external_generation_disabled_by_default(
    monkeypatch, service
):
    monkeypatch.delenv(
        "ALLOW_EXTERNAL_GENERATION",
        raising=False,
    )

    instance, client = service

    assert external_generation_enabled() is False

    with pytest.raises(
        ExternalGenerationDisabled,
        match="External AI generation is disabled",
    ):
        instance.generate("Synthetic question")

    client.models.generate_content.assert_not_called()


@pytest.mark.parametrize(
    "value",
    ["false", "", "0", "yes", "invalid"],
)
def test_invalid_permission_fails_closed(
    monkeypatch, service, value
):
    monkeypatch.setenv(
        "ALLOW_EXTERNAL_GENERATION", value
    )

    instance, client = service

    with pytest.raises(ExternalGenerationDisabled):
        instance.generate("Synthetic question")

    client.models.generate_content.assert_not_called()


def test_explicit_permission_allows_generation(
    monkeypatch, service
):
    monkeypatch.setenv(
        "ALLOW_EXTERNAL_GENERATION", "true"
    )

    instance, client = service

    client.models.generate_content.return_value = Mock(
        text="Synthetic answer"
    )

    assert instance.generate(
        "Synthetic question"
    ) == "Synthetic answer"

    client.models.generate_content.assert_called_once()


def test_permission_revocation_blocks_generation(
    monkeypatch, service
):
    monkeypatch.setenv(
        "ALLOW_EXTERNAL_GENERATION", "true"
    )

    instance, client = service

    monkeypatch.setenv(
        "ALLOW_EXTERNAL_GENERATION", "false"
    )

    with pytest.raises(ExternalGenerationDisabled):
        instance.generate("Synthetic question")

    client.models.generate_content.assert_not_called()


def test_api_returns_403_when_generation_disabled():
    from fastapi import HTTPException
    from app.api.schemas import AskRequest
    from app.api.routes import ask_question

    with patch("app.api.routes.RAGService") as rag:
        rag.return_value.ask.side_effect = (
            ExternalGenerationDisabled(
                "External AI generation is disabled."
            )
        )

        with pytest.raises(HTTPException) as captured:
            ask_question(
                AskRequest(
                    question="Synthetic question",
                    top_k=1,
                )
            )

        assert captured.value.status_code == 403
        assert "disabled" in captured.value.detail


def test_formatter_excludes_sensitive_exception_details():
    import logging
    import sys

    from app.core.observability import JSONFormatter

    marker = "SYNTHETIC_PRIVATE_EXCEPTION_CONTENT"

    try:
        raise RuntimeError(marker)
    except RuntimeError:
        record = logging.LogRecord(
            name="app.security",
            level=logging.ERROR,
            pathname="synthetic.py",
            lineno=1,
            msg="Operation failed",
            args=(),
            exc_info=sys.exc_info(),
        )

    formatted = JSONFormatter().format(record)

    assert marker not in formatted
    assert "RuntimeError" in formatted
    assert "Operation failed" in formatted
