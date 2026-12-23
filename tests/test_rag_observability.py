import json
import logging

from unittest.mock import Mock

import pytest

from langchain_core.documents import Document

from app.retrieval.vector_index import SearchResult

from app.services.rag import RAGService

from app.core.observability import (
    JSONFormatter,
    request_id_context,
)


QUESTION = "PRIVATE_USER_QUESTION"

DOCUMENT_ID = "a" * 64

DOCUMENT_CONTENT = "PRIVATE_DOCUMENT_CONTENT"

FILENAME = "PRIVATE_FILENAME.pdf"

ANSWER = "PRIVATE_GENERATED_ANSWER [S1]."


@pytest.fixture
def service():

    rag = RAGService.__new__(RAGService)

    rag.retriever = Mock()

    rag.llm = Mock()

    document = Document(
        page_content=DOCUMENT_CONTENT,
        metadata={
            "document_id": DOCUMENT_ID,
            "filename": FILENAME,
            "source": FILENAME,
            "page": 1,
            "chunk_id": 0,
        },
    )

    rag.retriever.search.return_value = [
        SearchResult(
            document=document,
            score=0.016,
        )
    ]

    rag.llm.generate.return_value = json.dumps({
        "evidence_status": "sufficient",
        "reason": "Evidence exists.",
        "answer": ANSWER,
        "citation_ids": ["S1"],
    })

    return rag


@pytest.fixture
def events():

    captured = []

    logger = logging.getLogger(
        "app.services.rag"
    )

    class CaptureHandler(logging.Handler):

        def emit(self, record):

            captured.append(
                json.loads(
                    self.format(record)
                )
            )

    handler = CaptureHandler()

    handler.setFormatter(JSONFormatter())

    original_level = logger.level

    logger.setLevel(logging.INFO)

    logger.addHandler(handler)

    try:

        yield captured

    finally:

        logger.removeHandler(handler)

        logger.setLevel(original_level)


def event_names(events):

    return [
        event["event"]
        for event in events
    ]


def test_successful_pipeline_events(
    service,
    events,
):

    result = service.ask(QUESTION)

    assert result["status"] == "success"

    assert event_names(events) == [
        "rag_retrieval_completed",
        "rag_context_prepared",
        "rag_generation_completed",
        "rag_validation_completed",
        "rag_request_completed",
    ]


def test_pipeline_durations(
    service,
    events,
):

    service.ask(QUESTION)

    for event in events:

        assert isinstance(
            event["duration_ms"],
            (int, float),
        )

        assert event["duration_ms"] >= 0


def test_retrieval_count(
    service,
    events,
):

    service.ask(QUESTION)

    retrieval = events[0]

    assert retrieval["retrieved_count"] == 1

    assert retrieval["top_k"] == 10


def test_success_outcome(
    service,
    events,
):

    service.ask(QUESTION)

    completed = events[-1]

    assert completed["outcome"] == "success"

    assert completed["citation_count"] == 1


def test_empty_retrieval(
    service,
    events,
):

    service.retriever.search.return_value = []

    result = service.ask(QUESTION)

    assert result["status"] == (
        "insufficient_context"
    )

    service.llm.generate.assert_not_called()

    assert event_names(events) == [
        "rag_retrieval_completed",
        "rag_request_completed",
    ]

    assert events[0]["retrieved_count"] == 0

    assert events[-1]["citation_count"] == 0


@pytest.mark.parametrize(
    "evidence_status",
    ["partial", "insufficient"],
)
def test_insufficient_evidence(
    service,
    events,
    evidence_status,
):

    service.llm.generate.return_value = json.dumps({
        "evidence_status": evidence_status,
        "reason": "Evidence is incomplete.",
        "answer": "",
        "citation_ids": [],
    })

    result = service.ask(QUESTION)

    assert result["status"] == (
        "insufficient_context"
    )

    assert events[-2]["outcome"] == (
        "insufficient_context"
    )

    assert events[-1]["outcome"] == (
        "insufficient_context"
    )

    assert events[-1]["citation_count"] == 0


def test_invalid_llm_response(
    service,
    events,
):

    service.llm.generate.return_value = (
        "PRIVATE_INVALID_RESPONSE"
    )

    result = service.ask(QUESTION)

    assert result["status"] == (
        "unverified_answer"
    )

    assert events[-1]["outcome"] == (
        "unverified_answer"
    )

    assert "PRIVATE_INVALID_RESPONSE" not in (
        json.dumps(events)
    )


def test_retrieval_failure(
    service,
    events,
):

    service.retriever.search.side_effect = (
        RuntimeError("PRIVATE_DATABASE_ERROR")
    )

    with pytest.raises(RuntimeError):

        service.ask(QUESTION)

    assert event_names(events) == [
        "rag_request_failed"
    ]

    assert events[-1]["level"] == "ERROR"

    assert events[-1]["error_type"] == (
        "RuntimeError"
    )

    assert "PRIVATE_DATABASE_ERROR" not in (
        json.dumps(events)
    )

    service.llm.generate.assert_not_called()


def test_generation_failure(
    service,
    events,
):

    service.llm.generate.side_effect = (
        RuntimeError("PRIVATE_PROVIDER_ERROR")
    )

    with pytest.raises(RuntimeError):

        service.ask(QUESTION)

    assert event_names(events) == [
        "rag_retrieval_completed",
        "rag_context_prepared",
        "rag_request_failed",
    ]

    assert events[-1]["error_type"] == (
        "RuntimeError"
    )

    assert "PRIVATE_PROVIDER_ERROR" not in (
        json.dumps(events)
    )


def test_document_scope(
    service,
    events,
):

    service.ask(
        QUESTION,
        document_id=DOCUMENT_ID,
    )

    assert events[0]["document_scoped"] is True

    assert events[-1]["document_scoped"] is True

    assert DOCUMENT_ID not in json.dumps(events)


def test_unscoped_request(
    service,
    events,
):

    service.ask(QUESTION)

    assert events[0]["document_scoped"] is False

    assert events[-1]["document_scoped"] is False


def test_sensitive_information_excluded(
    service,
    events,
):

    service.ask(QUESTION)

    output = json.dumps(events)

    for private_value in [
        QUESTION,
        DOCUMENT_CONTENT,
        FILENAME,
        ANSWER,
    ]:

        assert private_value not in output


def test_request_correlation(
    service,
    events,
):

    token = request_id_context.set(
        "test-rag-request-id"
    )

    try:

        service.ask(QUESTION)

    finally:

        request_id_context.reset(token)

    assert len(events) == 5

    assert all(
        event["request_id"] == "test-rag-request-id"
        for event in events
    )


def test_invalid_question_failure(
    service,
    events,
):

    with pytest.raises(ValueError):

        service.ask("   ")

    assert event_names(events) == [
        "rag_request_failed"
    ]

    assert events[-1]["error_type"] == (
        "ValueError"
    )

    service.retriever.search.assert_not_called()

    service.llm.generate.assert_not_called()
