import json

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from langchain_core.documents import Document

from app.services.rag import (
    RAGService,
    NO_ANSWER,
)


DOCUMENT_ID = "a" * 64


def make_result(
    score=0.016,
    chunk_id=0,
    document_id=DOCUMENT_ID,
):

    document = Document(
        page_content=(
            "LSTM outperforms TC-SVM under "
            "non-stationary attack conditions."
        ),
        metadata={
            "source": "test.pdf",
            "page": 1,
            "chunk_id": chunk_id,
            "document_id": document_id,
        },
    )

    return SimpleNamespace(
        document=document,
        score=score,
    )


def make_response(
    status="sufficient",
    answer="LSTM performs better [S1].",
    citations=None,
):

    if citations is None:
        citations = ["S1"]

    return json.dumps({
        "evidence_status": status,
        "reason": "Evidence assessment test.",
        "answer": answer,
        "citation_ids": citations,
    })


@pytest.fixture
def rag_service():

    with patch(
        "app.services.rag.WeightedHybridRetriever"
    ), patch(
        "app.services.rag.GeminiLLM"
    ):

        yield RAGService()


def test_relevant_question(rag_service):

    rag_service.retriever.search.return_value = [
        make_result()
    ]

    rag_service.llm.generate.return_value = (
        make_response()
    )

    result = rag_service.ask(
        "How does LSTM perform?"
    )

    assert result["status"] == "success"
    assert len(result["sources"]) == 1

    rag_service.llm.generate.assert_called_once()

    assert (
        rag_service.llm.generate.call_args
        .kwargs["json_mode"]
        is True
    )


@pytest.mark.parametrize(
    "status",
    ["partial", "insufficient"],
)
def test_insufficient_evidence(
    rag_service,
    status,
):

    rag_service.retriever.search.return_value = [
        make_result()
    ]

    rag_service.llm.generate.return_value = (
        make_response(
            status=status,
            answer="",
            citations=[],
        )
    )

    result = rag_service.ask(
        "What was the exact GPU model?"
    )

    assert result["status"] == "insufficient_context"
    assert result["answer"] == NO_ANSWER
    assert result["sources"] == []

    rag_service.llm.generate.assert_called_once()


def test_invalid_citation(rag_service):

    rag_service.retriever.search.return_value = [
        make_result()
    ]

    rag_service.llm.generate.return_value = (
        make_response(
            answer="An answer [S99].",
            citations=["S99"],
        )
    )

    result = rag_service.ask("Explain LSTM.")

    assert result["status"] == "unverified_answer"
    assert result["sources"] == []


def test_missing_citation(rag_service):

    rag_service.retriever.search.return_value = [
        make_result()
    ]

    rag_service.llm.generate.return_value = (
        make_response(
            answer="An answer without citations.",
            citations=[],
        )
    )

    result = rag_service.ask("Explain LSTM.")

    assert result["status"] == "unverified_answer"


def test_citation_mismatch(rag_service):

    rag_service.retriever.search.return_value = [
        make_result(chunk_id=0),
        make_result(chunk_id=1),
    ]

    rag_service.llm.generate.return_value = (
        make_response(
            answer="An answer [S2].",
            citations=["S1"],
        )
    )

    result = rag_service.ask("Explain LSTM.")

    assert result["status"] == "unverified_answer"


def test_unused_sources_removed(rag_service):

    rag_service.retriever.search.return_value = [
        make_result(chunk_id=0),
        make_result(chunk_id=1),
    ]

    rag_service.llm.generate.return_value = (
        make_response()
    )

    result = rag_service.ask("Explain LSTM.")

    assert result["status"] == "success"
    assert len(result["sources"]) == 1
    assert result["sources"][0]["citation_id"] == "S1"


def test_multiple_citations(rag_service):

    rag_service.retriever.search.return_value = [
        make_result(chunk_id=0),
        make_result(chunk_id=1),
    ]

    rag_service.llm.generate.return_value = (
        make_response(
            answer="An answer [S1, S2].",
            citations=["S1", "S2"],
        )
    )

    result = rag_service.ask("Explain LSTM.")

    assert result["status"] == "success"
    assert len(result["sources"]) == 2


def test_empty_question(rag_service):

    with pytest.raises(ValueError):

        rag_service.ask("   ")

    rag_service.retriever.search.assert_not_called()


def test_invalid_top_k(rag_service):

    with pytest.raises(ValueError):

        rag_service.ask(
            "Explain LSTM.",
            top_k=0,
        )


def test_empty_retrieval(rag_service):

    rag_service.retriever.search.return_value = []

    result = rag_service.ask("Explain LSTM.")

    assert result["status"] == "insufficient_context"
    assert result["sources"] == []

    rag_service.llm.generate.assert_not_called()


def test_malformed_json(rag_service):

    rag_service.retriever.search.return_value = [
        make_result()
    ]

    rag_service.llm.generate.return_value = (
        "This is not valid JSON."
    )

    result = rag_service.ask("Explain LSTM.")

    assert result["status"] == "unverified_answer"
    assert result["sources"] == []


def test_invalid_schema(rag_service):

    rag_service.retriever.search.return_value = [
        make_result()
    ]

    rag_service.llm.generate.return_value = (
        '{"evidence_status": "unknown"}'
    )

    result = rag_service.ask("Explain LSTM.")

    assert result["status"] == "unverified_answer"


def test_document_scope_forwarding(rag_service):

    rag_service.retriever.search.return_value = [
        make_result()
    ]

    rag_service.llm.generate.return_value = (
        make_response()
    )

    result = rag_service.ask(
        "Explain LSTM.",
        top_k=5,
        document_id=DOCUMENT_ID,
    )

    rag_service.retriever.search.assert_called_once_with(
        "Explain LSTM.",
        top_k=5,
        document_id=DOCUMENT_ID,
    )

    assert result["status"] == "success"


def test_document_scope_violation(rag_service):

    rag_service.retriever.search.return_value = [
        make_result(document_id="b" * 64)
    ]

    with pytest.raises(
        RuntimeError,
        match="Document scope violation",
    ):

        rag_service.ask(
            "Explain LSTM.",
            document_id=DOCUMENT_ID,
        )

    rag_service.llm.generate.assert_not_called()


@pytest.mark.parametrize(
    "score",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_retrieval_score(
    rag_service,
    score,
):

    rag_service.retriever.search.return_value = [
        make_result(score=score)
    ]

    with pytest.raises(
        RuntimeError,
        match="Invalid retrieval score",
    ):

        rag_service.ask("Explain LSTM.")

    rag_service.llm.generate.assert_not_called()


def test_rrf_score_not_filtered(rag_service):

    rag_service.retriever.search.return_value = [
        make_result(score=0.015)
    ]

    rag_service.llm.generate.return_value = (
        make_response()
    )

    result = rag_service.ask("Explain LSTM.")

    assert result["status"] == "success"
    assert result["sources"][0]["score"] == 0.015


def test_provider_error_propagates(rag_service):

    rag_service.retriever.search.return_value = [
        make_result()
    ]

    rag_service.llm.generate.side_effect = (
        RuntimeError("Provider unavailable.")
    )

    with pytest.raises(
        RuntimeError,
        match="Provider unavailable",
    ):

        rag_service.ask("Explain LSTM.")
