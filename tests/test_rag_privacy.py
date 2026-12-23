"""Privacy regression tests using synthetic evidence only."""

import json
from unittest.mock import patch

import pytest
from langchain_core.documents import Document

from app.retrieval.vector_index import SearchResult
from app.services.rag import RAGService


QUESTION = "Which database stores inventory records?"

DOCUMENT_ID = "a" * 64
OTHER_DOCUMENT_ID = "b" * 64

PRIVATE_FILENAME = "synthetic_confidential_example.pdf"
PRIVATE_MARKER = "SYNTHETIC_PRIVATE_METADATA_MARKER"

CONTENT = (
    "The fictional inventory system uses PostgreSQL "
    "to store inventory records."
)


def make_result(
    chunk_id=42,
    page=7,
    document_id=DOCUMENT_ID,
    content=CONTENT,
):
    document = Document(
        page_content=content,
        metadata={
            "source": PRIVATE_FILENAME,
            "filename": PRIVATE_FILENAME,
            "page": page,
            "chunk_id": chunk_id,
            "document_id": document_id,
            "total_pages": 10,
            "private_marker": PRIVATE_MARKER,
        },
    )

    return SearchResult(
        document=document,
        score=0.016,
    )


def make_response(
    status="sufficient",
    answer="PostgreSQL stores inventory records [S1].",
    citations=None,
):
    if citations is None:
        citations = ["S1"]

    return json.dumps({
        "evidence_status": status,
        "reason": "Synthetic evidence assessment.",
        "answer": answer,
        "citation_ids": citations,
    })


@pytest.fixture
def service():
    with (
        patch(
            "app.services.rag.WeightedHybridRetriever"
        ),
        patch(
            "app.services.rag.GeminiLLM"
        ),
    ):
        instance = RAGService()

        instance.retriever.search.return_value = [
            make_result()
        ]

        instance.llm.generate.return_value = (
            make_response()
        )

        yield instance


def captured_payload(service):
    service.llm.generate.assert_called_once()

    call = service.llm.generate.call_args

    assert call.kwargs["json_mode"] is True

    return json.loads(call.kwargs["prompt"])


def response_dict(response):
    if hasattr(response, "model_dump"):
        return response.model_dump()

    return response


def test_external_payload_exact_contract(service):
    response = response_dict(
        service.ask(QUESTION)
    )

    assert response["status"] == "success"

    payload = captured_payload(service)

    assert payload == {
        "question": QUESTION,
        "document_context": [
            {
                "citation_id": "S1",
                "content": CONTENT,
            }
        ],
    }


def test_private_metadata_excluded_from_prompt(service):
    service.ask(
        QUESTION,
        document_id=DOCUMENT_ID,
    )

    payload = captured_payload(service)

    serialized = json.dumps(payload)

    assert PRIVATE_FILENAME not in serialized
    assert PRIVATE_MARKER not in serialized
    assert DOCUMENT_ID not in serialized

    forbidden_fields = {
        "source",
        "filename",
        "page",
        "chunk_id",
        "score",
        "document_id",
        "total_pages",
        "private_marker",
        "embedding",
        "api_key",
    }

    for evidence in payload["document_context"]:
        assert forbidden_fields.isdisjoint(evidence)

    assert forbidden_fields.isdisjoint(payload)


def test_local_citation_metadata_preserved(service):
    response = response_dict(
        service.ask(QUESTION)
    )

    assert response["status"] == "success"

    assert response["answer"] == (
        "PostgreSQL stores inventory records [S1]."
    )

    assert len(response["sources"]) == 1

    source = response_dict(
        response["sources"][0]
    )

    assert set(source) == {
        "citation_id",
        "source",
        "page",
        "chunk_id",
        "score",
    }

    assert source["citation_id"] == "S1"
    assert source["source"] == PRIVATE_FILENAME
    assert source["page"] == 7
    assert source["chunk_id"] == 42

    assert source["score"] == pytest.approx(0.016)


def test_multiple_chunks_use_minimised_context(service):
    second_content = (
        "PostgreSQL also stores inventory transactions."
    )

    service.retriever.search.return_value = [
        make_result(),
        make_result(
            chunk_id=43,
            page=8,
            content=second_content,
        ),
    ]

    service.llm.generate.return_value = make_response(
        answer=(
            "PostgreSQL stores records and "
            "transactions [S1, S2]."
        ),
        citations=["S1", "S2"],
    )

    response = response_dict(
        service.ask(QUESTION, top_k=2)
    )

    assert response["status"] == "success"

    payload = captured_payload(service)

    assert payload["document_context"] == [
        {
            "citation_id": "S1",
            "content": CONTENT,
        },
        {
            "citation_id": "S2",
            "content": second_content,
        },
    ]

    sources = [
        response_dict(source)
        for source in response["sources"]
    ]

    assert len(sources) == 2

    assert {
        source["citation_id"]
        for source in sources
    } == {"S1", "S2"}

    assert {
        source["chunk_id"]
        for source in sources
    } == {42, 43}

    assert {
        source["page"]
        for source in sources
    } == {7, 8}


def test_empty_retrieval_avoids_external_generation(service):
    service.retriever.search.return_value = []

    response = response_dict(
        service.ask(QUESTION)
    )

    assert response["status"] == "insufficient_context"
    assert response["sources"] == []

    service.llm.generate.assert_not_called()


def test_insufficient_evidence_preserves_abstention(service):
    service.llm.generate.return_value = make_response(
        status="insufficient",
        answer="",
        citations=[],
    )

    response = response_dict(
        service.ask(QUESTION)
    )

    assert response["status"] == "insufficient_context"
    assert response["sources"] == []

    payload = captured_payload(service)

    assert payload["document_context"] == [
        {
            "citation_id": "S1",
            "content": CONTENT,
        }
    ]


def test_scope_violation_prevents_external_generation(service):
    service.retriever.search.return_value = [
        make_result(
            document_id=OTHER_DOCUMENT_ID,
        )
    ]

    with pytest.raises(RuntimeError, match='Document scope violation'):
        service.ask(
            QUESTION,
            top_k=1,
            document_id=DOCUMENT_ID,
        )

    service.retriever.search.assert_called_once_with(
        QUESTION,
        top_k=1,
        document_id=DOCUMENT_ID,
    )

    service.llm.generate.assert_not_called()
