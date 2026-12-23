import json

from unittest.mock import Mock

import pytest

from fastapi.testclient import TestClient

from google.genai import errors

from langchain_core.documents import Document

from prometheus_client.parser import (
    text_string_to_metric_families,
)

from app.main import app

from app.core.metrics import (
    REGISTRY,
    export_metrics,
)

from app.services.rag import RAGService

from app.services.llm import GeminiLLM

from app.retrieval.vector_index import SearchResult


# ==========================================
# METRIC HELPERS
# ==========================================

def sample(name, **labels):

    value = REGISTRY.get_sample_value(
        name,
        labels,
    )

    return 0.0 if value is None else value


def rag_count(outcome):

    return sample(
        "documind_rag_requests_total",
        outcome=outcome,
    )


def rag_duration_count(outcome):

    return sample(
        "documind_rag_request_duration_seconds_count",
        outcome=outcome,
    )


def stage_count(stage):

    return sample(
        "documind_rag_stage_duration_seconds_count",
        stage=stage,
    )


def llm_count(outcome):

    return sample(
        "documind_llm_requests_total",
        outcome=outcome,
    )


def llm_duration_count(outcome):

    return sample(
        "documind_llm_request_duration_seconds_count",
        outcome=outcome,
    )


# ==========================================
# FIXTURES
# ==========================================

@pytest.fixture
def client():

    with TestClient(app) as test_client:

        yield test_client


@pytest.fixture
def rag():

    service = RAGService.__new__(RAGService)

    service.retriever = Mock()

    service.llm = Mock()

    service.retriever.search.return_value = [
        SearchResult(
            document=Document(
                page_content="PRIVATE_DOCUMENT_CONTENT",
                metadata={
                    "source": "private.pdf",
                    "filename": "private.pdf",
                    "page": 1,
                    "chunk_id": 0,
                },
            ),
            score=0.016,
        )
    ]

    service.llm.generate.return_value = json.dumps({
        "evidence_status": "sufficient",
        "reason": "Evidence exists.",
        "answer": "Synthetic answer [S1].",
        "citation_ids": ["S1"],
    })

    return service


@pytest.fixture
def llm():

    service = GeminiLLM.__new__(GeminiLLM)

    service.model = "mock-model"

    service.client = Mock()

    service.client.models.generate_content.return_value = (
        Mock(text="Synthetic response.")
    )

    return service


# ==========================================
# REGISTRY TESTS
# ==========================================

def test_registry_metric_families():

    families = list(REGISTRY.collect())

    assert len(families) == 10


def test_metrics_export_parseable():

    output = export_metrics().decode("utf-8")

    families = list(
        text_string_to_metric_families(output)
    )

    assert len(families) >= 10


# ==========================================
# HTTP METRICS TESTS
# ==========================================

def test_http_success_counter(client):

    labels = {
        "method": "GET",
        "route": "/",
        "status_code": "200",
    }

    before = sample(
        "documind_http_requests_total",
        **labels,
    )

    response = client.get("/")

    assert response.status_code == 200

    after = sample(
        "documind_http_requests_total",
        **labels,
    )

    assert after - before == 1


def test_http_unmatched_counter(client):

    labels = {
        "method": "GET",
        "route": "unmatched",
        "status_code": "404",
    }

    before = sample(
        "documind_http_requests_total",
        **labels,
    )

    response = client.get(
        "/private-unmatched-path"
    )

    assert response.status_code == 404

    after = sample(
        "documind_http_requests_total",
        **labels,
    )

    assert after - before == 1

    assert "/private-unmatched-path" not in (
        export_metrics().decode("utf-8")
    )


def test_http_duration_observation(client):

    labels = {
        "method": "GET",
        "route": "/",
    }

    count_name = (
        "documind_http_request_duration_seconds_count"
    )

    sum_name = (
        "documind_http_request_duration_seconds_sum"
    )

    before_count = sample(
        count_name,
        **labels,
    )

    before_sum = sample(
        sum_name,
        **labels,
    )

    assert client.get("/").status_code == 200

    assert sample(
        count_name,
        **labels,
    ) - before_count == 1

    assert sample(
        sum_name,
        **labels,
    ) >= before_sum


def test_http_gauge_restored(client):

    name = "documind_http_requests_in_progress"

    before = sample(name)

    client.get("/")

    client.get("/unknown")

    assert sample(name) == before


def test_metrics_endpoint_excluded(client):

    def total_http_requests():

        return sum(
            item.value
            for family in REGISTRY.collect()
            for item in family.samples
            if item.name == (
                "documind_http_requests_total"
            )
        )

    before = total_http_requests()

    response = client.get("/metrics")

    assert response.status_code == 200

    assert "text/plain" in (
        response.headers["content-type"]
    )

    assert total_http_requests() == before


# ==========================================
# RAG METRICS TESTS
# ==========================================

def test_rag_success_metrics(rag):

    before = rag_count("success")

    before_duration = rag_duration_count(
        "success"
    )

    result = rag.ask("PRIVATE_QUESTION")

    assert result["status"] == "success"

    assert rag_count("success") - before == 1

    assert (
        rag_duration_count("success")
        - before_duration
    ) == 1


def test_rag_success_stage_counts(rag):

    stages = (
        "retrieval",
        "context_preparation",
        "generation",
        "validation",
    )

    before = {
        stage: stage_count(stage)
        for stage in stages
    }

    rag.ask("Test question")

    for stage in stages:

        assert (
            stage_count(stage)
            - before[stage]
        ) == 1


def test_rag_abstention_skips_generation(rag):

    rag.retriever.search.return_value = []

    before = rag_count(
        "insufficient_context"
    )

    before_generation = stage_count(
        "generation"
    )

    before_retrieval = stage_count(
        "retrieval"
    )

    result = rag.ask("Unsupported question")

    assert result["status"] == (
        "insufficient_context"
    )

    assert (
        rag_count("insufficient_context")
        - before
    ) == 1

    assert stage_count(
        "generation"
    ) == before_generation

    assert (
        stage_count("retrieval")
        - before_retrieval
    ) == 1

    rag.llm.generate.assert_not_called()


def test_rag_unverified_answer_metrics(rag):

    rag.llm.generate.return_value = (
        "Invalid JSON response"
    )

    before = rag_count(
        "unverified_answer"
    )

    result = rag.ask("Test question")

    assert result["status"] == (
        "unverified_answer"
    )

    assert (
        rag_count("unverified_answer")
        - before
    ) == 1


def test_rag_failure_metrics(rag):

    rag.retriever.search.side_effect = (
        RuntimeError("Synthetic failure")
    )

    before = rag_count("failed")

    before_duration = rag_duration_count(
        "failed"
    )

    before_retrieval = stage_count(
        "retrieval"
    )

    with pytest.raises(RuntimeError):

        rag.ask("Test question")

    assert rag_count("failed") - before == 1

    assert (
        rag_duration_count("failed")
        - before_duration
    ) == 1

    assert (
        stage_count("retrieval")
        - before_retrieval
    ) == 1


def test_rag_chunk_and_citation_metrics(rag):

    names = (
        "documind_rag_retrieved_chunks_count",
        "documind_rag_retrieved_chunks_sum",
        "documind_rag_citations_count",
        "documind_rag_citations_sum",
    )

    before = {
        name: sample(name)
        for name in names
    }

    rag.ask("Test question")

    for name in names:

        assert sample(name) - before[name] == 1


def test_rag_metrics_exclude_private_content(rag):

    rag.ask("PRIVATE_QUESTION")

    output = export_metrics().decode("utf-8")

    for private_value in (
        "PRIVATE_QUESTION",
        "PRIVATE_DOCUMENT_CONTENT",
        "private.pdf",
        "Synthetic answer",
    ):

        assert private_value not in output


# ==========================================
# LLM METRICS TESTS
# ==========================================

def test_llm_success_metrics(llm):

    before = llm_count("success")

    before_duration = llm_duration_count(
        "success"
    )

    assert llm.generate("Test prompt") == (
        "Synthetic response."
    )

    assert llm_count("success") - before == 1

    assert (
        llm_duration_count("success")
        - before_duration
    ) == 1


@pytest.mark.parametrize(
    "code,error_class,outcome",
    [
        (503, errors.ServerError, "server_error"),
        (400, errors.ClientError, "client_error"),
        (429, errors.ClientError, "rate_limited"),
    ],
)
def test_llm_api_error_metrics(
    llm,
    code,
    error_class,
    outcome,
):

    llm.client.models.generate_content.side_effect = (
        error_class(
            code,
            {
                "error": {
                    "code": code,
                    "message": "Synthetic error",
                }
            },
        )
    )

    before = llm_count(outcome)

    before_duration = llm_duration_count(
        outcome
    )

    with pytest.raises(errors.APIError):

        llm.generate("Test prompt")

    assert llm_count(outcome) - before == 1

    assert (
        llm_duration_count(outcome)
        - before_duration
    ) == 1


def test_llm_unexpected_failure_metrics(llm):

    llm.client.models.generate_content.side_effect = (
        RuntimeError("Synthetic failure")
    )

    before = llm_count("failed")

    before_duration = llm_duration_count(
        "failed"
    )

    with pytest.raises(RuntimeError):

        llm.generate("Test prompt")

    assert llm_count("failed") - before == 1

    assert (
        llm_duration_count("failed")
        - before_duration
    ) == 1


def test_llm_empty_response_metrics(llm):

    llm.client.models.generate_content.return_value = (
        Mock(text="")
    )

    before = llm_count("failed")

    with pytest.raises(RuntimeError):

        llm.generate("Test prompt")

    assert llm_count("failed") - before == 1


def test_llm_invalid_prompt_not_counted(llm):

    outcomes = (
        "success",
        "server_error",
        "client_error",
        "rate_limited",
        "failed",
    )

    before = {
        outcome: llm_count(outcome)
        for outcome in outcomes
    }

    with pytest.raises(ValueError):

        llm.generate("   ")

    for outcome in outcomes:

        assert llm_count(
            outcome
        ) == before[outcome]

    llm.client.models.generate_content.assert_not_called()


@pytest.fixture(autouse=True)
def enable_external_generation_for_mocked_tests(monkeypatch):
    """Permit generation in this test module only."""
    monkeypatch.setenv(
        "ALLOW_EXTERNAL_GENERATION", "true"
    )
