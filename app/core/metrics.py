from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)


REGISTRY = CollectorRegistry()


LATENCY_BUCKETS = (
    0.001,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    120.0,
)


# ==========================================
# HTTP METRICS
# ==========================================

HTTP_REQUESTS = Counter(
    "documind_http_requests_total",
    "Total completed HTTP requests",
    ["method", "route", "status_code"],
    registry=REGISTRY,
)


HTTP_REQUEST_DURATION = Histogram(
    "documind_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "route"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)


HTTP_REQUESTS_IN_PROGRESS = Gauge(
    "documind_http_requests_in_progress",
    "HTTP requests currently being processed",
    registry=REGISTRY,
)


# ==========================================
# RAG METRICS
# ==========================================

RAG_REQUESTS = Counter(
    "documind_rag_requests_total",
    "Total RAG requests by outcome",
    ["outcome"],
    registry=REGISTRY,
)


RAG_REQUEST_DURATION = Histogram(
    "documind_rag_request_duration_seconds",
    "RAG pipeline duration in seconds",
    ["outcome"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)


RAG_STAGE_DURATION = Histogram(
    "documind_rag_stage_duration_seconds",
    "RAG stage duration in seconds",
    ["stage"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)


RAG_RETRIEVED_CHUNKS = Histogram(
    "documind_rag_retrieved_chunks",
    "Number of chunks returned by retrieval",
    buckets=(0, 1, 2, 3, 5, 10, 20),
    registry=REGISTRY,
)


RAG_CITATIONS = Histogram(
    "documind_rag_citations",
    "Number of citations in completed RAG responses",
    buckets=(0, 1, 2, 3, 5, 10, 20),
    registry=REGISTRY,
)


# ==========================================
# LLM METRICS
# ==========================================

LLM_REQUESTS = Counter(
    "documind_llm_requests_total",
    "Total logical LLM generation calls by outcome",
    ["outcome"],
    registry=REGISTRY,
)


LLM_REQUEST_DURATION = Histogram(
    "documind_llm_request_duration_seconds",
    "LLM generation duration including retries",
    ["outcome"],
    buckets=LATENCY_BUCKETS,
    registry=REGISTRY,
)


# ==========================================
# BOUNDED LABEL INITIALISATION
# ==========================================

RAG_OUTCOMES = (
    "success",
    "insufficient_context",
    "unverified_answer",
    "failed",
)


RAG_STAGES = (
    "retrieval",
    "context_preparation",
    "generation",
    "validation",
)


LLM_OUTCOMES = (
    "success",
    "server_error",
    "client_error",
    "rate_limited",
    "failed",
)


for outcome in RAG_OUTCOMES:

    RAG_REQUESTS.labels(outcome=outcome)

    RAG_REQUEST_DURATION.labels(
        outcome=outcome
    )


for stage in RAG_STAGES:

    RAG_STAGE_DURATION.labels(
        stage=stage
    )


for outcome in LLM_OUTCOMES:

    LLM_REQUESTS.labels(outcome=outcome)

    LLM_REQUEST_DURATION.labels(
        outcome=outcome
    )


def export_metrics() -> bytes:

    return generate_latest(REGISTRY)
