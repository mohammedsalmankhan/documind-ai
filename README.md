# DocuMind AI

### Enterprise-Inspired RAG Intelligence Platform

An end-to-end Retrieval-Augmented Generation platform
for evidence-grounded document intelligence, hybrid
information retrieval, experimental evaluation and
operational monitoring.

![Python](https://img.shields.io/badge/Python-3.13-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-blue)
![Docker](https://img.shields.io/badge/Docker-Containerised-blue)
![Tests](https://img.shields.io/badge/Tests-241%20passed-green)

## Overview

DocuMind AI investigates how retrieval architecture,
evidence assessment and citation validation can improve
the reliability of document-based AI applications.

The platform combines local document processing,
semantic and keyword retrieval, structured LLM responses,
automated evaluation and application observability.

It is an AI engineering portfolio and research
demonstration, not a production-ready enterprise service.

## Key Features

- PDF ingestion and document deduplication
- Local 384-dimensional sentence embeddings
- PostgreSQL and pgvector semantic retrieval
- PostgreSQL full-text keyword retrieval
- Weighted Reciprocal Rank Fusion
- Experimental cross-encoder reranking
- Document-scoped retrieval
- Structured evidence assessment
- Citation validation and insufficient-evidence abstention
- FastAPI REST endpoints and interactive API documentation
- Streamlit document intelligence interface
- Evaluation and operational monitoring dashboards
- Prometheus-compatible application metrics
- Docker Compose deployment
- Automated regression and integration tests
- GitHub Actions CI configuration
- External AI generation disabled by default

## System Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Dashboard]
    UI --> API[FastAPI Backend]

    API --> ING[Document Ingestion]
    ING --> PDF[PDF Text Extraction]
    PDF --> CH[Text Chunking]
    CH --> EMB[Local Embedding Model]
    EMB --> DB[(PostgreSQL + pgvector)]

    API --> RAG[RAG Orchestrator]
    RAG --> D[Dense Retrieval]
    RAG --> S[Sparse Retrieval]
    D --> DB
    S --> DB
    D --> RRF[Weighted RRF]
    S --> RRF

    RRF --> CTX[Evidence Context]
    CTX --> GATE[External Generation Permission]
    GATE -->|Explicitly enabled| LLM[Gemini API]
    GATE -->|Disabled| BLOCK[Generation Blocked]
    LLM --> VAL[Evidence and Citation Validation]
    VAL --> RESP[Grounded Answer or Abstention]
    RESP --> API

    API --> MET[Application Metrics]
    MET --> OPS[Operations Centre]
    EVAL[Evaluation Reports] --> LAB[Evaluation Lab]
```

## Technology Stack

| Layer | Technology |
|---|---|
| Programming | Python |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit, Pandas, Altair |
| Database | PostgreSQL, pgvector |
| Embeddings | Sentence Transformers, MiniLM |
| Retrieval | Dense search, full-text search, weighted RRF |
| Experimental reranking | MiniLM cross-encoder |
| Generation | Google Gemini API |
| Document processing | pypdf, LangChain |
| Observability | Prometheus client, structured logging |
| Deployment | Docker, Docker Compose |
| Testing | pytest |
| CI | GitHub Actions |

## Engineering Decisions

### Hybrid Retrieval

Dense retrieval captures semantic relationships, while
sparse retrieval captures important terminology and
keyword matches.

Weighted Reciprocal Rank Fusion combines ranked results
without treating incompatible retrieval scores as
directly comparable probabilities.

RRF scores are ranking signals, not confidence scores.

### Evidence-Grounded Generation

The generation pipeline requests structured evidence
assessments and validates returned citation identifiers.

When evidence is insufficient or the generated response
cannot be structurally verified, the system abstains.

Citation validation does not guarantee factual entailment
or eliminate hallucinations.

### Reranking Trade-offs

Cross-encoder reranking was evaluated experimentally.

Although it improved some development-set metrics,
validation results demonstrated retrieval-quality and
latency trade-offs. It was therefore not selected as
the default retrieval architecture.

## Evaluation Results

Historical controlled experiments produced the
following results.

### Retrieval Evaluation

| Retrieval strategy | Recall@10 | Hit rate@10 |
|---|---:|---:|
| Dense retrieval | 79.17% | 93.75% |
| Sparse retrieval | 71.88% | 87.50% |
| Equal-weight hybrid | 86.46% | 93.75% |
| Development-tuned weighted hybrid | 72.92% | 87.50% |
| Cross-encoder reranked hybrid | 77.08% | 87.50% |

The validation set contained 16 answerable questions
and four unsupported questions.

The equal-weight hybrid configuration improved evidence
recall by approximately 7.29 percentage points compared
with dense retrieval.

The validation results informed architecture selection
and should not be interpreted as an independent final
test-set estimate.

### Generation Evaluation

| Metric | Result |
|---|---:|
| Controlled evaluation questions | 19 |
| Answerable questions | 14 |
| Unsupported questions | 5 |
| Automated evaluation pass rate | 100% |
| Answer matching rate | 100% |
| Citation hit rate | 100% |
| Abstention accuracy | 100% |

These results were obtained using a small fictional
document under controlled conditions.

They do not establish production accuracy, statistical
significance or generalisation to unseen documents.

### Automated Testing

Latest local regression result:

- 241 passed
- 0 failed
- 1 skipped
- Runtime: 6.50 seconds

The skipped test requires an isolated PostgreSQL
integration database.

Synthetic fixtures and mocked providers are used to
reduce dependence on private research assets.

Historical evaluation reports and private research
documents are intentionally excluded from publication.

## Getting Started

### Prerequisites

- Git
- Docker and Docker Compose
- Python 3.13 for local development
- Internet access for initial dependency and model downloads

### Configuration

Copy the environment template:

```bash
cp .env.example .env
chmod 600 .env
```

Replace the database password placeholder with a strong
local password before starting the application.

Keep external generation disabled unless the documents
and questions are explicitly approved for external
processing.

```dotenv
ALLOW_EXTERNAL_GENERATION=false
```

An AI provider API key is required for external
generation. Never commit API keys or local credentials.

### Docker Deployment

```bash
docker compose up -d --build
```

Local services:

| Service | URL |
|---|---|
| Dashboard | http://localhost:8501 |
| API | http://localhost:8000 |
| Swagger documentation | http://localhost:8000/docs |
| Health endpoint | http://localhost:8000/health |
| Application metrics | http://localhost:8000/metrics |

The first build and model download may require
substantial disk space and network access.

### Stop the Application

```bash
docker compose down
```

Named database volumes are retained by default.

## API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /health | Application and database health |
| POST | /api/v1/documents/upload | Index a PDF |
| GET | /api/v1/documents | List indexed documents |
| POST | /api/v1/ask | Ask a document-based question |
| GET | /metrics | Application telemetry |

## Dashboard Modules

### Document Intelligence

PDF ingestion, document selection, question answering
and evidence citations.

### Operations Centre

Service health, request metrics, retrieval outcomes,
generation outcomes and latency monitoring.

### Evaluation Lab

Retrieval experiments, generation evaluation and
architecture comparison visualisations.

Historical reports are not included in the public
repository. Report-dependent dashboard views require
locally generated compatible evaluation reports.

## Security and Privacy

External generation is disabled by default.

Document ingestion, embedding and retrieval operate
locally. If external generation is explicitly enabled,
questions and selected document text may be transmitted
to the configured AI provider.

Security controls include environment-based credential
management, localhost-only Docker bindings, non-root
application containers and restricted logging.

See [SECURITY.md](SECURITY.md) for known vulnerabilities,
privacy considerations and security limitations.

## Limitations

- No production authentication or tenant isolation
- No guarantee against prompt injection
- No OCR pipeline for scanned documents
- No production-scale load testing
- Small controlled evaluation datasets
- No independent final generalisation benchmark
- Citation validation is not factual verification
- External generation depends on provider availability
- Known dependency vulnerabilities require ongoing review

## Research and Learning Objectives

This project demonstrates practical experience in:

- Retrieval-Augmented Generation architecture
- Information retrieval and ranking algorithms
- LLM application engineering
- Experimental design and evaluation
- API and database integration
- Application monitoring
- Containerisation and automated testing
- Responsible AI and security-aware development

## Author

**Mohammed Salmankhan**

MSc Artificial Intelligence — Ulster University

BSc Data Science

[LinkedIn](https://www.linkedin.com/in/mohammedsalmankhans/)


## Licence

DocuMind AI's original published source code and
documentation are available under the [MIT License](LICENSE).

Third-party dependencies and model weights retain
their respective licences.

Private research documents, datasets and unpublished
evaluation reports are not included.
