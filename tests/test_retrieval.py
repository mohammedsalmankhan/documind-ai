"""Privacy-safe integration test for semantic document retrieval."""

import math

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.text_splitter import split_documents
from app.retrieval.vector_index import VectorIndex


def test_document_retrieval(synthetic_pdf):
    """Verify vector indexing, ranking and evidence relevance."""

    documents = load_pdf(str(synthetic_pdf))
    chunks = split_documents(documents)

    assert len(documents) == 3
    assert len(chunks) > 0

    index = VectorIndex()
    index.add_documents(chunks)

    assert index.count() == len(chunks)

    query = (
        "Which relational database stores "
        "inventory records and transactions?"
    )

    results = index.search(query, top_k=3)

    assert len(results) == min(3, len(chunks))

    assert all(
        results[i].score >= results[i + 1].score
        for i in range(len(results) - 1)
    )

    assert all(
        math.isfinite(result.score)
        for result in results
    )

    assert all(
        result.document.page_content.strip()
        for result in results
    )

    assert all(
        field in result.document.metadata
        for result in results
        for field in ("source", "page", "chunk_id")
    )

    assert "PostgreSQL" in results[0].document.page_content

    assert results[0].document.metadata["page"] == (
        documents[0].metadata["page"]
    )
