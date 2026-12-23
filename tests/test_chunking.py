"""Privacy-safe integration test for PDF ingestion and chunking."""

from app.ingestion.pdf_loader import load_pdf
from app.ingestion.text_splitter import split_documents


def test_synthetic_document_chunking(synthetic_pdf):
    """Verify extraction, chunking and metadata preservation."""

    documents = load_pdf(str(synthetic_pdf))

    assert len(documents) == 3

    chunks = split_documents(
        documents,
        chunk_size=800,
        chunk_overlap=120,
    )

    assert len(chunks) > 0

    for chunk in chunks:
        assert chunk.page_content.strip()

        assert "source" in chunk.metadata
        assert "page" in chunk.metadata
        assert "chunk_id" in chunk.metadata

        assert len(chunk.page_content) <= 800

    document_pages = {
        document.metadata["page"]
        for document in documents
    }

    chunk_pages = {
        chunk.metadata["page"]
        for chunk in chunks
    }

    assert len(document_pages) == 3
    assert chunk_pages == document_pages

    chunk_ids = [
        chunk.metadata["chunk_id"]
        for chunk in chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids))

    assert chunk_ids == list(range(len(chunks)))

    document_sources = {
        document.metadata["source"]
        for document in documents
    }

    chunk_sources = {
        chunk.metadata["source"]
        for chunk in chunks
    }

    assert chunk_sources == document_sources
