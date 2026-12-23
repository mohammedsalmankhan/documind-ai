
import hashlib

import pytest

from unittest.mock import patch
from langchain_core.documents import Document

from app.services.document_service import (
    DocumentService,
    DocumentValidationError,
    MAX_FILE_SIZE,
)


PDF_CONTENT = b"%PDF-1.7 mock PDF content"

DOCUMENT_ID = hashlib.sha256(
    PDF_CONTENT
).hexdigest()


# ==========================================
# FILE VALIDATION TESTS
# ==========================================

def test_invalid_file_extension():

    service = DocumentService()

    with pytest.raises(DocumentValidationError):
        service.index_pdf(
            "test.txt",
            b"Hello World",
        )


def test_empty_pdf():

    service = DocumentService()

    with pytest.raises(DocumentValidationError):
        service.index_pdf(
            "empty.pdf",
            b"",
        )


def test_invalid_pdf_signature():

    service = DocumentService()

    with pytest.raises(DocumentValidationError):
        service.index_pdf(
            "fake.pdf",
            b"Not a PDF",
        )


def test_file_size_limit():

    service = DocumentService()

    oversized_content = (
        b"%PDF-" + b"x" * MAX_FILE_SIZE
    )

    with pytest.raises(DocumentValidationError):
        service.index_pdf(
            "large.pdf",
            oversized_content,
        )


# ==========================================
# SUCCESSFUL DOCUMENT INDEXING
# ==========================================

def test_successful_document_indexing():

    with (
        patch(
            "app.services.document_service.get_connection"
        ) as mock_connection,

        patch(
            "app.services.document_service.load_pdf"
        ) as mock_loader,

        patch(
            "app.services.document_service.split_documents"
        ) as mock_splitter,

        patch(
            "app.services.document_service.VectorRepository"
        ) as mock_repository,
    ):

        connection = (
            mock_connection.return_value
            .__enter__.return_value
        )

        connection.execute.return_value.fetchone.return_value = (
            0, 0
        )

        document = Document(
            page_content="LSTM detects attacks.",
            metadata={
                "source": "document.pdf",
                "page": 1,
            },
        )

        mock_loader.return_value = [document]

        mock_splitter.return_value = [document]

        repository = mock_repository.return_value

        repository.add_documents.return_value = 1

        service = DocumentService()

        result = service.index_pdf(
            "research.pdf",
            PDF_CONTENT,
        )

        assert result["status"] == "indexed"

        assert result["document_id"] == DOCUMENT_ID

        assert result["filename"] == "research.pdf"

        assert result["pages"] == 1

        assert result["chunks"] == 1

        assert document.metadata["document_id"] == DOCUMENT_ID

        assert document.metadata["filename"] == "research.pdf"

        assert document.metadata["source"] == (
            f"{DOCUMENT_ID}.pdf"
        )

        repository.add_documents.assert_called_once_with(
            [document]
        )


# ==========================================
# DUPLICATE DETECTION
# ==========================================

def test_duplicate_document():

    with (
        patch(
            "app.services.document_service.get_connection"
        ) as mock_connection,

        patch(
            "app.services.document_service.VectorRepository"
        ) as mock_repository,

        patch(
            "app.services.document_service.load_pdf"
        ) as mock_loader,
    ):

        connection = (
            mock_connection.return_value
            .__enter__.return_value
        )

        connection.execute.return_value.fetchone.return_value = (
            64, 8
        )

        service = DocumentService()

        result = service.index_pdf(
            "research.pdf",
            PDF_CONTENT,
        )

        assert result["status"] == "already_indexed"

        assert result["document_id"] == DOCUMENT_ID

        assert result["chunks"] == 64

        assert result["pages"] == 8

        mock_loader.assert_not_called()

        repository = mock_repository.return_value

        repository.add_documents.assert_not_called()


# ==========================================
# DOCUMENT LISTING
# ==========================================

def test_list_documents():

    from datetime import datetime, timezone

    indexed_at = datetime.now(timezone.utc)

    with patch(
        "app.services.document_service.get_connection"
    ) as mock_connection:

        connection = (
            mock_connection.return_value
            .__enter__.return_value
        )

        connection.execute.return_value.fetchall.return_value = [
            (
                DOCUMENT_ID,
                "research.pdf",
                8,
                64,
                indexed_at,
            )
        ]

        service = DocumentService()

        documents = service.list_documents()

        assert len(documents) == 1

        assert documents[0]["document_id"] == DOCUMENT_ID

        assert documents[0]["filename"] == "research.pdf"

        assert documents[0]["pages"] == 8

        assert documents[0]["chunks"] == 64

        assert documents[0]["indexed_at"] == indexed_at


def test_empty_document_list():

    with patch(
        "app.services.document_service.get_connection"
    ) as mock_connection:

        connection = (
            mock_connection.return_value
            .__enter__.return_value
        )

        connection.execute.return_value.fetchall.return_value = []

        service = DocumentService()

        assert service.list_documents() == []
