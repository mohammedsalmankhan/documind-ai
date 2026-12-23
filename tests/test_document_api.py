
from datetime import datetime, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.services.document_service import (
    DocumentValidationError,
    MAX_FILE_SIZE,
)
from app.ingestion.pdf_loader import PDFIngestionError


client = TestClient(app)

DOCUMENT_ID = "a" * 64

PDF_CONTENT = b"%PDF-1.7 mock PDF content"

UPLOAD_URL = "/api/v1/documents/upload"

DOCUMENTS_URL = "/api/v1/documents"

ASK_URL = "/api/v1/ask"


# ==========================================
# PDF UPLOAD TESTS
# ==========================================

def test_upload_success():

    with patch(
        "app.api.routes.DocumentService"
    ) as mock_service:

        mock_service.return_value.index_pdf.return_value = {
            "document_id": DOCUMENT_ID,
            "filename": "research.pdf",
            "pages": 8,
            "chunks": 64,
            "status": "indexed",
        }

        response = client.post(
            UPLOAD_URL,
            files={
                "file": (
                    "research.pdf",
                    PDF_CONTENT,
                    "application/pdf",
                )
            },
        )

        assert response.status_code == 200
        assert response.json()["status"] == "indexed"
        assert response.json()["chunks"] == 64

        mock_service.return_value.index_pdf.assert_called_once_with(
            filename="research.pdf",
            content=PDF_CONTENT,
        )


def test_duplicate_upload():

    with patch(
        "app.api.routes.DocumentService"
    ) as mock_service:

        mock_service.return_value.index_pdf.return_value = {
            "document_id": DOCUMENT_ID,
            "filename": "research.pdf",
            "pages": 8,
            "chunks": 64,
            "status": "already_indexed",
        }

        response = client.post(
            UPLOAD_URL,
            files={
                "file": (
                    "research.pdf",
                    PDF_CONTENT,
                    "application/pdf",
                )
            },
        )

        assert response.status_code == 200

        assert response.json()["status"] == (
            "already_indexed"
        )


def test_invalid_upload():

    with patch(
        "app.api.routes.DocumentService"
    ) as mock_service:

        mock_service.return_value.index_pdf.side_effect = (
            DocumentValidationError(
                "Only PDF files are supported."
            )
        )

        response = client.post(
            UPLOAD_URL,
            files={
                "file": (
                    "test.txt",
                    b"Hello World",
                    "text/plain",
                )
            },
        )

        assert response.status_code == 400


def test_oversized_upload():

    with patch(
        "app.api.routes.DocumentService"
    ) as mock_service:

        response = client.post(
            UPLOAD_URL,
            files={
                "file": (
                    "large.pdf",
                    b"x" * (MAX_FILE_SIZE + 1),
                    "application/pdf",
                )
            },
        )

        assert response.status_code == 413

        mock_service.assert_not_called()


def test_unreadable_pdf():

    with patch(
        "app.api.routes.DocumentService"
    ) as mock_service:

        mock_service.return_value.index_pdf.side_effect = (
            PDFIngestionError("Unable to read PDF.")
        )

        response = client.post(
            UPLOAD_URL,
            files={
                "file": (
                    "broken.pdf",
                    PDF_CONTENT,
                    "application/pdf",
                )
            },
        )

        assert response.status_code == 422


def test_missing_upload_file():

    response = client.post(UPLOAD_URL)

    assert response.status_code == 422


def test_upload_internal_error():

    with patch(
        "app.api.routes.DocumentService"
    ) as mock_service:

        mock_service.return_value.index_pdf.side_effect = (
            RuntimeError("Database failure")
        )

        response = client.post(
            UPLOAD_URL,
            files={
                "file": (
                    "research.pdf",
                    PDF_CONTENT,
                    "application/pdf",
                )
            },
        )

        assert response.status_code == 500


# ==========================================
# DOCUMENT LISTING TESTS
# ==========================================

def test_document_listing():

    with patch(
        "app.api.routes.DocumentService"
    ) as mock_service:

        mock_service.return_value.list_documents.return_value = [
            {
                "document_id": DOCUMENT_ID,
                "filename": "research.pdf",
                "pages": 8,
                "chunks": 64,
                "indexed_at": datetime.now(timezone.utc),
            }
        ]

        response = client.get(DOCUMENTS_URL)

        assert response.status_code == 200

        data = response.json()

        assert data["total_documents"] == 1

        assert data["documents"][0]["filename"] == (
            "research.pdf"
        )


def test_empty_document_listing():

    with patch(
        "app.api.routes.DocumentService"
    ) as mock_service:

        mock_service.return_value.list_documents.return_value = []

        response = client.get(DOCUMENTS_URL)

        assert response.status_code == 200

        assert response.json() == {
            "total_documents": 0,
            "documents": [],
        }


def test_document_listing_error():

    with patch(
        "app.api.routes.DocumentService"
    ) as mock_service:

        mock_service.return_value.list_documents.side_effect = (
            RuntimeError("Database unavailable")
        )

        response = client.get(DOCUMENTS_URL)

        assert response.status_code == 500


# ==========================================
# DOCUMENT-SPECIFIC RAG TESTS
# ==========================================

def test_document_specific_question():

    with patch(
        "app.api.routes.RAGService"
    ) as mock_rag:

        mock_rag.return_value.ask.return_value = {
            "question": "Explain LSTM.",
            "answer": "LSTM models sequential data. [S1]",
            "sources": [
                {
                    "citation_id": "S1",
                    "source": "research.pdf",
                    "page": 1,
                    "chunk_id": 0,
                    "score": 0.85,
                }
            ],
            "status": "success",
        }

        response = client.post(
            ASK_URL,
            json={
                "question": "Explain LSTM.",
                "top_k": 4,
                "document_id": DOCUMENT_ID,
            },
        )

        assert response.status_code == 200

        assert response.json()["status"] == "success"

        mock_rag.return_value.ask.assert_called_once_with(
            question="Explain LSTM.",
            top_k=4,
            document_id=DOCUMENT_ID,
        )


def test_invalid_document_id():

    with patch(
        "app.api.routes.RAGService"
    ) as mock_rag:

        response = client.post(
            ASK_URL,
            json={
                "question": "Explain LSTM.",
                "document_id": "invalid-id",
            },
        )

        assert response.status_code == 422

        mock_rag.assert_not_called()


def test_unknown_document():

    with patch(
        "app.api.routes.RAGService"
    ) as mock_rag:

        mock_rag.return_value.ask.return_value = {
            "question": "Explain LSTM.",
            "answer": (
                "I cannot answer this question based on "
                "the available documents."
            ),
            "sources": [],
            "status": "insufficient_context",
        }

        response = client.post(
            ASK_URL,
            json={
                "question": "Explain LSTM.",
                "document_id": "0" * 64,
            },
        )

        assert response.status_code == 200

        assert response.json()["status"] == (
            "insufficient_context"
        )

        assert response.json()["sources"] == []
