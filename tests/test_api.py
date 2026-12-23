from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from google.genai.errors import ServerError, ClientError

from app.main import app


client = TestClient(app)


def test_root():

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["application"] == "DocuMind AI"


def test_health():

    with patch("app.api.routes.get_connection"):

        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["database"] == "connected"


def test_database_unavailable():

    with patch(
        "app.api.routes.get_connection",
        side_effect=ConnectionError("Database unavailable"),
    ):

        response = client.get("/health")

    assert response.status_code == 503


def test_ask_success():

    with patch("app.api.routes.RAGService") as mock_rag:

        mock_rag.return_value.ask.return_value = {
            "question": "Explain LSTM",
            "answer": "LSTM models sequential data [S1].",
            "sources": [
                {
                    "citation_id": "S1",
                    "source": "test.pdf",
                    "page": 1,
                    "chunk_id": 0,
                    "score": 0.85,
                }
            ],
            "status": "success",
        }

        response = client.post(
            "/api/v1/ask",
            json={
                "question": "Explain LSTM",
                "top_k": 4,
            },
        )

        mock_rag.return_value.ask.assert_called_once_with(
            question="Explain LSTM",
            top_k=4,
        )

    assert response.status_code == 200
    assert response.json()["status"] == "success"
    assert len(response.json()["sources"]) == 1


def test_insufficient_context():

    with patch("app.api.routes.RAGService") as mock_rag:

        mock_rag.return_value.ask.return_value = {
            "question": "How to cook biryani?",
            "answer": "Insufficient document context.",
            "sources": [],
            "status": "insufficient_context",
        }

        response = client.post(
            "/api/v1/ask",
            json={"question": "How to cook biryani?"},
        )

    assert response.status_code == 200
    assert response.json()["sources"] == []
    assert response.json()["status"] == "insufficient_context"


@pytest.mark.parametrize("top_k", [0, 100])
def test_invalid_top_k(top_k):

    with patch("app.api.routes.RAGService") as mock_rag:

        response = client.post(
            "/api/v1/ask",
            json={
                "question": "Explain LSTM",
                "top_k": top_k,
            },
        )

        mock_rag.assert_not_called()

    assert response.status_code == 422


@pytest.mark.parametrize("question", ["", "   "])
def test_empty_question(question):

    with patch("app.api.routes.RAGService") as mock_rag:

        response = client.post(
            "/api/v1/ask",
            json={"question": question},
        )

        mock_rag.assert_not_called()

    assert response.status_code == 422


def test_gemini_unavailable():

    with patch("app.api.routes.RAGService") as mock_rag:

        mock_rag.return_value.ask.side_effect = ServerError(
            503,
            {
                "error": {
                    "code": 503,
                    "message": "Model unavailable",
                    "status": "UNAVAILABLE",
                }
            },
            None,
        )

        response = client.post(
            "/api/v1/ask",
            json={"question": "Explain LSTM"},
        )

    assert response.status_code == 503


def test_gemini_rate_limit():

    with patch("app.api.routes.RAGService") as mock_rag:

        mock_rag.return_value.ask.side_effect = ClientError(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "Quota exceeded",
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
            None,
        )

        response = client.post(
            "/api/v1/ask",
            json={"question": "Explain LSTM"},
        )

    assert response.status_code == 429


def test_unexpected_error():

    with patch("app.api.routes.RAGService") as mock_rag:

        mock_rag.return_value.ask.side_effect = RuntimeError(
            "Unexpected failure"
        )

        response = client.post(
            "/api/v1/ask",
            json={"question": "Explain LSTM"},
        )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Unable to process the question."
    )