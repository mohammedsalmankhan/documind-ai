"""Deterministic PostgreSQL retriever unit tests."""

from unittest.mock import MagicMock

import numpy as np
import pytest

import app.retrieval.postgres_retriever as module

from app.retrieval.postgres_retriever import PostgresRetriever


@pytest.fixture
def mocked_database(monkeypatch):
    connection = MagicMock()

    connection.__enter__.return_value = connection

    connection.execute.return_value.fetchall.return_value = [
        (
            "Synthetic inventory database.",
            {
                "source": "synthetic.pdf",
                "page": 1,
                "document_id": "synthetic-document",
            },
            0.95,
        ),
        (
            "Synthetic inventory transactions.",
            {
                "source": "synthetic.pdf",
                "page": 2,
                "document_id": "synthetic-document",
            },
            0.80,
        ),
        (
            "Synthetic warehouse information.",
            {
                "source": "synthetic.pdf",
                "page": 3,
                "document_id": "synthetic-document",
            },
            0.65,
        ),
    ]

    embedding = np.ones(384, dtype=np.float32)

    monkeypatch.setattr(
        module, "embed_text", lambda query: embedding
    )

    monkeypatch.setattr(
        module, "get_connection", lambda: connection
    )

    register = MagicMock()

    monkeypatch.setattr(
        module, "register_vector", register
    )

    return connection, register


def test_postgres_retrieval(mocked_database):
    connection, register = mocked_database

    results = PostgresRetriever().search(
        "Where are inventory records stored?",
        top_k=3,
    )

    assert len(results) == 3

    assert [result.score for result in results] == [
        0.95, 0.80, 0.65
    ]

    assert all(
        -1.00001 <= result.score <= 1.00001
        for result in results
    )

    assert results[0].document.metadata["page"] == 1

    assert results[0].document.page_content == (
        "Synthetic inventory database."
    )

    sql, params = connection.execute.call_args.args

    assert "embedding <=> %s" in sql
    assert "ORDER BY" in sql
    assert "LIMIT %s" in sql
    assert "WHERE" not in sql

    assert params[-1] == 3
    assert params[0].shape == (384,)
    assert params[0].dtype == np.float32

    register.assert_called_once_with(connection)


def test_postgres_document_scope(mocked_database):
    connection, _ = mocked_database

    PostgresRetriever().search(
        "Inventory records",
        top_k=3,
        document_id="synthetic-document",
    )

    sql, params = connection.execute.call_args.args

    assert "metadata->>'document_id' = %s" in sql
    assert params[1] == "synthetic-document"
    assert params[-1] == 3


@pytest.mark.parametrize("query", ["", "   "])
def test_postgres_rejects_empty_query(query):
    with pytest.raises(ValueError, match="empty"):
        PostgresRetriever().search(query)


@pytest.mark.parametrize("top_k", [0, -1])
def test_postgres_rejects_invalid_top_k(top_k):
    with pytest.raises(ValueError, match="positive"):
        PostgresRetriever().search(
            "Inventory", top_k=top_k
        )
