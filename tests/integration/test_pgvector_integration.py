"""Real pgvector integration using isolated synthetic data."""

import os

import numpy as np
import psycopg
import pytest

from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

import app.retrieval.postgres_retriever as module


def test_real_pgvector_retrieval(monkeypatch):
    dsn = os.getenv("DOCUMIND_TEST_DATABASE_URL")

    if not dsn:
        pytest.skip("Isolated integration database not configured")

    with psycopg.connect(dsn) as connection:
        register_vector(connection)

        connection.execute("""
            CREATE TEMP TABLE document_chunks (
                content TEXT NOT NULL,
                metadata JSONB NOT NULL,
                embedding VECTOR(384) NOT NULL
            ) ON COMMIT DROP
        """)

        query_vector = np.zeros(384, dtype=np.float32)
        query_vector[0] = 1.0

        second_vector = np.zeros(384, dtype=np.float32)
        second_vector[0] = 0.8
        second_vector[1] = 0.6

        third_vector = np.zeros(384, dtype=np.float32)
        third_vector[1] = 1.0

        records = [
            ("Synthetic primary record", "doc-a", query_vector),
            ("Synthetic secondary record", "doc-a", second_vector),
            ("Synthetic unrelated record", "doc-b", third_vector),
        ]

        for content, document_id, embedding in records:
            connection.execute(
                """
                INSERT INTO document_chunks
                    (content, metadata, embedding)
                VALUES (%s, %s, %s)
                """,
                (
                    content,
                    Jsonb({
                        "source": "synthetic.pdf",
                        "page": 1,
                        "document_id": document_id,
                    }),
                    embedding,
                ),
            )

        from contextlib import nullcontext

        monkeypatch.setattr(
            module,
            "get_connection",
            lambda: nullcontext(connection),
        )

        monkeypatch.setattr(
            module,
            "embed_text",
            lambda query: query_vector,
        )

        retriever = module.PostgresRetriever()

        results = retriever.search(
            "Synthetic inventory query",
            top_k=3,
        )

        assert len(results) == 3

        assert [item.score for item in results] == pytest.approx(
            [1.0, 0.8, 0.0], abs=1e-6
        )

        scoped = retriever.search(
            "Synthetic inventory query",
            top_k=3,
            document_id="doc-a",
        )

        assert len(scoped) == 2

        assert all(
            item.document.metadata["document_id"] == "doc-a"
            for item in scoped
        )

        missing = retriever.search(
            "Synthetic inventory query",
            document_id="nonexistent",
        )

        assert missing == []
