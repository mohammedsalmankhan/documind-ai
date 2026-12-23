import numpy as np

from langchain_core.documents import Document
from pgvector.psycopg import register_vector

from app.core.database import get_connection
from app.services.embeddings import embed_text
from app.retrieval.vector_index import SearchResult


class PostgresRetriever:

    def search(
        self,
        query: str,
        top_k: int = 3,
        document_id: str | None = None,
    ) -> list[SearchResult]:

        # Validate input
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        # Generate the question embedding
        query_vector = np.asarray(
            embed_text(query),
            dtype=np.float32,
        )

        # Search across all documents
        if document_id is None:

            sql = """
                SELECT
                    content,
                    metadata,
                    1 - (embedding <=> %s) AS score
                FROM document_chunks
                ORDER BY embedding <=> %s
                LIMIT %s;
            """

            params = (
                query_vector,
                query_vector,
                top_k,
            )

        # Search only the selected document
        else:

            sql = """
                SELECT
                    content,
                    metadata,
                    1 - (embedding <=> %s) AS score
                FROM document_chunks
                WHERE metadata->>'document_id' = %s
                ORDER BY embedding <=> %s
                LIMIT %s;
            """

            params = (
                query_vector,
                document_id,
                query_vector,
                top_k,
            )

        # Execute vector search
        with get_connection() as conn:

            register_vector(conn)

            rows = conn.execute(
                sql,
                params,
            ).fetchall()

        # Convert database records into search results
        results = []

        for content, metadata, score in rows:

            document = Document(
                page_content=content,
                metadata=metadata,
            )

            results.append(
                SearchResult(
                    document=document,
                    score=float(score),
                )
            )

        return results
