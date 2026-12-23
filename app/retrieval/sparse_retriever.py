from langchain_core.documents import Document

from app.core.database import get_connection
from app.retrieval.vector_index import SearchResult


class SparseRetriever:
    """Flexible PostgreSQL full-text search retriever."""

    def search(
        self,
        query: str,
        top_k: int = 10,
        document_id: str | None = None,
    ) -> list[SearchResult]:

        if not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        sql = """
            WITH query_terms AS (
                SELECT unnest(
                    tsvector_to_array(
                        to_tsvector('english', %s)
                    )
                ) AS term
            ),

            search_query AS (
                SELECT string_agg(
                    quote_literal(term),
                    ' | '
                )::tsquery AS query
                FROM query_terms
            )

            SELECT
                dc.content,
                dc.metadata,
                ts_rank_cd(
                    to_tsvector(
                        'english', dc.content
                    ),
                    sq.query,
                    32
                ) AS score

            FROM document_chunks AS dc
            CROSS JOIN search_query AS sq

            WHERE sq.query IS NOT NULL

            AND to_tsvector(
                'english', dc.content
            ) @@ sq.query
        """

        params = [query]

        if document_id is not None:
            sql += """
                AND dc.metadata->>'document_id' = %s
            """
            params.append(document_id)

        sql += """
            ORDER BY score DESC, dc.id ASC
            LIMIT %s;
        """

        params.append(top_k)

        with get_connection() as conn:
            rows = conn.execute(
                sql,
                tuple(params),
            ).fetchall()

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
