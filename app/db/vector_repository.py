import numpy as np

from langchain_core.documents import Document
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from app.core.database import get_connection
from app.services.embeddings import embed_documents


class VectorRepository:

    def add_documents(
        self,
        documents: list[Document],
    ) -> int:
        """
        Generate embeddings and store document
        chunks in PostgreSQL.
        """

        if not documents:
            return 0

        texts = [
            document.page_content
            for document in documents
        ]

        vectors = embed_documents(texts)

        records = []

        for document, vector in zip(
            documents, vectors, strict=True
        ):

            if len(vector) != 384:
                raise ValueError(
                    "Expected 384-dimensional embedding."
                )

            records.append((
                document.metadata["source"],
                document.metadata["page"],
                document.metadata["chunk_id"],
                document.page_content,
                np.asarray(vector, dtype=np.float32),
                Jsonb(document.metadata),
            ))

        query = """
            INSERT INTO document_chunks (
                source,
                page,
                chunk_id,
                content,
                embedding,
                metadata
            )
            VALUES (%s, %s, %s, %s, %s, %s)

            ON CONFLICT (source, page, chunk_id)
            DO UPDATE SET
                content = EXCLUDED.content,
                embedding = EXCLUDED.embedding,
                metadata = EXCLUDED.metadata;
        """

        with get_connection() as conn:

            register_vector(conn)

            with conn.cursor() as cursor:

                cursor.executemany(query, records)

        return len(records)

    def count(self) -> int:
        """
        Return the total number of stored chunks.
        """

        with get_connection() as conn:

            result = conn.execute(
                "SELECT COUNT(*) FROM document_chunks"
            ).fetchone()

            return result[0]