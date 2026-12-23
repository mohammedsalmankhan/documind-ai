
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

from app.core.database import get_connection
from app.db.vector_repository import VectorRepository
from app.ingestion.pdf_loader import load_pdf
from app.ingestion.text_splitter import split_documents


MAX_FILE_SIZE = 10 * 1024 * 1024


class DocumentValidationError(ValueError):
    """Raised when an uploaded document is invalid."""


class DocumentService:

    def __init__(self):
        self.repository = VectorRepository()

    def index_pdf(
        self,
        filename: str,
        content: bytes,
    ) -> dict:

        # Validate the uploaded file
        if not filename or not filename.lower().endswith(".pdf"):
            raise DocumentValidationError(
                "Only PDF files are supported."
            )

        if not content:
            raise DocumentValidationError(
                "The uploaded file is empty."
            )

        if len(content) > MAX_FILE_SIZE:
            raise DocumentValidationError(
                "File size exceeds the 10 MB limit."
            )

        if not content.startswith(b"%PDF-"):
            raise DocumentValidationError(
                "Invalid PDF file."
            )

        # Generate a unique content fingerprint
        document_id = hashlib.sha256(content).hexdigest()

        # Check whether the document is already indexed
        with get_connection() as conn:
            existing = conn.execute(
                """
                SELECT
                    COUNT(*),
                    COUNT(DISTINCT page)
                FROM document_chunks
                WHERE metadata->>'document_id' = %s
                """,
                (document_id,),
            ).fetchone()

        if existing[0] > 0:
            return {
                "document_id": document_id,
                "filename": Path(filename).name,
                "pages": existing[1],
                "chunks": existing[0],
                "status": "already_indexed",
            }

        # Process the PDF in a temporary directory
        with TemporaryDirectory() as temp_dir:

            pdf_path = Path(temp_dir) / "document.pdf"

            pdf_path.write_bytes(content)

            documents = load_pdf(pdf_path)

            for document in documents:

                document.metadata["source"] = (
                    f"{document_id}.pdf"
                )

                document.metadata["filename"] = (
                    Path(filename).name
                )

                document.metadata["document_id"] = (
                    document_id
                )

            chunks = split_documents(documents)

            indexed_count = (
                self.repository.add_documents(chunks)
            )

        return {
            "document_id": document_id,
            "filename": Path(filename).name,
            "pages": len(documents),
            "chunks": indexed_count,
            "status": "indexed",
        }

    def list_documents(self) -> list[dict]:

        query = """
            SELECT
                metadata->>'document_id' AS document_id,
                MIN(metadata->>'filename') AS filename,
                COUNT(DISTINCT page) AS pages,
                COUNT(*) AS chunks,
                MIN(created_at) AS indexed_at
            FROM document_chunks
            WHERE metadata->>'document_id' IS NOT NULL
            GROUP BY metadata->>'document_id'
            ORDER BY MIN(created_at) DESC;
        """

        with get_connection() as conn:
            rows = conn.execute(query).fetchall()

        return [
            {
                "document_id": row[0],
                "filename": row[1],
                "pages": row[2],
                "chunks": row[3],
                "indexed_at": row[4],
            }
            for row in rows
        ]
