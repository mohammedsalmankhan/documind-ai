
from pathlib import Path

from pypdf import PdfReader
from langchain_core.documents import Document


class PDFIngestionError(Exception):
    """Raised when a PDF cannot be processed."""


def load_pdf(file_path: str | Path) -> list[Document]:
    """
    Extract text from a PDF and return one Document per page.

    Each Document preserves its source filename,
    page number and total page count.
    """

    path = Path(file_path)

    if not path.exists():
        raise PDFIngestionError(
            f"PDF file not found: {path}"
        )

    if path.suffix.lower() != ".pdf":
        raise PDFIngestionError(
            "Only PDF files are supported."
        )

    try:
        reader = PdfReader(str(path))

        if reader.is_encrypted:
            raise PDFIngestionError(
                "Encrypted PDFs are not supported yet."
            )

        documents = []

        total_pages = len(reader.pages)

        for page_number, page in enumerate(
            reader.pages, start=1
        ):
            text = page.extract_text() or ""

            if not text.strip():
                continue

            document = Document(
                page_content=text.strip(),
                metadata={
                    "source": path.name,
                    "page": page_number,
                    "total_pages": total_pages,
                },
            )

            documents.append(document)

        if not documents:
            raise PDFIngestionError(
                "No extractable text found in this PDF."
            )

        return documents

    except PDFIngestionError:
        raise

    except Exception as error:
        raise PDFIngestionError(
            f"Failed to process PDF: {error}"
        ) from error
