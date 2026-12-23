"""Explicit local document indexing through the standard ingestion service."""

import argparse
from pathlib import Path


MAX_FILE_SIZE = 10 * 1024 * 1024


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Index a local PDF using DocuMind AI."
    )

    parser.add_argument(
        "pdf_path",
        type=Path,
        help="Path to a PDF you are authorised to process.",
    )

    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Explicitly authorise database indexing.",
    )

    args = parser.parse_args()

    if not args.confirm:
        print("Indexing blocked: explicit confirmation required.")
        return 2

    path = args.pdf_path

    try:
        if path.is_symlink() or not path.is_file():
            print("Indexing blocked: invalid input file.")
            return 2

        if path.suffix.lower() != ".pdf":
            print("Indexing blocked: PDF input required.")
            return 2

        with path.open("rb") as source:
            content = source.read(MAX_FILE_SIZE + 1)

    except OSError:
        print("Indexing blocked: unable to read input file.")
        return 2

    if not content or len(content) > MAX_FILE_SIZE:
        print("Indexing blocked: invalid file size.")
        return 2

    if not content.startswith(b"%PDF-"):
        print("Indexing blocked: invalid PDF signature.")
        return 2

    try:
        from app.services.document_service import DocumentService

        service = DocumentService()

        service.index_pdf(
            filename=path.name,
            content=content,
        )

    except Exception as error:
        print(
            "Indexing unsuccessful:",
            type(error).__name__,
        )
        return 1

    print("Document ingestion request completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
