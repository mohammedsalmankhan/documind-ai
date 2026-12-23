"""Shared synthetic fixtures for privacy-safe automated tests."""

from pathlib import Path

import pytest

from pypdf import PdfWriter
from pypdf.generic import (
    DecodedStreamObject,
    DictionaryObject,
    NameObject,
)


SYNTHETIC_PAGES = (
    (
        "Database Architecture",
        "The fictional inventory system uses PostgreSQL "
        "as its primary relational database. "
        "PostgreSQL stores product records, inventory "
        "transactions and warehouse information. "
        "Database transactions maintain consistency "
        "when stock quantities are updated.",
    ),
    (
        "Application Security",
        "The fictional application implements role-based "
        "access control to manage user permissions. "
        "Administrators can assign roles and restrict "
        "access to protected resources. "
        "Encryption protects confidential information "
        "during storage and transmission.",
    ),
    (
        "System Monitoring",
        "The fictional monitoring service collects "
        "application latency and availability metrics. "
        "Operational dashboards display response times, "
        "request volumes and error rates. "
        "Monitoring helps engineers identify service "
        "degradation and investigate failures.",
    ),
)


def escape_pdf_text(value: str) -> str:
    """Escape characters used by PDF literal strings."""
    return (
        value.replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )


@pytest.fixture
def synthetic_pdf(tmp_path: Path) -> Path:
    """Generate a temporary PDF containing fictional content."""

    destination = tmp_path / "synthetic_inventory.pdf"

    writer = PdfWriter()

    for heading, content in SYNTHETIC_PAGES:

        page = writer.add_blank_page(
            width=612,
            height=792,
        )

        font = DictionaryObject({
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        })

        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({
                NameObject("/F1"): font,
            }),
        })

        lines = [heading]

        words = content.split()
        current_line = ""

        for word in words:
            candidate = f"{current_line} {word}".strip()

            if len(candidate) > 75:
                lines.append(current_line)
                current_line = word
            else:
                current_line = candidate

        if current_line:
            lines.append(current_line)

        operations = [
            "BT",
            "/F1 11 Tf",
            "50 740 Td",
            "16 TL",
        ]

        for index, line in enumerate(lines):
            if index:
                operations.append("T*")

            operations.append(
                f"({escape_pdf_text(line)}) Tj"
            )

        operations.append("ET")

        stream = DecodedStreamObject()
        stream.set_data(
            "\n".join(operations).encode("ascii")
        )

        page[NameObject("/Contents")] = stream

    writer.add_metadata({
        "/Title": "Synthetic Inventory System",
        "/Subject": "Fictional automated test fixture",
    })

    with destination.open("wb") as output:
        writer.write(output)

    return destination
