"""Security and integration tests for the local indexing utility."""

import sys
from unittest.mock import patch

import pytest

from scripts.index_document import main


def invoke_cli(monkeypatch, path, confirmed=True):
    """Invoke the CLI without starting another process."""

    arguments = [
        "index_document",
        str(path),
    ]

    if confirmed:
        arguments.append("--confirm")

    monkeypatch.setattr(sys, "argv", arguments)

    return main()


@pytest.fixture
def mock_service():
    """Replace the ingestion service with a non-operational mock."""

    with patch(
        "app.services.document_service.DocumentService"
    ) as service:
        yield service


def test_confirmation_required(
    monkeypatch, synthetic_pdf, mock_service
):
    assert invoke_cli(
        monkeypatch,
        synthetic_pdf,
        confirmed=False,
    ) == 2

    mock_service.assert_not_called()


def test_missing_file_rejected(
    monkeypatch, tmp_path, mock_service
):
    assert invoke_cli(
        monkeypatch,
        tmp_path / "missing.pdf",
    ) == 2

    mock_service.assert_not_called()


@pytest.mark.parametrize(
    "filename,content",
    [
        ("invalid.txt", b"Fictional content"),
        ("invalid.pdf", b"Invalid PDF signature"),
        ("empty.pdf", b""),
    ],
)
def test_invalid_input_rejected(
    monkeypatch,
    tmp_path,
    mock_service,
    filename,
    content,
):
    path = tmp_path / filename
    path.write_bytes(content)

    assert invoke_cli(monkeypatch, path) == 2

    mock_service.assert_not_called()


def test_oversized_pdf_rejected(
    monkeypatch, tmp_path, mock_service
):
    path = tmp_path / "oversized.pdf"

    with path.open("wb") as output:
        output.write(b"%PDF-1.4\n")
        output.truncate(10 * 1024 * 1024 + 1)

    assert invoke_cli(monkeypatch, path) == 2

    mock_service.assert_not_called()


def test_symbolic_link_rejected(
    monkeypatch, tmp_path, synthetic_pdf, mock_service
):
    path = tmp_path / "linked.pdf"
    path.symlink_to(synthetic_pdf)

    assert invoke_cli(monkeypatch, path) == 2

    mock_service.assert_not_called()


def test_valid_pdf_delegates_to_document_service(
    monkeypatch, synthetic_pdf, mock_service, capsys
):
    assert invoke_cli(
        monkeypatch,
        synthetic_pdf,
    ) == 0

    mock_service.assert_called_once_with()

    mock_service.return_value.index_pdf.assert_called_once_with(
        filename=synthetic_pdf.name,
        content=synthetic_pdf.read_bytes(),
    )

    output = capsys.readouterr()

    assert "request completed" in output.out
    assert str(synthetic_pdf) not in output.out
    assert not output.err


def test_service_error_does_not_expose_details(
    monkeypatch, synthetic_pdf, mock_service, capsys
):
    synthetic_sensitive_value = (
        "SYNTHETIC_PRIVATE_ERROR_DETAIL"
    )

    mock_service.return_value.index_pdf.side_effect = (
        RuntimeError(synthetic_sensitive_value)
    )

    assert invoke_cli(
        monkeypatch,
        synthetic_pdf,
    ) == 1

    mock_service.return_value.index_pdf.assert_called_once()

    output = capsys.readouterr()

    assert "RuntimeError" in output.out
    assert synthetic_sensitive_value not in output.out
    assert synthetic_sensitive_value not in output.err
    assert str(synthetic_pdf) not in output.out
