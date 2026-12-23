import pytest

from pydantic import ValidationError

from app.services.evidence_validator import (
    EvidenceAssessment,
    EvidenceValidator,
)


@pytest.mark.parametrize(
    "status,answer,citations,expected",
    [
        (
            "sufficient",
            "The model uses binary classification.",
            ["S1"],
            True,
        ),
        (
            "sufficient",
            "The model uses binary classification.",
            ["S1", "S2"],
            True,
        ),
        (
            "partial",
            "Related information is available.",
            ["S1"],
            False,
        ),
        (
            "insufficient",
            "",
            [],
            False,
        ),
        (
            "sufficient",
            "",
            ["S1"],
            False,
        ),
        (
            "sufficient",
            "   ",
            ["S1"],
            False,
        ),
        (
            "sufficient",
            "An unsupported answer.",
            [],
            False,
        ),
        (
            "sufficient",
            "An answer with an invented citation.",
            ["S99"],
            False,
        ),
        (
            "sufficient",
            "An answer with mixed citations.",
            ["S1", "S99"],
            False,
        ),
        (
            "sufficient",
            "An answer with duplicate citations.",
            ["S1", "S1"],
            False,
        ),
    ],
)
def test_evidence_validation(
    status,
    answer,
    citations,
    expected,
):

    assessment = EvidenceAssessment(
        evidence_status=status,
        reason="Evidence assessment test.",
        answer=answer,
        citation_ids=citations,
    )

    result = EvidenceValidator.validate(
        assessment=assessment,
        allowed_citations={"S1", "S2"},
    )

    assert result is expected


def test_invalid_evidence_status():

    with pytest.raises(ValidationError):

        EvidenceAssessment(
            evidence_status="unknown",
            reason="Invalid status.",
        )


def test_empty_reason():

    with pytest.raises(ValidationError):

        EvidenceAssessment(
            evidence_status="sufficient",
            reason="   ",
        )


def test_unexpected_field():

    with pytest.raises(ValidationError):

        EvidenceAssessment(
            evidence_status="sufficient",
            reason="Valid reason.",
            confidence=0.99,
        )


def test_invalid_citation_type():

    with pytest.raises(ValidationError):

        EvidenceAssessment(
            evidence_status="sufficient",
            reason="Valid reason.",
            citation_ids="S1",
        )
