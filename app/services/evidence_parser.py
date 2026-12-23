import re

from pydantic import ValidationError

from app.services.evidence_validator import (
    EvidenceAssessment,
    EvidenceValidator,
)


class EvidenceResponseError(ValueError):
    """Raised when a model response is invalid."""


def parse_evidence_response(
    raw_response: str,
) -> EvidenceAssessment:

    if not isinstance(raw_response, str):
        raise EvidenceResponseError(
            "Model response must be text."
        )

    if not raw_response.strip():
        raise EvidenceResponseError(
            "Model response is empty."
        )

    try:

        return EvidenceAssessment.model_validate_json(
            raw_response.strip()
        )

    except ValidationError as exc:

        raise EvidenceResponseError(
            "Invalid structured evidence response."
        ) from exc


def validate_grounded_response(
    assessment: EvidenceAssessment,
    allowed_citations: set[str],
) -> bool:

    if not EvidenceValidator.validate(
        assessment,
        allowed_citations,
    ):
        return False

    citation_groups = re.findall(
        r"\[(S\d+(?:\s*,\s*S\d+)*)\]",
        assessment.answer,
    )

    inline_citations = {
        citation.strip()
        for group in citation_groups
        for citation in group.split(",")
    }

    declared_citations = set(
        assessment.citation_ids
    )

    if inline_citations != declared_citations:
        return False

    return True
