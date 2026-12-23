from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class EvidenceAssessment(BaseModel):
    """Structured assessment of retrieved evidence."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    evidence_status: Literal[
        "sufficient",
        "partial",
        "insufficient",
    ]

    reason: str = Field(min_length=1)

    answer: str = ""

    citation_ids: list[str] = Field(
        default_factory=list
    )

    @field_validator("reason")
    @classmethod
    def validate_reason(cls, value: str) -> str:

        if not value.strip():
            raise ValueError(
                "Evidence reason cannot be empty."
            )

        return value.strip()


class EvidenceValidator:
    """Validate evidence decisions and source IDs."""

    @staticmethod
    def validate(
        assessment: EvidenceAssessment,
        allowed_citations: set[str],
    ) -> bool:

        if assessment.evidence_status != "sufficient":
            return False

        if not assessment.answer.strip():
            return False

        if not assessment.citation_ids:
            return False

        if len(assessment.citation_ids) != len(
            set(assessment.citation_ids)
        ):
            return False

        if not set(
            assessment.citation_ids
        ).issubset(allowed_citations):
            return False

        return True
