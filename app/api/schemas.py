
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class AskRequest(BaseModel):

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Question about indexed documents",
    )

    top_k: int = Field(
        default=10,
        ge=1,
        le=10,
    )

    document_id: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
        description=(
            "Optional SHA-256 document ID. "
            "If omitted, search all documents."
        ),
    )


class SourceResponse(BaseModel):

    citation_id: str
    source: str
    page: int
    chunk_id: int
    score: float


class AskResponse(BaseModel):

    question: str
    answer: str
    sources: list[SourceResponse]

    status: Literal[
        "success",
        "insufficient_context",
        "unverified_answer",
    ]


class DocumentUploadResponse(BaseModel):

    document_id: str
    filename: str
    pages: int
    chunks: int

    status: Literal[
        "indexed",
        "already_indexed",
    ]


class DocumentInfo(BaseModel):

    document_id: str
    filename: str
    pages: int
    chunks: int
    indexed_at: datetime


class DocumentListResponse(BaseModel):

    total_documents: int
    documents: list[DocumentInfo]
