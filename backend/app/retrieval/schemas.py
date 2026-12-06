"""Pydantic schemas for semantic retrieval requests and responses."""

from pydantic import BaseModel, Field, StrictInt, field_validator

DEFAULT_TOP_K = 5
MIN_TOP_K = 1
MAX_TOP_K = 10
MAX_QUESTION_LENGTH = 2000


class RetrievalSearchRequest(BaseModel):
    """Validated request body for semantic document chunk retrieval."""

    question: str
    top_k: StrictInt = Field(default=DEFAULT_TOP_K, ge=MIN_TOP_K, le=MAX_TOP_K)

    @field_validator("question", mode="after")
    @classmethod
    def validate_question(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Question must not be empty or whitespace-only")
        if len(trimmed) > MAX_QUESTION_LENGTH:
            raise ValueError(
                f"Question must not exceed {MAX_QUESTION_LENGTH} characters"
            )
        return trimmed


class RetrievedChunk(BaseModel):
    """Single ranked document chunk returned from semantic search."""

    document_id: str
    chunk_id: str
    chunk_index: int = Field(ge=0)
    original_filename: str
    page_refs: list[int]
    text: str
    score: float


class RetrievalSearchResponse(BaseModel):
    """Structured response payload for semantic retrieval."""

    question: str
    results: list[RetrievedChunk]
    total_results: int = Field(ge=0)
