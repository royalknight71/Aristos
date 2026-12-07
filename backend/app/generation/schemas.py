"""Pydantic schemas for grounded answer generation requests, responses, and model output."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.retrieval.schemas import RetrievalSearchRequest

INSUFFICIENT_EVIDENCE_ANSWER = (
    "I could not find sufficient evidence in the uploaded documents to answer this question reliably."
)


class ChatAskRequest(RetrievalSearchRequest):
    """Validated request body for grounded question answering.

    Reuses the Day 4 retrieval request validation rules for ``question``
    (trimmed non-empty string up to 2,000 characters, Unicode preserved) and
    ``top_k`` (strict integer between 1 and 10, default 5).
    """


class Citation(BaseModel):
    """Authoritative backend-resolved citation for a single supplied source chunk."""

    source_id: str
    document_id: str
    chunk_id: str
    chunk_index: int = Field(ge=0)
    original_filename: str
    page_refs: list[int]
    excerpt: str


class ChatAskResponse(BaseModel):
    """Public response payload returned by ``POST /chat/ask``."""

    question: str
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    citations: list[Citation]


class GeneratedStatement(BaseModel):
    """Single factual statement produced by the generation model."""

    model_config = ConfigDict(extra="forbid")

    text: str
    source_ids: list[str]


class GeneratedAnswerPayload(BaseModel):
    """Internal structured output schema enforced on the Gemini generation call."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["answered", "insufficient_evidence"]
    statements: list[GeneratedStatement]


GENERATED_ANSWER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": ["answered", "insufficient_evidence"],
            "description": (
                "Use 'answered' only when the supplied evidence supports the answer; "
                "otherwise use 'insufficient_evidence'."
            ),
        },
        "statements": {
            "type": "array",
            "description": (
                "Ordered factual statements supporting the answer when status is 'answered'. "
                "Must be an empty array [] when status is 'insufficient_evidence'."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": (
                            "A concise factual statement grounded strictly in the cited sources, "
                            "written in the language of the user's question."
                        ),
                    },
                    "source_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": (
                            "Non-empty list of supplied source identifiers (e.g. S1) "
                            "that directly support this statement."
                        ),
                    },
                },
                "required": ["text", "source_ids"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["status", "statements"],
    "additionalProperties": False,
}
