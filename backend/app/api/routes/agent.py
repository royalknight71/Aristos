"""Restricted agent-facing RAG gateway route."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator

from app.core.auth import require_agent_in_agent_mode
from app.core.config import get_settings
from app.generation.schemas import ChatAskRequest
from app.generation.service import answer_question
from app.policy.egress import (
    AgentEgressPermissions,
    apply_agent_egress_policy,
    build_denied_egress_response,
    decide_agent_egress,
)
from app.retrieval.schemas import (
    DEFAULT_TOP_K,
    MAX_QUESTION_LENGTH,
    MAX_TOP_K,
    MIN_TOP_K,
)
from app.storage.database import (
    CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
    SQLiteDatabase,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/agent",
    tags=["agent"],
    dependencies=[Depends(require_agent_in_agent_mode)],
)


class AgentAskRequest(BaseModel):
    """Restricted agent Q&A request bound to an explicit human approval."""

    model_config = ConfigDict(extra="forbid")

    approval_id: str
    question: str
    document_ids: list[str] | None = None
    top_k: StrictInt = Field(default=DEFAULT_TOP_K, ge=MIN_TOP_K, le=MAX_TOP_K)

    @field_validator("approval_id", mode="after")
    @classmethod
    def validate_approval_id(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed or len(trimmed) > 128:
            raise ValueError("approval_id must be a non-empty identifier")
        return trimmed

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

    @field_validator("document_ids", mode="after")
    @classmethod
    def validate_document_ids(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        if not cleaned or len(cleaned) != len(value):
            raise ValueError("document_ids must contain valid non-empty document IDs")
        return sorted(set(cleaned))


def _denied_response() -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_403_FORBIDDEN,
        content=build_denied_egress_response(),
    )


@router.post("/ask", response_model=None)
def ask_agent(payload: AgentAskRequest, request: Request) -> JSONResponse:
    """Execute scoped, human-approved grounded Q&A filtered through egress policy."""
    settings = getattr(request.app.state, "settings", None) or get_settings()
    db: SQLiteDatabase = request.app.state.database
    qdrant_client = request.app.state.qdrant_client

    # 1. Atomically validate and consume scoped human approval before retrieval/Gemini.
    outcome, approval = db.claim_agent_approval(
        payload.approval_id,
        operation="chat_ask",
        question=payload.question,
        requested_document_ids=payload.document_ids,
    )
    if outcome != "claimed" or approval is None:
        return _denied_response()

    effective_doc_ids = (
        tuple(payload.document_ids)
        if payload.document_ids is not None
        else approval.allowed_document_ids
    )
    if not effective_doc_ids:
        return _denied_response()

    # 2. Verify all approved documents are still eligible and hold Gemini consent.
    eligible_chunks = db.get_eligible_indexed_chunks(
        expected_provider=settings.embedding_provider,
        expected_embedding_identity=settings.embedding_identity,
        required_consent_scope=CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
        allowed_document_ids=effective_doc_ids,
    )
    eligible_doc_ids = {meta.document_id for meta in eligible_chunks.values()}
    if not set(effective_doc_ids).issubset(eligible_doc_ids):
        return _denied_response()

    # 3. Verify Phase 3A egress permissions before invoking Gemini.
    permissions = AgentEgressPermissions(
        gemini_processing_consented=True,
        share_generated_answer=approval.share_generated_answer,
        share_source_metadata=approval.share_source_metadata,
        share_source_excerpts=approval.share_source_excerpts,
        consent_valid=True,
        expired=False,
        revoked=False,
    )
    if not decide_agent_egress(permissions).allowed:
        return _denied_response()

    # 4. Reuse existing RAG pipeline strictly scoped to effective_doc_ids.
    try:
        chat_response = answer_question(
            ChatAskRequest(question=payload.question, top_k=payload.top_k),
            settings=settings,
            database=db,
            qdrant_client=qdrant_client,
            allowed_document_ids=effective_doc_ids,
        )
    except HTTPException as exc:
        if exc.status_code == status.HTTP_403_FORBIDDEN:
            return _denied_response()
        raise HTTPException(
            status_code=exc.status_code,
            detail="Agent RAG request failed safely",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected failure during restricted agent RAG execution")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Agent RAG request failed safely",
        ) from exc

    # 5. Post-generation revalidation of approval state, scope, and document eligibility.
    if not db.is_agent_approval_still_valid(approval.id):
        return _denied_response()

    allowed_doc_set = set(effective_doc_ids)
    if any(cit.document_id not in allowed_doc_set for cit in chat_response.citations):
        return _denied_response()

    post_eligible_chunks = db.get_eligible_indexed_chunks(
        expected_provider=settings.embedding_provider,
        expected_embedding_identity=settings.embedding_identity,
        required_consent_scope=CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
        allowed_document_ids=effective_doc_ids,
    )
    post_eligible_doc_ids = {meta.document_id for meta in post_eligible_chunks.values()}
    if not allowed_doc_set.issubset(post_eligible_doc_ids):
        return _denied_response()

    # 6. Apply Phase 3A allowlisted egress policy.
    filtered = apply_agent_egress_policy(chat_response, permissions=permissions)
    if not filtered.get("allowed", False):
        return JSONResponse(
            status_code=status.HTTP_403_FORBIDDEN,
            content=filtered,
        )
    return JSONResponse(status_code=status.HTTP_200_OK, content=filtered)
