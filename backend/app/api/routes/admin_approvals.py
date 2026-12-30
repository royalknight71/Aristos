"""Human-controlled approval management routes for Agent Mode."""

from __future__ import annotations

import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
)

from app.core.auth import require_admin_in_agent_mode
from app.core.config import get_settings
from app.retrieval.schemas import MAX_QUESTION_LENGTH
from app.storage.database import (
    CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
    AgentApprovalRecord,
    SQLiteDatabase,
)

router = APIRouter(
    prefix="/admin/approvals",
    tags=["admin-approvals"],
    dependencies=[Depends(require_admin_in_agent_mode)],
)


class CreateApprovalRequest(BaseModel):
    """Validated payload for issuing a scoped short-lived human approval."""

    model_config = ConfigDict(extra="forbid")

    operation: Literal["chat_ask"] = "chat_ask"
    question: str
    allowed_document_ids: list[str]
    share_generated_answer: StrictBool = True
    share_source_metadata: StrictBool = False
    share_source_excerpts: StrictBool = False
    ttl_seconds: StrictInt | None = None
    max_uses: StrictInt | None = None

    @field_validator("question", mode="after")
    @classmethod
    def validate_question(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Question must not be empty")
        if len(trimmed) > MAX_QUESTION_LENGTH:
            raise ValueError(
                f"Question must not exceed {MAX_QUESTION_LENGTH} characters"
            )
        return trimmed

    @field_validator("allowed_document_ids", mode="after")
    @classmethod
    def validate_document_ids(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        if not cleaned or len(cleaned) != len(value):
            raise ValueError("allowed_document_ids must contain valid non-empty IDs")
        return sorted(set(cleaned))


class ApprovalRecordResponse(BaseModel):
    """Public metadata for a persisted human approval record."""

    approval_id: str
    operation: str
    bound_question: str
    allowed_document_ids: list[str]
    share_generated_answer: bool
    share_source_metadata: bool
    share_source_excerpts: bool
    created_at: str
    expires_at: str
    revoked_at: str | None = None
    max_uses: int = Field(ge=1)
    use_count: int = Field(ge=0)
    last_used_at: str | None = None


class ApprovalListResponse(BaseModel):
    approvals: list[ApprovalRecordResponse]


def _to_response(record: AgentApprovalRecord) -> ApprovalRecordResponse:
    return ApprovalRecordResponse(
        approval_id=record.id,
        operation=record.operation,
        bound_question=record.bound_question,
        allowed_document_ids=list(record.allowed_document_ids),
        share_generated_answer=record.share_generated_answer,
        share_source_metadata=record.share_source_metadata,
        share_source_excerpts=record.share_source_excerpts,
        created_at=record.created_at,
        expires_at=record.expires_at,
        revoked_at=record.revoked_at,
        max_uses=record.max_uses,
        use_count=record.use_count,
        last_used_at=record.last_used_at,
    )


@router.post("", response_model=ApprovalRecordResponse)
def create_approval(
    payload: CreateApprovalRequest,
    request: Request,
) -> ApprovalRecordResponse:
    """Issue a scoped, short-lived approval bound to question, docs, and egress level."""
    settings = getattr(request.app.state, "settings", None) or get_settings()
    db: SQLiteDatabase = request.app.state.database

    if not payload.share_generated_answer:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Approval must grant share_generated_answer=true to permit execution",
        )
    if payload.share_source_excerpts and not payload.share_source_metadata:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="share_source_excerpts requires share_source_metadata=true",
        )

    ttl = (
        payload.ttl_seconds
        if payload.ttl_seconds is not None
        else settings.agent_approval_default_ttl_seconds
    )
    if ttl <= 0 or ttl > settings.agent_approval_max_ttl_seconds:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"ttl_seconds must be between 1 and "
                f"{settings.agent_approval_max_ttl_seconds}"
            ),
        )

    max_uses = payload.max_uses if payload.max_uses is not None else 1
    if max_uses <= 0 or max_uses > settings.agent_approval_max_uses_limit:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"max_uses must be between 1 and "
                f"{settings.agent_approval_max_uses_limit}"
            ),
        )

    eligible_chunks = db.get_eligible_indexed_chunks(
        expected_provider=settings.embedding_provider,
        expected_embedding_identity=settings.embedding_identity,
        required_consent_scope=CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
        allowed_document_ids=payload.allowed_document_ids,
    )
    eligible_doc_ids = {meta.document_id for meta in eligible_chunks.values()}
    if not set(payload.allowed_document_ids).issubset(eligible_doc_ids):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "All approved documents must be ready, not pending deletion, "
                "and hold Gemini embedding_and_generation consent"
            ),
        )

    record = db.create_agent_approval(
        approval_id=str(uuid.uuid4()),
        operation=payload.operation,
        bound_question=payload.question,
        allowed_document_ids=payload.allowed_document_ids,
        share_generated_answer=payload.share_generated_answer,
        share_source_metadata=payload.share_source_metadata,
        share_source_excerpts=payload.share_source_excerpts,
        ttl_seconds=ttl,
        max_uses=max_uses,
    )
    return _to_response(record)


@router.get("", response_model=ApprovalListResponse)
def list_approvals(request: Request) -> ApprovalListResponse:
    """List human approval metadata records."""
    db: SQLiteDatabase = request.app.state.database
    records = db.list_agent_approvals()
    return ApprovalListResponse(
        approvals=[_to_response(record) for record in records]
    )


@router.post("/{approval_id}/revoke", response_model=ApprovalRecordResponse)
def revoke_approval(approval_id: str, request: Request) -> ApprovalRecordResponse:
    """Immediately revoke an existing approval record."""
    db: SQLiteDatabase = request.app.state.database
    record = db.revoke_agent_approval(approval_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Approval record not found",
        )
    return _to_response(record)
