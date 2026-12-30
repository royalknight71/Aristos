"""Fail-closed agent egress policy foundation.

Separates external AI provider processing consent (Google Gemini) from
cloud-agent output sharing permissions:
1. No document-derived output (default / fail-closed denial)
2. Approved generated answer only
3. Separately approved source metadata (without excerpts)
4. Separately approved verbatim source excerpts (requires metadata permission)

This module is intentionally isolated from active routes in Phase 3A and
preserves authoritative ChatAskResponse citation validation.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import ValidationError

from app.generation.schemas import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    ChatAskResponse,
    Citation,
)
from app.integrations.gemini import sanitize_document_title

DENIED_EGRESS_MESSAGE = (
    "Agent output sharing is denied until explicit user consent is verified."
)

_SOURCE_ID_PATTERN = re.compile(r"^S[1-9]\d*$")
_INLINE_TAG_PATTERN = re.compile(r"\[(S[1-9]\d*)\]")


class EgressDecisionLevel(StrEnum):
    """Explicit agent output exposure levels ordered from strictest to broadest."""

    NO_DOCUMENT_OUTPUT = "no_document_output"
    ANSWER_ONLY = "answer_only"
    ANSWER_WITH_METADATA = "answer_with_metadata"
    ANSWER_WITH_EXCERPTS = "answer_with_excerpts"


ALLOWED_TOP_LEVEL_FIELDS: dict[EgressDecisionLevel, frozenset[str]] = {
    EgressDecisionLevel.NO_DOCUMENT_OUTPUT: frozenset(
        {"allowed", "decision", "status", "message"}
    ),
    EgressDecisionLevel.ANSWER_ONLY: frozenset(
        {"allowed", "decision", "status", "answer"}
    ),
    EgressDecisionLevel.ANSWER_WITH_METADATA: frozenset(
        {"allowed", "decision", "status", "answer", "citations"}
    ),
    EgressDecisionLevel.ANSWER_WITH_EXCERPTS: frozenset(
        {"allowed", "decision", "status", "answer", "citations"}
    ),
}

ALLOWED_CITATION_FIELDS: dict[EgressDecisionLevel, frozenset[str]] = {
    EgressDecisionLevel.NO_DOCUMENT_OUTPUT: frozenset(),
    EgressDecisionLevel.ANSWER_ONLY: frozenset(),
    EgressDecisionLevel.ANSWER_WITH_METADATA: frozenset(
        {
            "source_id",
            "document_id",
            "chunk_id",
            "chunk_index",
            "original_filename",
            "page_refs",
        }
    ),
    EgressDecisionLevel.ANSWER_WITH_EXCERPTS: frozenset(
        {
            "source_id",
            "document_id",
            "chunk_id",
            "chunk_index",
            "original_filename",
            "page_refs",
            "excerpt",
        }
    ),
}


@dataclass(frozen=True)
class AgentEgressPermissions:
    """Explicit human-controlled consent flags for agent egress evaluation.

    All permissions default to False (fail-closed). Existing Gemini processing
    consent does not grant any agent output sharing permission.
    """

    gemini_processing_consented: bool = False
    share_generated_answer: bool = False
    share_source_metadata: bool = False
    share_source_excerpts: bool = False
    consent_valid: bool = True
    expired: bool = False
    revoked: bool = False


@dataclass(frozen=True)
class AgentEgressDecision:
    """Evaluated policy decision with strict allowlist metadata."""

    level: EgressDecisionLevel
    allowed: bool
    reason: str


def _is_strict_true(value: object) -> bool:
    return type(value) is bool and value is True


def _is_strict_false(value: object) -> bool:
    return type(value) is bool and value is False


def decide_agent_egress(
    permissions: AgentEgressPermissions | None,
) -> AgentEgressDecision:
    """Evaluate agent-egress permissions fail-closed.

    Missing, non-boolean, invalid, expired, or revoked consent states always
    resolve to NO_DOCUMENT_OUTPUT.
    """
    if not isinstance(permissions, AgentEgressPermissions):
        return AgentEgressDecision(
            level=EgressDecisionLevel.NO_DOCUMENT_OUTPUT,
            allowed=False,
            reason="missing_or_invalid_permissions",
        )

    if (
        not _is_strict_true(permissions.consent_valid)
        or not _is_strict_false(permissions.expired)
        or not _is_strict_false(permissions.revoked)
    ):
        return AgentEgressDecision(
            level=EgressDecisionLevel.NO_DOCUMENT_OUTPUT,
            allowed=False,
            reason="consent_invalid_expired_or_revoked",
        )

    if not _is_strict_true(permissions.gemini_processing_consented):
        return AgentEgressDecision(
            level=EgressDecisionLevel.NO_DOCUMENT_OUTPUT,
            allowed=False,
            reason="missing_gemini_processing_consent",
        )

    if not _is_strict_true(permissions.share_generated_answer):
        return AgentEgressDecision(
            level=EgressDecisionLevel.NO_DOCUMENT_OUTPUT,
            allowed=False,
            reason="answer_sharing_not_consented",
        )

    if not (
        isinstance(permissions.share_source_metadata, bool)
        and isinstance(permissions.share_source_excerpts, bool)
    ):
        return AgentEgressDecision(
            level=EgressDecisionLevel.NO_DOCUMENT_OUTPUT,
            allowed=False,
            reason="invalid_granularity_flags",
        )

    if permissions.share_source_excerpts and not permissions.share_source_metadata:
        return AgentEgressDecision(
            level=EgressDecisionLevel.NO_DOCUMENT_OUTPUT,
            allowed=False,
            reason="excerpt_consent_requires_metadata_consent",
        )

    if permissions.share_source_metadata and permissions.share_source_excerpts:
        return AgentEgressDecision(
            level=EgressDecisionLevel.ANSWER_WITH_EXCERPTS,
            allowed=True,
            reason="approved_answer_metadata_and_excerpts",
        )

    if permissions.share_source_metadata:
        return AgentEgressDecision(
            level=EgressDecisionLevel.ANSWER_WITH_METADATA,
            allowed=True,
            reason="approved_answer_and_metadata",
        )

    return AgentEgressDecision(
        level=EgressDecisionLevel.ANSWER_ONLY,
        allowed=True,
        reason="approved_answer_only",
    )


def build_denied_egress_response() -> dict[str, Any]:
    """Return a generic allowlisted denial payload with zero document leakage."""
    decision = EgressDecisionLevel.NO_DOCUMENT_OUTPUT
    raw = {
        "allowed": False,
        "decision": decision.value,
        "status": "egress_denied",
        "message": DENIED_EGRESS_MESSAGE,
    }
    return _project_allowlist(raw, ALLOWED_TOP_LEVEL_FIELDS[decision])


def _project_allowlist(
    data: Mapping[str, Any],
    allowed_fields: frozenset[str],
) -> dict[str, Any]:
    return {key: data[key] for key in allowed_fields if key in data}


def _validate_authoritative_chat_response(
    response: ChatAskResponse | Mapping[str, Any],
) -> ChatAskResponse | None:
    """Validate response integrity so egress filtering never bypasses citations."""
    try:
        validated = (
            response
            if isinstance(response, ChatAskResponse)
            else ChatAskResponse.model_validate(response)
        )
    except (ValidationError, TypeError, ValueError):
        return None

    if validated.status == "insufficient_evidence":
        if validated.citations or validated.answer != INSUFFICIENT_EVIDENCE_ANSWER:
            return None
        return validated

    if not validated.answer.strip() or not validated.citations:
        return None

    citation_ids: set[str] = set()
    for citation in validated.citations:
        if not _SOURCE_ID_PATTERN.fullmatch(citation.source_id):
            return None
        if citation.source_id in citation_ids:
            return None
        if (
            not citation.document_id.strip()
            or not citation.chunk_id.strip()
            or not citation.original_filename.strip()
            or not citation.excerpt.strip()
        ):
            return None
        citation_ids.add(citation.source_id)

    inline_tags = set(_INLINE_TAG_PATTERN.findall(validated.answer))
    if not inline_tags or not inline_tags.issubset(citation_ids):
        return None

    return validated


def _serialize_citation_for_level(
    citation: Citation,
    level: EgressDecisionLevel,
) -> dict[str, Any]:
    allowed_fields = ALLOWED_CITATION_FIELDS[level]
    if not allowed_fields:
        return {}

    candidate: dict[str, Any] = {
        "source_id": citation.source_id,
        "document_id": citation.document_id,
        "chunk_id": citation.chunk_id,
        "chunk_index": citation.chunk_index,
        "original_filename": sanitize_document_title(citation.original_filename),
        "page_refs": [
            page for page in citation.page_refs if type(page) is int and page >= 1
        ],
        "excerpt": citation.excerpt,
    }
    return _project_allowlist(candidate, allowed_fields)


def apply_agent_egress_policy(
    response: ChatAskResponse | Mapping[str, Any] | None,
    *,
    permissions: AgentEgressPermissions | None = None,
) -> dict[str, Any]:
    """Filter a validated ChatAskResponse through the fail-closed agent egress policy.

    - Never exposes raw exceptions, file paths, credentials, or unknown fields.
    - Preserves authoritative citation validation and insufficient_evidence semantics.
    - Denies all document-derived output unless explicit consent checks pass.
    """
    decision = decide_agent_egress(permissions)
    if not decision.allowed or response is None:
        return build_denied_egress_response()

    validated = _validate_authoritative_chat_response(response)
    if validated is None:
        return build_denied_egress_response()

    level = decision.level
    raw_output: dict[str, Any] = {
        "allowed": True,
        "decision": level.value,
        "status": validated.status,
        "answer": validated.answer,
    }

    if level in {
        EgressDecisionLevel.ANSWER_WITH_METADATA,
        EgressDecisionLevel.ANSWER_WITH_EXCERPTS,
    }:
        raw_output["citations"] = [
            _serialize_citation_for_level(citation, level)
            for citation in validated.citations
        ]

    return _project_allowlist(raw_output, ALLOWED_TOP_LEVEL_FIELDS[level])
