"""Offline unit tests for the Phase 3A fail-closed agent egress policy."""

from __future__ import annotations

import pytest

from app.generation.schemas import (
    INSUFFICIENT_EVIDENCE_ANSWER,
    ChatAskResponse,
    Citation,
)
from app.policy.egress import (
    ALLOWED_CITATION_FIELDS,
    ALLOWED_TOP_LEVEL_FIELDS,
    DENIED_EGRESS_MESSAGE,
    AgentEgressPermissions,
    EgressDecisionLevel,
    apply_agent_egress_policy,
    build_denied_egress_response,
    decide_agent_egress,
)


def _sample_answered_response() -> ChatAskResponse:
    return ChatAskResponse(
        question="What port does the synthetic gateway listen on?",
        status="answered",
        answer="The synthetic gateway listens on TCP port 8443 [S1].",
        citations=[
            Citation(
                source_id="S1",
                document_id="doc-synthetic-1",
                chunk_id="doc-synthetic-1_c0",
                chunk_index=0,
                original_filename="C:\\Users\\alice\\private\\gateway_spec.md",
                page_refs=[2],
                excerpt="Synthetic Edge Gateway listens on TCP port 8443.",
            )
        ],
    )


def _sample_insufficient_response() -> ChatAskResponse:
    return ChatAskResponse(
        question="What is the Redis Sentinel quorum?",
        status="insufficient_evidence",
        answer=INSUFFICIENT_EVIDENCE_ANSWER,
        citations=[],
    )


def _assert_no_private_leak(payload: dict) -> None:
    serialized = str(payload)
    for forbidden in (
        "8443",
        "gateway_spec.md",
        "doc-synthetic-1",
        "doc-synthetic-1_c0",
        "Synthetic Edge Gateway",
        "Users\\alice",
        "What port does",
        "GEMINI_API_KEY",
    ):
        assert forbidden not in serialized
    assert set(payload.keys()) == ALLOWED_TOP_LEVEL_FIELDS[EgressDecisionLevel.NO_DOCUMENT_OUTPUT]
    assert payload["allowed"] is False
    assert payload["decision"] == "no_document_output"
    assert payload["status"] == "egress_denied"
    assert payload["message"] == DENIED_EGRESS_MESSAGE


def test_default_denial_of_private_output() -> None:
    decision = decide_agent_egress(AgentEgressPermissions())
    assert decision.level == EgressDecisionLevel.NO_DOCUMENT_OUTPUT
    assert decision.allowed is False

    out_default = apply_agent_egress_policy(_sample_answered_response())
    _assert_no_private_leak(out_default)

    out_perms = apply_agent_egress_policy(
        _sample_answered_response(),
        permissions=AgentEgressPermissions(),
    )
    _assert_no_private_leak(out_perms)


@pytest.mark.parametrize(
    "bad_permissions",
    [
        None,
        {"share_generated_answer": True},
        AgentEgressPermissions(
            gemini_processing_consented=True,
            share_generated_answer=True,
            consent_valid=False,
        ),
        AgentEgressPermissions(
            gemini_processing_consented=True,
            share_generated_answer=True,
            expired=True,
        ),
        AgentEgressPermissions(
            gemini_processing_consented=True,
            share_generated_answer=True,
            revoked=True,
        ),
        AgentEgressPermissions(
            gemini_processing_consented=False,
            share_generated_answer=True,
            share_source_metadata=True,
            share_source_excerpts=True,
        ),
        AgentEgressPermissions(
            gemini_processing_consented=1,  # type: ignore[arg-type]
            share_generated_answer=True,
        ),
        AgentEgressPermissions(
            gemini_processing_consented=True,
            share_generated_answer="yes",  # type: ignore[arg-type]
        ),
        AgentEgressPermissions(
            gemini_processing_consented=True,
            share_generated_answer=True,
            share_source_metadata=False,
            share_source_excerpts=True,
        ),
    ],
)
def test_missing_or_invalid_permissions_deny_output(bad_permissions) -> None:
    decision = decide_agent_egress(bad_permissions)
    assert decision.level == EgressDecisionLevel.NO_DOCUMENT_OUTPUT
    assert decision.allowed is False

    result = apply_agent_egress_policy(
        _sample_answered_response(),
        permissions=bad_permissions,
    )
    _assert_no_private_leak(result)


def test_gemini_consent_alone_does_not_allow_agent_output() -> None:
    perms = AgentEgressPermissions(gemini_processing_consented=True)
    decision = decide_agent_egress(perms)
    assert decision.level == EgressDecisionLevel.NO_DOCUMENT_OUTPUT
    assert decision.allowed is False

    result = apply_agent_egress_policy(_sample_answered_response(), permissions=perms)
    _assert_no_private_leak(result)


def test_answer_permission_does_not_imply_metadata_permission() -> None:
    perms = AgentEgressPermissions(
        gemini_processing_consented=True,
        share_generated_answer=True,
    )
    decision = decide_agent_egress(perms)
    assert decision.level == EgressDecisionLevel.ANSWER_ONLY
    assert decision.allowed is True

    result = apply_agent_egress_policy(_sample_answered_response(), permissions=perms)
    assert set(result.keys()) == ALLOWED_TOP_LEVEL_FIELDS[EgressDecisionLevel.ANSWER_ONLY]
    assert result["allowed"] is True
    assert result["decision"] == "answer_only"
    assert result["status"] == "answered"
    assert result["answer"] == "The synthetic gateway listens on TCP port 8443 [S1]."
    assert "citations" not in result
    assert "gateway_spec.md" not in str(result)
    assert "doc-synthetic-1" not in str(result)


def test_metadata_permission_does_not_imply_excerpt_permission() -> None:
    perms = AgentEgressPermissions(
        gemini_processing_consented=True,
        share_generated_answer=True,
        share_source_metadata=True,
    )
    decision = decide_agent_egress(perms)
    assert decision.level == EgressDecisionLevel.ANSWER_WITH_METADATA
    assert decision.allowed is True

    result = apply_agent_egress_policy(_sample_answered_response(), permissions=perms)
    assert (
        set(result.keys())
        == ALLOWED_TOP_LEVEL_FIELDS[EgressDecisionLevel.ANSWER_WITH_METADATA]
    )
    assert len(result["citations"]) == 1
    cit = result["citations"][0]
    assert (
        set(cit.keys())
        == ALLOWED_CITATION_FIELDS[EgressDecisionLevel.ANSWER_WITH_METADATA]
    )
    assert cit["original_filename"] == "gateway_spec.md"
    assert "alice" not in cit["original_filename"]
    assert "excerpt" not in cit
    assert "Synthetic Edge Gateway" not in str(result)


def test_separate_excerpt_permission_includes_allowlisted_excerpt() -> None:
    perms = AgentEgressPermissions(
        gemini_processing_consented=True,
        share_generated_answer=True,
        share_source_metadata=True,
        share_source_excerpts=True,
    )
    decision = decide_agent_egress(perms)
    assert decision.level == EgressDecisionLevel.ANSWER_WITH_EXCERPTS
    assert decision.allowed is True

    result = apply_agent_egress_policy(_sample_answered_response(), permissions=perms)
    assert (
        set(result.keys())
        == ALLOWED_TOP_LEVEL_FIELDS[EgressDecisionLevel.ANSWER_WITH_EXCERPTS]
    )
    cit = result["citations"][0]
    assert (
        set(cit.keys())
        == ALLOWED_CITATION_FIELDS[EgressDecisionLevel.ANSWER_WITH_EXCERPTS]
    )
    assert cit["excerpt"] == "Synthetic Edge Gateway listens on TCP port 8443."


def test_unknown_fields_never_exposed_automatically() -> None:
    raw_dict = {
        "question": "What port?",
        "status": "answered",
        "answer": "Port 8443 [S1].",
        "storage_key": "secret/uploads/private.pdf",
        "api_key": "AIzaSyFAKE_SECRET",
        "raw_exception": "Traceback: sensitive path",
        "citations": [
            {
                "source_id": "S1",
                "document_id": "doc-1",
                "chunk_id": "doc-1_c0",
                "chunk_index": 0,
                "original_filename": "spec.md",
                "page_refs": [1],
                "excerpt": "Port 8443.",
                "internal_vector": [0.1, 0.2],
                "storage_path": "/var/aristos/uploads/doc-1.md",
            }
        ],
    }
    perms = AgentEgressPermissions(
        gemini_processing_consented=True,
        share_generated_answer=True,
        share_source_metadata=True,
        share_source_excerpts=True,
    )
    result = apply_agent_egress_policy(raw_dict, permissions=perms)
    serialized = str(result)
    for forbidden in (
        "storage_key",
        "AIzaSyFAKE_SECRET",
        "raw_exception",
        "internal_vector",
        "storage_path",
        "/var/aristos",
        "question",
    ):
        assert forbidden not in serialized


def test_denied_response_never_leaks_private_exception_messages() -> None:
    denied = build_denied_egress_response()
    assert set(denied.keys()) == ALLOWED_TOP_LEVEL_FIELDS[EgressDecisionLevel.NO_DOCUMENT_OUTPUT]
    assert denied["allowed"] is False
    assert denied["decision"] == "no_document_output"
    assert denied["status"] == "egress_denied"
    assert denied["message"] == DENIED_EGRESS_MESSAGE

    # Missing response also fails closed cleanly without leaking details
    perms = AgentEgressPermissions(
        gemini_processing_consented=True,
        share_generated_answer=True,
    )
    assert apply_agent_egress_policy(None, permissions=perms) == denied


def test_insufficient_evidence_behavior_preserved() -> None:
    # Denied by default if agent sharing is not permitted
    denied = apply_agent_egress_policy(
        _sample_insufficient_response(),
        permissions=AgentEgressPermissions(gemini_processing_consented=True),
    )
    _assert_no_private_leak(denied)

    # Preserved when agent answer sharing is permitted
    allowed_answer_only = apply_agent_egress_policy(
        _sample_insufficient_response(),
        permissions=AgentEgressPermissions(
            gemini_processing_consented=True,
            share_generated_answer=True,
        ),
    )
    assert allowed_answer_only == {
        "allowed": True,
        "decision": "answer_only",
        "status": "insufficient_evidence",
        "answer": INSUFFICIENT_EVIDENCE_ANSWER,
    }

    allowed_with_meta = apply_agent_egress_policy(
        _sample_insufficient_response(),
        permissions=AgentEgressPermissions(
            gemini_processing_consented=True,
            share_generated_answer=True,
            share_source_metadata=True,
        ),
    )
    assert allowed_with_meta == {
        "allowed": True,
        "decision": "answer_with_metadata",
        "status": "insufficient_evidence",
        "answer": INSUFFICIENT_EVIDENCE_ANSWER,
        "citations": [],
    }


@pytest.mark.parametrize(
    "invalid_response",
    [
        ChatAskResponse(
            question="Q?",
            status="answered",
            answer="Uncited claim.",
            citations=[],
        ),
        ChatAskResponse(
            question="Q?",
            status="answered",
            answer="Claim without matching inline tag.",
            citations=[
                Citation(
                    source_id="S1",
                    document_id="doc-1",
                    chunk_id="doc-1_c0",
                    chunk_index=0,
                    original_filename="spec.md",
                    page_refs=[],
                    excerpt="Fact.",
                )
            ],
        ),
        ChatAskResponse(
            question="Q?",
            status="answered",
            answer="Dangling tag [S99].",
            citations=[
                Citation(
                    source_id="S1",
                    document_id="doc-1",
                    chunk_id="doc-1_c0",
                    chunk_index=0,
                    original_filename="spec.md",
                    page_refs=[],
                    excerpt="Fact.",
                )
            ],
        ),
        ChatAskResponse(
            question="Q?",
            status="answered",
            answer="Claim [S1].",
            citations=[
                Citation(
                    source_id="S1",
                    document_id="doc-1",
                    chunk_id="doc-1_c0",
                    chunk_index=0,
                    original_filename="spec.md",
                    page_refs=[],
                    excerpt="   ",
                )
            ],
        ),
    ],
)
def test_citation_validation_is_not_bypassed(invalid_response: ChatAskResponse) -> None:
    perms = AgentEgressPermissions(
        gemini_processing_consented=True,
        share_generated_answer=True,
        share_source_metadata=True,
        share_source_excerpts=True,
    )
    result = apply_agent_egress_policy(invalid_response, permissions=perms)
    assert result == build_denied_egress_response()
