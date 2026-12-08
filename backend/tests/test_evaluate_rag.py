"""Automated tests for the Aristos Day 7A RAG evaluation harness."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from qdrant_client import QdrantClient

from app.generation.schemas import INSUFFICIENT_EVIDENCE_ANSWER
from scripts import evaluate_rag


def test_dataset_structure_and_question_categories() -> None:
    dataset = evaluate_rag.load_dataset(evaluate_rag.DEFAULT_DATASET_PATH)
    assert len(dataset["documents"]) == 3
    questions = dataset["questions"]
    assert len(questions) == 12
    counts = Counter(q["category"] for q in questions)
    assert counts == {
        "direct_factual": 5,
        "multi_fact": 3,
        "paraphrased": 1,
        "unanswerable": 3,
    }
    for q in questions:
        if q["category"] == "unanswerable":
            assert q["expected_status"] == "insufficient_evidence"
            assert q["expected_facts"] == []
            assert q["relevant_document_ids"] == []
        else:
            assert q["expected_status"] == "answered"
            assert len(q["expected_facts"]) >= 1
            assert len(q["relevant_document_ids"]) >= 1


def test_check_expected_facts_deterministic_matching() -> None:
    matched, missing = evaluate_rag.check_expected_facts(
        "The gateway listens on TCP port 8443   using gRPC and tls 1.3 [S1].",
        ["8443", "gRPC", "TLS 1.3"],
    )
    assert matched == ["8443", "gRPC", "TLS 1.3"]
    assert missing == []

    matched2, missing2 = evaluate_rag.check_expected_facts(
        "The gateway listens on TCP port 8443 [S1].",
        ["8443", "gRPC"],
    )
    assert matched2 == ["8443"]
    assert missing2 == ["gRPC"]

    matched3, missing3 = evaluate_rag.check_expected_facts(None, ["8443"])
    assert matched3 == []
    assert missing3 == ["8443"]


def test_evaluate_abstention() -> None:
    assert (
        evaluate_rag.evaluate_abstention(
            expected_status="insufficient_evidence",
            actual_status="insufficient_evidence",
            answer=INSUFFICIENT_EVIDENCE_ANSWER,
            citations=[],
        )
        is True
    )
    assert (
        evaluate_rag.evaluate_abstention(
            expected_status="insufficient_evidence",
            actual_status="insufficient_evidence",
            answer="Custom message",
            citations=[],
        )
        is False
    )
    assert (
        evaluate_rag.evaluate_abstention(
            expected_status="insufficient_evidence",
            actual_status="answered",
            answer="Hallucinated answer [S1]",
            citations=[{"source_id": "S1"}],
        )
        is False
    )
    assert (
        evaluate_rag.evaluate_abstention(
            expected_status="answered",
            actual_status="insufficient_evidence",
            answer=INSUFFICIENT_EVIDENCE_ANSWER,
            citations=[],
        )
        is None
    )


def test_validate_citations_structurally() -> None:
    corpus = {"doc-1": "architecture_gateway.md"}
    valid_citations = [
        {
            "source_id": "S1",
            "document_id": "doc-1",
            "chunk_id": "doc-1_c0",
            "chunk_index": 0,
            "original_filename": "architecture_gateway.md",
            "page_refs": [],
            "excerpt": "TCP port 8443",
        }
    ]
    ok, reasons = evaluate_rag.validate_citations_structurally(
        answer="Gateway uses port 8443 [S1].",
        response_status="answered",
        citations=valid_citations,
        corpus_docs_by_id=corpus,
    )
    assert ok is True
    assert reasons == []

    bad_dangling, reasons_dangling = evaluate_rag.validate_citations_structurally(
        answer="Gateway uses port 8443 [S1] [S2].",
        response_status="answered",
        citations=valid_citations,
        corpus_docs_by_id=corpus,
    )
    assert bad_dangling is False
    assert any("dangling" in r for r in reasons_dangling)

    bad_doc, reasons_doc = evaluate_rag.validate_citations_structurally(
        answer="Gateway uses port 8443 [S1].",
        response_status="answered",
        citations=[{**valid_citations[0], "document_id": "unknown-doc"}],
        corpus_docs_by_id=corpus,
    )
    assert bad_doc is False
    assert any("unknown document_id" in r for r in reasons_doc)


def test_compute_aggregate_metrics_and_percentiles() -> None:
    assert evaluate_rag.compute_percentile([10.0, 20.0, 30.0, 40.0], 50.0) == 25.0
    assert evaluate_rag.compute_percentile([], 95.0) is None

    sample_results = [
        {
            "id": "q1",
            "expected_status": "answered",
            "actual_status": "answered",
            "hit_at_5": True,
            "reciprocal_rank_at_5": 1.0,
            "expected_facts": ["8443", "gRPC"],
            "matched_facts": ["8443", "gRPC"],
            "all_expected_facts_matched": True,
            "citation_structurally_valid": True,
            "relevant_document_ids": ["doc1.md"],
            "relevant_sources_cited_count": 1,
            "all_relevant_sources_cited": True,
            "abstention_correct": None,
            "latency_ms": 10.0,
            "error": None,
            "skipped": False,
        },
        {
            "id": "q2",
            "expected_status": "answered",
            "actual_status": None,
            "hit_at_5": False,
            "reciprocal_rank_at_5": 0.0,
            "expected_facts": ["maxSurge=2"],
            "matched_facts": [],
            "all_expected_facts_matched": False,
            "citation_structurally_valid": None,
            "relevant_document_ids": ["doc2.md"],
            "relevant_sources_cited_count": 0,
            "all_relevant_sources_cited": False,
            "abstention_correct": None,
            "latency_ms": 30.0,
            "error": "HTTP 502: bad gateway",
            "skipped": False,
        },
        {
            "id": "q3",
            "expected_status": "insufficient_evidence",
            "actual_status": "insufficient_evidence",
            "hit_at_5": None,
            "reciprocal_rank_at_5": None,
            "expected_facts": [],
            "matched_facts": [],
            "all_expected_facts_matched": None,
            "citation_structurally_valid": None,
            "relevant_document_ids": [],
            "relevant_sources_cited_count": 0,
            "all_relevant_sources_cited": None,
            "abstention_correct": True,
            "latency_ms": 20.0,
            "error": None,
            "skipped": False,
        },
        {
            "id": "q4",
            "expected_status": "insufficient_evidence",
            "skipped": True,
            "error": None,
        },
    ]

    metrics = evaluate_rag.compute_aggregate_metrics(
        sample_results, total_dataset_questions=4
    )
    assert metrics["counts"]["attempted_questions"] == 3
    assert metrics["counts"]["failed_questions"] == 1
    assert metrics["counts"]["skipped_questions"] == 1
    assert metrics["hit_rate_at_5"] == 0.5
    assert metrics["mrr_at_5"] == 0.5
    assert metrics["expected_fact_correctness"] == 0.5
    assert metrics["expected_fact_recall"] == round(2 / 3, 4)
    assert metrics["citation_reference_validity"] == 1.0
    assert metrics["relevant_source_citation_coverage"] == 0.5
    assert metrics["abstention_accuracy"] == 1.0
    assert metrics["request_error_rate"] == round(1 / 3, 4)
    assert metrics["latency_ms"]["p50"] == 20.0


def test_offline_mode_never_contacts_gemini_and_generates_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    output_file = tmp_path / "offline_report.json"

    with patch("google.genai.Client") as mock_genai_client:
        exit_code = evaluate_rag.main(
            ["--mode", "offline", "--output", str(output_file)]
        )
        assert exit_code == 0
        mock_genai_client.assert_not_called()

    assert output_file.is_file()
    report = json.loads(output_file.read_text(encoding="utf-8"))
    assert report["mode"] == "offline_mock"
    assert report["is_offline_synthetic"] is True
    assert "OFFLINE SYNTHETIC MOCK RESULTS" in report["disclaimer"]
    assert report["completed"] is True
    assert report["dataset"]["total_questions"] == 12
    assert report["metrics"]["counts"]["attempted_questions"] == 12
    assert report["metrics"]["counts"]["failed_questions"] == 0
    assert report["metrics"]["request_error_rate"] == 0.0
    assert report["metrics"]["hit_rate_at_5"] == 1.0
    assert report["metrics"]["abstention_accuracy"] == 1.0
    assert report["metrics"]["citation_reference_validity"] == 1.0
    assert report["latency_ms"]["p50"] is not None
    assert report["latency_ms"]["p95"] is not None
    assert len(report["results"]) == 12
    assert len(report["limitations"]) >= 1

    summary = evaluate_rag.format_terminal_summary(report)
    assert "offline_mock" in summary
    assert "Hit Rate@5" in summary


def test_live_mode_handles_quota_exhaustion_gracefully_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-dummy-key")
    memory_qdrant = QdrantClient(":memory:")
    mock_probe = MagicMock()
    mock_cleanup = MagicMock()
    mock_cleanup.collection_exists.return_value = True

    call_count = 0

    def _fake_generate(**kwargs):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            from fastapi import HTTPException, status

            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Generation provider quota exhausted; please try again later",
            )
        return evaluate_rag._mock_generate_grounded_answer(**kwargs)

    with (
        patch("scripts.evaluate_rag.QdrantClient", side_effect=[mock_probe, mock_cleanup]),
        patch("app.main.create_qdrant_client", return_value=memory_qdrant),
        patch("app.api.routes.documents.embed_texts", side_effect=evaluate_rag._mock_embed_texts),
        patch("app.retrieval.service.embed_query", side_effect=evaluate_rag._mock_embed_query),
        patch("app.generation.service.generate_grounded_answer", side_effect=_fake_generate),
    ):
        report = evaluate_rag.run_evaluation(mode="live")

    assert report["mode"] == "live_gemini"
    assert report["completed"] is False
    assert "quota" in (report["stop_reason"] or "").lower()
    counts = report["metrics"]["counts"]
    assert counts["attempted_questions"] == 2
    assert counts["succeeded_questions"] == 1
    assert counts["failed_questions"] == 1
    assert counts["skipped_questions"] == 10
    assert report["metrics"]["request_error_rate"] == 0.5
    assert len(report["errors"]) == 1
    assert len(report["skipped_cases"]) == 10
    mock_cleanup.delete_collection.assert_called_once()
    mock_cleanup.close.assert_called_once()


def test_downstream_generation_failure_preserves_retrieval_metrics() -> None:
    """Retrieval metrics credit observed hits even if downstream generation returns HTTP 502."""
    assert "downstream generation failures do not invalidate" in (
        evaluate_rag.METRIC_DEFINITIONS["hit_rate_at_5"]
    )
    assert "downstream generation failures do not invalidate" in (
        evaluate_rag.METRIC_DEFINITIONS["mrr_at_5"]
    )

    orig_mock_gen = evaluate_rag._mock_generate_grounded_answer

    def _fail_on_q08(*, user_prompt: str, **kwargs) -> str:
        if "write-ahead logs retained" in user_prompt.lower():
            from fastapi import HTTPException, status

            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Generation provider request failed",
            )
        return orig_mock_gen(user_prompt=user_prompt, **kwargs)

    with patch(
        "scripts.evaluate_rag._mock_generate_grounded_answer",
        side_effect=_fail_on_q08,
    ):
        report = evaluate_rag.run_evaluation(mode="offline")

    assert report["completed"] is True
    q08 = next(item for item in report["results"] if item["id"] == "q08")
    assert q08["error"] is not None
    assert "502" in q08["error"]
    assert q08["hit_at_5"] is True
    assert q08["reciprocal_rank_at_5"] == 1.0
    assert q08["all_expected_facts_matched"] is False
    assert q08["citation_structurally_valid"] is None
    assert q08["relevant_sources_cited_count"] == 0

    metrics = report["metrics"]
    assert metrics["hit_rate_at_5"] == 1.0
    assert metrics["mrr_at_5"] == 1.0
    assert metrics["request_error_rate"] == round(1 / 12, 4)
    assert metrics["expected_fact_correctness"] == round(8 / 9, 4)
