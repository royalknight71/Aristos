"""Reproducible RAG quality and latency evaluation harness for Aristos.

Supports two explicit modes:
- ``offline`` (default): Deterministic mock Gemini embeddings/generation with
  in-memory Qdrant (``:memory:``) to verify the evaluation harness without
  contacting Gemini or requiring Docker Qdrant.
- ``live``: Manual evaluation against the real Google Gemini Developer API and
  Docker Qdrant using an isolated temporary SQLite DB, temporary upload
  directory, and unique temporary Qdrant collection.

Never reads or modifies existing development documents, databases, or
production Qdrant collections.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
import uuid
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_ROOT.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import Settings
from app.generation.schemas import INSUFFICIENT_EVIDENCE_ANSWER
from app.ingestion.extractor import extract_document
from app.ingestion.tokenizer import (
    split_with_page_refs,
    validate_token_limit,
)
from app.main import create_app
from app.retrieval.service import retrieve_relevant_chunks

DEFAULT_DATASET_PATH = REPO_ROOT / "evaluation" / "questions.json"
_SOURCE_ID_RE = re.compile(r"^S[1-9]\d*$")
_INLINE_TAG_RE = re.compile(r"\[(S[1-9]\d*)\]")

METRIC_DEFINITIONS: dict[str, str] = {
    "hit_rate_at_5": (
        "Fraction of evaluated answerable questions where at least one relevant "
        "document appears in the top-5 retrieved chunks. "
        "Denominator: evaluated answerable questions (retrieval failures count as "
        "misses; downstream generation failures do not invalidate successfully "
        "observed retrieval results)."
    ),
    "mrr_at_5": (
        "Mean Reciprocal Rank@5 across evaluated answerable questions: mean of 1/rank "
        "for the first relevant chunk in top-5 (0.0 if absent or if retrieval failed; "
        "downstream generation failures do not invalidate successfully observed "
        "retrieval results). Denominator: evaluated answerable questions."
    ),
    "expected_fact_correctness": (
        "Fraction of evaluated answerable questions returning status='answered' whose "
        "answer contains all expected_facts via deterministic case-insensitive "
        "whitespace-normalized substring matching. "
        "Denominator: evaluated answerable questions."
    ),
    "expected_fact_recall": (
        "Micro-averaged fraction of expected_facts matched across evaluated answerable "
        "questions. Denominator: total expected_facts in evaluated answerable questions."
    ),
    "citation_reference_validity": (
        "STRUCTURAL validation rate (distinct from semantic support): fraction of "
        "evaluated 'answered' responses where citations are non-empty, every [S<n>] tag "
        "in the answer resolves to a citation, and every citation has valid source_id, "
        "non-empty excerpt, and matching corpus document_id/original_filename. "
        "Denominator: evaluated questions returning status='answered'."
    ),
    "relevant_source_citation_coverage": (
        "Micro-averaged fraction of relevant_document_ids cited across evaluated "
        "answerable questions. "
        "Denominator: total relevant_document_ids in evaluated answerable questions."
    ),
    "all_relevant_sources_cited_rate": (
        "Fraction of evaluated answerable questions where every document in "
        "relevant_document_ids appears in response citations. "
        "Denominator: evaluated answerable questions."
    ),
    "abstention_accuracy": (
        "Fraction of evaluated unanswerable questions returning "
        "status='insufficient_evidence', the canonical abstention message, and empty "
        "citations. Denominator: evaluated unanswerable questions."
    ),
    "p50_latency_ms": (
        "Median end-to-end /chat/ask request latency in milliseconds measured with a "
        "monotonic clock (time.monotonic()) across all attempted (non-skipped) questions."
    ),
    "p95_latency_ms": (
        "95th-percentile end-to-end /chat/ask request latency in milliseconds (linear "
        "interpolation) across all attempted (non-skipped) questions."
    ),
    "request_error_rate": (
        "Fraction of attempted (non-skipped) question requests that failed due to "
        "HTTP >= 400, exception, or malformed response. "
        "Denominator: total attempted (non-skipped) questions."
    ),
}


def _normalize_text(value: str) -> str:
    return " ".join(value.lower().split())


def load_dataset(dataset_path: Path) -> dict[str, Any]:
    """Load and validate the synthetic evaluation dataset JSON."""
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError("Dataset root must be a JSON object")
    documents = raw.get("documents")
    questions = raw.get("questions")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Dataset must contain a non-empty 'documents' list")
    if not isinstance(questions, list) or not questions:
        raise ValueError("Dataset must contain a non-empty 'questions' list")
    return raw


def estimate_provider_requests(
    dataset: dict[str, Any],
    dataset_dir: Path,
    settings: Settings,
) -> dict[str, int]:
    """Estimate Gemini API request counts before live execution."""
    doc_embed_requests = 0
    total_chunks = 0
    for doc_entry in dataset["documents"]:
        doc_path = (dataset_dir / doc_entry["path"]).resolve()
        extracted = extract_document(doc_path, settings=settings)
        validate_token_limit(
            extracted.pages,
            max_tokens=settings.max_normalized_text_tokens,
            encoding_name=settings.tokenizer_encoding,
        )
        chunks, _ = split_with_page_refs(
            extracted.pages,
            max_tokens=settings.chunk_size_tokens,
            overlap=settings.chunk_overlap_tokens,
            encoding_name=settings.tokenizer_encoding,
        )
        total_chunks += len(chunks)
        doc_embed_requests += math.ceil(
            len(chunks) / settings.gemini_embedding_batch_size
        )

    num_questions = len(dataset["questions"])
    return {
        "total_chunks": total_chunks,
        "document_embedding_requests": doc_embed_requests,
        "query_embedding_requests": num_questions,
        "generation_requests": num_questions,
        "total_estimated_requests": doc_embed_requests + (2 * num_questions),
    }


def check_expected_facts(
    answer: str | None,
    expected_facts: list[str],
) -> tuple[list[str], list[str]]:
    """Deterministically check which expected facts appear in an answer."""
    if not expected_facts:
        return ([], [])
    if not isinstance(answer, str) or not answer.strip():
        return ([], list(expected_facts))
    normalized_answer = _normalize_text(answer)
    matched: list[str] = []
    missing: list[str] = []
    for fact in expected_facts:
        if _normalize_text(fact) in normalized_answer:
            matched.append(fact)
        else:
            missing.append(fact)
    return (matched, missing)


def validate_citations_structurally(
    *,
    answer: str | None,
    response_status: str | None,
    citations: list[dict[str, Any]] | None,
    corpus_docs_by_id: dict[str, str],
) -> tuple[bool, list[str]]:
    """Perform structural citation validation (distinct from semantic support)."""
    if response_status != "answered":
        return (True, [])

    reasons: list[str] = []
    if not isinstance(answer, str) or not answer.strip():
        reasons.append("empty answer for status='answered'")
        return (False, reasons)

    if not isinstance(citations, list) or not citations:
        reasons.append("missing citations for status='answered'")
        return (False, reasons)

    seen_source_ids: set[str] = set()
    for idx, cit in enumerate(citations):
        if not isinstance(cit, dict):
            reasons.append(f"citation[{idx}] is not an object")
            continue
        source_id = cit.get("source_id")
        doc_id = cit.get("document_id")
        filename = cit.get("original_filename")
        chunk_id = cit.get("chunk_id")
        chunk_index = cit.get("chunk_index")
        excerpt = cit.get("excerpt")

        if not isinstance(source_id, str) or not _SOURCE_ID_RE.fullmatch(source_id):
            reasons.append(f"citation[{idx}] has invalid source_id")
        else:
            seen_source_ids.add(source_id)
            if f"[{source_id}]" not in answer:
                reasons.append(f"citation[{idx}] source_id [{source_id}] not referenced in answer")

        if not isinstance(doc_id, str) or doc_id not in corpus_docs_by_id:
            reasons.append(f"citation[{idx}] references unknown document_id")
        elif filename != corpus_docs_by_id[doc_id]:
            reasons.append(f"citation[{idx}] filename does not match corpus document_id")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            reasons.append(f"citation[{idx}] missing chunk_id")
        if isinstance(chunk_index, bool) or not isinstance(chunk_index, int) or chunk_index < 0:
            reasons.append(f"citation[{idx}] invalid chunk_index")
        if not isinstance(excerpt, str) or not excerpt.strip():
            reasons.append(f"citation[{idx}] empty excerpt")

    inline_tags = set(_INLINE_TAG_RE.findall(answer))
    dangling_tags = sorted(inline_tags - seen_source_ids)
    if dangling_tags:
        reasons.append(f"dangling inline citation tags: {', '.join(dangling_tags)}")

    return (len(reasons) == 0, reasons)


def evaluate_abstention(
    *,
    expected_status: str,
    actual_status: str | None,
    answer: str | None,
    citations: list[dict[str, Any]] | None,
) -> bool | None:
    """Evaluate abstention accuracy for unanswerable questions."""
    if expected_status != "insufficient_evidence":
        return None
    return (
        actual_status == "insufficient_evidence"
        and answer == INSUFFICIENT_EVIDENCE_ANSWER
        and citations == []
    )


def compute_percentile(values: list[float], percentile: float) -> float | None:
    """Compute linear-interpolated percentile (0..100) for a non-empty list."""
    if not values:
        return None
    if not (0.0 <= percentile <= 100.0):
        raise ValueError("percentile must be between 0 and 100")
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 3)
    pos = (percentile / 100.0) * (len(ordered) - 1)
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return round(ordered[lower], 3)
    weight = pos - lower
    interpolated = ordered[lower] + weight * (ordered[upper] - ordered[lower])
    return round(interpolated, 3)


def _safe_rate(numerator: float, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 4)


def compute_aggregate_metrics(
    results: list[dict[str, Any]],
    *,
    total_dataset_questions: int,
) -> dict[str, Any]:
    """Compute aggregate RAG quality, latency, and error metrics."""
    attempted = [r for r in results if not r.get("skipped", False)]
    skipped = [r for r in results if r.get("skipped", False)]
    succeeded = [r for r in attempted if not r.get("error")]
    failed = [r for r in attempted if r.get("error")]

    answerable = [r for r in attempted if r.get("expected_status") == "answered"]
    unanswerable = [
        r for r in attempted if r.get("expected_status") == "insufficient_evidence"
    ]
    answered_responses = [
        r for r in succeeded if r.get("actual_status") == "answered"
    ]

    hit_count = sum(1 for r in answerable if r.get("hit_at_5") is True)
    mrr_sum = sum(float(r.get("reciprocal_rank_at_5") or 0.0) for r in answerable)
    fact_correct_count = sum(
        1 for r in answerable if r.get("all_expected_facts_matched") is True
    )
    total_expected_facts = sum(len(r.get("expected_facts") or []) for r in answerable)
    matched_expected_facts = sum(
        len(r.get("matched_facts") or []) for r in answerable
    )

    valid_citation_count = sum(
        1 for r in answered_responses if r.get("citation_structurally_valid") is True
    )

    total_relevant_sources = sum(
        len(r.get("relevant_document_ids") or []) for r in answerable
    )
    covered_relevant_sources = sum(
        int(r.get("relevant_sources_cited_count") or 0) for r in answerable
    )
    all_relevant_cited_count = sum(
        1 for r in answerable if r.get("all_relevant_sources_cited") is True
    )

    abstention_correct_count = sum(
        1 for r in unanswerable if r.get("abstention_correct") is True
    )

    latencies = [
        float(r["latency_ms"])
        for r in attempted
        if isinstance(r.get("latency_ms"), (int, float))
    ]

    return {
        "counts": {
            "total_dataset_questions": total_dataset_questions,
            "attempted_questions": len(attempted),
            "succeeded_questions": len(succeeded),
            "failed_questions": len(failed),
            "skipped_questions": len(skipped),
            "evaluated_answerable_questions": len(answerable),
            "evaluated_unanswerable_questions": len(unanswerable),
            "answered_responses": len(answered_responses),
        },
        "hit_rate_at_5": _safe_rate(hit_count, len(answerable)),
        "mrr_at_5": _safe_rate(mrr_sum, len(answerable)),
        "expected_fact_correctness": _safe_rate(fact_correct_count, len(answerable)),
        "expected_fact_recall": _safe_rate(matched_expected_facts, total_expected_facts),
        "citation_reference_validity": _safe_rate(
            valid_citation_count, len(answered_responses)
        ),
        "relevant_source_citation_coverage": _safe_rate(
            covered_relevant_sources, total_relevant_sources
        ),
        "all_relevant_sources_cited_rate": _safe_rate(
            all_relevant_cited_count, len(answerable)
        ),
        "abstention_accuracy": _safe_rate(abstention_correct_count, len(unanswerable)),
        "request_error_rate": _safe_rate(len(failed), len(attempted)),
        "latency_ms": {
            "p50": compute_percentile(latencies, 50.0),
            "p95": compute_percentile(latencies, 95.0),
            "min": round(min(latencies), 3) if latencies else None,
            "max": round(max(latencies), 3) if latencies else None,
        },
    }


def _topic_vector(text: str, dim: int) -> list[float]:
    """Deterministic synthetic embedding vector for offline harness verification."""
    lower = text.lower()
    topics = (
        ("gateway", "8443", "grpc", "tls", "token-bucket", "1200", "502", "healthz", "circuit"),
        ("kubernetes", "ap-south-1", "eu-central-1", "distroless", "maxsurge", "maxunavailable", "readiness", "helm", "rollback", "pods"),
        ("postgresql", "ledger", "serializable", "uuidv7", "wal", "72", "250", "pgbouncer", "6432", "pooling", "replica"),
        ("stripe", "webhook", "redis", "sentinel", "soc 2", "audit"),
    )
    vec = [0.01] * dim
    for idx, keywords in enumerate(topics):
        hits = sum(1 for kw in keywords if kw in lower)
        slot = idx % dim
        vec[slot] += float(hits * 5)
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec]


def _mock_embed_texts(
    texts: list[str],
    *,
    settings: Settings | None = None,
    title: str | None = None,
) -> list[list[float]]:
    dim = (settings.embedding_dim if settings else 1536)
    return [_topic_vector(f"{title or ''} {text}", dim) for text in texts]


def _mock_embed_query(
    question: str,
    *,
    settings: Settings | None = None,
) -> list[float]:
    dim = (settings.embedding_dim if settings else 1536)
    return _topic_vector(question, dim)


def _mock_generate_grounded_answer(
    *,
    system_instruction: str,
    user_prompt: str,
    response_json_schema: dict[str, Any],
    settings: Settings | None = None,
) -> str:
    """Deterministic offline mock generation using the supplied JSON prompt payload."""
    del system_instruction, response_json_schema, settings
    payload = json.loads(user_prompt)
    question = str(payload.get("question", "")).strip().lower()
    evidence_items = payload.get("evidence") or []

    unanswerable_markers = ("stripe", "redis sentinel", "soc 2", "audit firm")
    if any(marker in question for marker in unanswerable_markers) or not evidence_items:
        return json.dumps({"status": "insufficient_evidence", "statements": []})

    q_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9_./=-]{3,}", question)
        if tok
        not in {
            "what",
            "which",
            "does",
            "used",
            "with",
            "that",
            "from",
            "how",
            "many",
            "are",
            "the",
            "and",
            "for",
        }
    }
    statements: list[dict[str, Any]] = []
    for item in evidence_items:
        sid = item.get("source_id")
        body_clean = " ".join(str(item.get("text", "")).split()).strip()
        if not sid or not body_clean:
            continue
        body_lower = body_clean.lower()
        if any(tok in body_lower for tok in q_tokens):
            statements.append({"text": body_clean, "source_ids": [sid]})

    if not statements:
        first = evidence_items[0]
        statements.append(
            {
                "text": " ".join(str(first.get("text", "")).split()).strip(),
                "source_ids": [first["source_id"]],
            }
        )

    return json.dumps({"status": "answered", "statements": statements})


def _is_quota_error(status_code: int | None, detail: str) -> bool:
    if status_code == 429:
        return True
    lower = detail.lower()
    return "quota" in lower or "rate limit" in lower or "resource_exhausted" in lower


def _ingest_dataset_documents(
    *,
    client: TestClient,
    dataset: dict[str, Any],
    dataset_dir: Path,
) -> dict[str, str]:
    """Upload and consent-index all synthetic documents via existing API routes."""
    corpus_docs_by_id: dict[str, str] = {}
    for doc_entry in dataset["documents"]:
        doc_path = (dataset_dir / doc_entry["path"]).resolve()
        filename = doc_entry["id"]
        content_type = doc_entry.get("content_type", "text/plain")
        file_bytes = doc_path.read_bytes()

        upload_resp = client.post(
            "/documents/",
            files={"file": (filename, file_bytes, content_type)},
        )
        if upload_resp.status_code != 200:
            raise RuntimeError(
                f"Failed to upload synthetic document '{filename}': "
                f"HTTP {upload_resp.status_code} ({upload_resp.text})"
            )
        doc_id = upload_resp.json()["id"]

        consent_resp = client.post(
            f"/documents/{doc_id}/consent",
            json={"granted": True},
        )
        if consent_resp.status_code != 200:
            detail = consent_resp.text
            if _is_quota_error(consent_resp.status_code, detail):
                raise RuntimeError(f"QUOTA_EXHAUSTED: {detail}")
            raise RuntimeError(
                f"Failed to index synthetic document '{filename}': "
                f"HTTP {consent_resp.status_code} ({detail})"
            )
        if consent_resp.json().get("status") != "ready":
            raise RuntimeError(
                f"Document '{filename}' did not reach ready status: {consent_resp.json()}"
            )
        corpus_docs_by_id[doc_id] = filename
    return corpus_docs_by_id


def run_evaluation(
    *,
    mode: str = "offline",
    dataset_path: Path = DEFAULT_DATASET_PATH,
    top_k: int = 5,
) -> dict[str, Any]:
    """Execute the RAG evaluation in ``offline`` or ``live`` mode."""
    if mode not in {"offline", "live"}:
        raise ValueError("mode must be 'offline' or 'live'")

    resolved_dataset_path = dataset_path.resolve()
    dataset_dir = resolved_dataset_path.parent
    dataset = load_dataset(resolved_dataset_path)
    questions: list[dict[str, Any]] = dataset["questions"]

    collection_name = f"aristos_eval_{mode}_{uuid.uuid4().hex[:12]}"
    qdrant_url = os.getenv("ARISTOS_QDRANT_URL", "http://localhost:6333")

    if mode == "live":
        if not os.getenv("GEMINI_API_KEY", "").strip():
            raise SystemExit(
                "GEMINI_API_KEY must be set in the environment for --mode live."
            )
        probe_client = QdrantClient(url=qdrant_url)
        try:
            probe_client.get_collections()
        except Exception as exc:
            raise SystemExit(
                f"Docker Qdrant is not reachable at {qdrant_url}. "
                "Start it first with: docker compose up -d qdrant"
            ) from exc
        finally:
            probe_client.close()

    with tempfile.TemporaryDirectory(prefix=f"aristos_eval_{mode}_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        settings = Settings(
            _env_file=None,
            qdrant_url=qdrant_url,
            qdrant_collection=collection_name,
            database_path=tmp_path / "eval.db",
            upload_dir=tmp_path / "uploads",
            gemini_max_retries=0,
            generation_max_retries=0,
        )
        estimated_requests = estimate_provider_requests(dataset, dataset_dir, settings)

        cleanup_client: QdrantClient | None = None
        memory_qdrant: QdrantClient | None = None
        captured_retrieval: dict[str, Any] = {"results": []}
        results: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        skipped_cases: list[dict[str, Any]] = []
        completed = True
        stop_reason: str | None = None

        def _spy_retrieve(*args, **kwargs):
            response = retrieve_relevant_chunks(*args, **kwargs)
            captured_retrieval["results"] = [
                {
                    "document_id": chunk.document_id,
                    "chunk_id": chunk.chunk_id,
                    "original_filename": chunk.original_filename,
                    "score": chunk.score,
                }
                for chunk in response.results
            ]
            return response

        try:
            with ExitStack() as stack:
                stack.enter_context(
                    patch(
                        "app.generation.service.retrieve_relevant_chunks",
                        side_effect=_spy_retrieve,
                    )
                )
                if mode == "offline":
                    memory_qdrant = QdrantClient(":memory:")
                    stack.enter_context(
                        patch(
                            "app.main.create_qdrant_client",
                            return_value=memory_qdrant,
                        )
                    )
                    stack.enter_context(
                        patch(
                            "app.api.routes.documents.embed_texts",
                            side_effect=_mock_embed_texts,
                        )
                    )
                    stack.enter_context(
                        patch(
                            "app.retrieval.service.embed_query",
                            side_effect=_mock_embed_query,
                        )
                    )
                    stack.enter_context(
                        patch(
                            "app.generation.service.generate_grounded_answer",
                            side_effect=_mock_generate_grounded_answer,
                        )
                    )
                else:
                    cleanup_client = QdrantClient(url=qdrant_url)

                app = create_app(settings)
                with TestClient(app) as client:
                    corpus_docs_by_id = _ingest_dataset_documents(
                        client=client,
                        dataset=dataset,
                        dataset_dir=dataset_dir,
                    )

                    for idx, q in enumerate(questions):
                        captured_retrieval["results"] = []
                        q_id = q["id"]
                        category = q["category"]
                        question_text = q["question"]
                        expected_status = q["expected_status"]
                        relevant_docs = list(q.get("relevant_document_ids") or [])
                        expected_facts = list(q.get("expected_facts") or [])

                        start_t = time.monotonic()
                        error_msg: str | None = None
                        status_code: int | None = None
                        body: dict[str, Any] | None = None
                        try:
                            resp = client.post(
                                "/chat/ask",
                                json={"question": question_text, "top_k": top_k},
                            )
                            status_code = resp.status_code
                            if resp.status_code == 200:
                                body = resp.json()
                            else:
                                error_msg = f"HTTP {resp.status_code}: {resp.text}"
                        except Exception as exc:  # noqa: BLE001
                            error_msg = f"{type(exc).__name__}: {exc}"
                        latency_ms = round((time.monotonic() - start_t) * 1000.0, 3)

                        retrieved_chunks = list(captured_retrieval["results"])
                        retrieved_filenames = [
                            item["original_filename"] for item in retrieved_chunks
                        ]

                        first_rank: int | None = None
                        for rank_idx, fname in enumerate(retrieved_filenames, start=1):
                            if fname in relevant_docs:
                                first_rank = rank_idx
                                break
                        hit_at_5 = (
                            first_rank is not None
                            if expected_status == "answered"
                            else None
                        )
                        rr_at_5 = (
                            (1.0 / first_rank if first_rank is not None else 0.0)
                            if expected_status == "answered"
                            else None
                        )

                        actual_status = body.get("status") if body else None
                        answer_text = body.get("answer") if body else None
                        citations = body.get("citations") if body else None

                        matched_facts, missing_facts = check_expected_facts(
                            answer_text if actual_status == "answered" else None,
                            expected_facts,
                        )
                        all_facts_matched = (
                            actual_status == "answered" and len(missing_facts) == 0
                            if expected_status == "answered"
                            else None
                        )

                        struct_valid, struct_reasons = validate_citations_structurally(
                            answer=answer_text,
                            response_status=actual_status,
                            citations=citations,
                            corpus_docs_by_id=corpus_docs_by_id,
                        )

                        cited_filenames = sorted(
                            {
                                cit["original_filename"]
                                for cit in (citations or [])
                                if isinstance(cit, dict)
                                and isinstance(cit.get("original_filename"), str)
                            }
                        )
                        relevant_cited_count = (
                            len(set(relevant_docs) & set(cited_filenames))
                            if expected_status == "answered"
                            else 0
                        )
                        all_relevant_cited = (
                            set(relevant_docs).issubset(set(cited_filenames))
                            if expected_status == "answered"
                            else None
                        )

                        abstention_ok = evaluate_abstention(
                            expected_status=expected_status,
                            actual_status=actual_status,
                            answer=answer_text,
                            citations=citations,
                        )

                        if error_msg:
                            errors.append(
                                {
                                    "question_id": q_id,
                                    "status_code": status_code,
                                    "error": error_msg,
                                }
                            )

                        results.append(
                            {
                                "id": q_id,
                                "category": category,
                                "question": question_text,
                                "expected_status": expected_status,
                                "actual_status": actual_status,
                                "relevant_document_ids": relevant_docs,
                                "retrieved_filenames_top_k": retrieved_filenames,
                                "hit_at_5": hit_at_5,
                                "reciprocal_rank_at_5": rr_at_5,
                                "expected_facts": expected_facts,
                                "matched_facts": matched_facts,
                                "missing_facts": missing_facts,
                                "all_expected_facts_matched": all_facts_matched,
                                "cited_filenames": cited_filenames,
                                "relevant_sources_cited_count": relevant_cited_count,
                                "all_relevant_sources_cited": all_relevant_cited,
                                "citation_structurally_valid": (
                                    struct_valid if actual_status == "answered" else None
                                ),
                                "citation_validation_errors": struct_reasons,
                                "abstention_correct": abstention_ok,
                                "latency_ms": latency_ms,
                                "error": error_msg,
                                "skipped": False,
                            }
                        )

                        if mode == "live" and error_msg and _is_quota_error(
                            status_code, error_msg
                        ):
                            completed = False
                            stop_reason = (
                                "Stopped live evaluation gracefully due to Gemini "
                                "free-tier quota/rate limit."
                            )
                            for remaining_q in questions[idx + 1 :]:
                                skip_entry = {
                                    "question_id": remaining_q["id"],
                                    "reason": stop_reason,
                                }
                                skipped_cases.append(skip_entry)
                                results.append(
                                    {
                                        "id": remaining_q["id"],
                                        "category": remaining_q["category"],
                                        "question": remaining_q["question"],
                                        "expected_status": remaining_q["expected_status"],
                                        "actual_status": None,
                                        "relevant_document_ids": list(
                                            remaining_q.get("relevant_document_ids") or []
                                        ),
                                        "expected_facts": list(
                                            remaining_q.get("expected_facts") or []
                                        ),
                                        "skipped": True,
                                        "skip_reason": stop_reason,
                                        "error": None,
                                    }
                                )
                            break
        finally:
            if memory_qdrant is not None:
                memory_qdrant.close()
            if cleanup_client is not None:
                try:
                    if cleanup_client.collection_exists(collection_name):
                        cleanup_client.delete_collection(collection_name)
                finally:
                    cleanup_client.close()

    metrics = compute_aggregate_metrics(
        results, total_dataset_questions=len(questions)
    )
    category_counts = dict(Counter(q["category"] for q in questions))

    return {
        "mode": "offline_mock" if mode == "offline" else "live_gemini",
        "is_offline_synthetic": mode == "offline",
        "disclaimer": (
            "OFFLINE SYNTHETIC MOCK RESULTS: Deterministic mock embeddings and "
            "generation were used. These numbers verify the evaluation harness "
            "only and must NOT be interpreted as real Gemini semantic accuracy "
            "or live performance."
            if mode == "offline"
            else "LIVE GEMINI EVALUATION: Executed against real Gemini Developer API."
        ),
        "models": {
            "embedding_provider": settings.embedding_provider,
            "embedding_model": settings.embedding_model,
            "embedding_dim": settings.embedding_dim,
            "generation_model": settings.generation_model,
        },
        "dataset": {
            "name": dataset.get("dataset_name"),
            "path": str(resolved_dataset_path),
            "total_documents": len(dataset["documents"]),
            "total_questions": len(questions),
            "categories": category_counts,
        },
        "estimated_provider_requests": estimated_requests,
        "completed": completed,
        "stop_reason": stop_reason,
        "metric_definitions": METRIC_DEFINITIONS,
        "metrics": metrics,
        "latency_ms": metrics["latency_ms"],
        "errors": errors,
        "skipped_cases": skipped_cases,
        "results": results,
        "limitations": [
            "Three-document, three-chunk synthetic corpus with top_k=5; Hit Rate@5 is weakly discriminative at this corpus size.",
            "Expected-fact correctness uses deterministic case-insensitive substring matching (single-digit matches may produce false positives) rather than comprehensive semantic evaluation.",
            "Citation-reference validity verifies structural resolution and corpus identity, not semantic entailment.",
            "Twelve questions and a single run are preliminary benchmarks, not production-scale evaluations; latency includes local TestClient and network variance.",
            "Original generated answer text is not retained in the JSON report, limiting post-hoc answer diagnosis.",
            "Evaluation settings disable provider retries (gemini_max_retries=0, generation_max_retries=0) to conserve free-tier quota.",
        ],
    }


def format_terminal_summary(report: dict[str, Any]) -> str:
    """Format a concise human-readable terminal summary of the evaluation report."""
    metrics = report["metrics"]
    counts = metrics["counts"]
    latency = report["latency_ms"]
    est = report["estimated_provider_requests"]
    lines = [
        f"=== Aristos RAG Evaluation ({report['mode']}) ===",
        report["disclaimer"],
        (
            f"Models: embed={report['models']['embedding_model']} "
            f"({report['models']['embedding_dim']}d), "
            f"gen={report['models']['generation_model']}"
        ),
        (
            f"Dataset: {report['dataset']['name']} | "
            f"docs={report['dataset']['total_documents']} | "
            f"questions={counts['attempted_questions']}/{counts['total_dataset_questions']} attempted "
            f"(succeeded={counts['succeeded_questions']}, failed={counts['failed_questions']}, "
            f"skipped={counts['skipped_questions']})"
        ),
        (
            f"Estimated Provider Requests: total={est['total_estimated_requests']} "
            f"(doc_embed={est['document_embedding_requests']}, "
            f"query_embed={est['query_embedding_requests']}, "
            f"gen={est['generation_requests']})"
        ),
        f"Completed: {report['completed']}"
        + (f" ({report['stop_reason']})" if report["stop_reason"] else ""),
        "--- Aggregate Metrics ---",
        f"  Hit Rate@5 (answerable):              {metrics['hit_rate_at_5']}",
        f"  MRR@5 (answerable):                   {metrics['mrr_at_5']}",
        f"  Expected-Fact Correctness:            {metrics['expected_fact_correctness']}",
        f"  Expected-Fact Recall:                 {metrics['expected_fact_recall']}",
        f"  Citation-Reference Validity (struct): {metrics['citation_reference_validity']}",
        f"  Relevant-Source Citation Coverage:    {metrics['relevant_source_citation_coverage']}",
        f"  All-Relevant-Sources Cited Rate:      {metrics['all_relevant_sources_cited_rate']}",
        f"  Abstention Accuracy (unanswerable):   {metrics['abstention_accuracy']}",
        f"  Request Error Rate:                   {metrics['request_error_rate']}",
        f"  Latency P50 / P95 (ms):               {latency['p50']} / {latency['p95']}",
    ]
    if report["errors"]:
        lines.append(f"Errors ({len(report['errors'])}):")
        for err in report["errors"]:
            lines.append(f"  - {err['question_id']}: {err['error']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Aristos RAG evaluation harness (offline mock by default)."
    )
    parser.add_argument(
        "--mode",
        choices=["offline", "live"],
        default="offline",
        help="Evaluation mode: 'offline' (mocked, default) or 'live' (real Gemini + Qdrant).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to evaluation questions.json dataset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON evaluation report.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="top_k parameter passed to /chat/ask (default: 5).",
    )
    args = parser.parse_args(argv)

    report = run_evaluation(
        mode=args.mode,
        dataset_path=args.dataset,
        top_k=args.top_k,
    )
    print(format_terminal_summary(report))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
