# Aristos RAG Evaluation

This directory contains the synthetic engineering corpus, 12-question evaluation dataset, and preserved live Gemini benchmark artifacts for Aristos.

## 1. Dataset Structure

- **Documents** (`evaluation/documents/`, 3 files, 3 chunks total under `chunk_size_tokens=700`):
  - `architecture_gateway.md` — Aether Edge Gateway architecture (TCP port `8443`, `gRPC` + `TLS 1.3`, token-bucket rate limit `1200` req/min, `/internal/healthz`, circuit breaker `5` consecutive `502`s).
  - `deployment_runbook.md` — Aether Kubernetes deployment runbook (`ap-south-1`, `eu-central-1`, `distroless/python3`, `maxSurge=2`, `maxUnavailable=0`, `initialDelaySeconds=15`, `helm rollback aether-gateway`).
  - `database_ledger.txt` — Aether Ledger database spec (`PostgreSQL 16`, `SERIALIZABLE`, `UUIDv7`, `72`h WAL retention, `250` ms replica lag alert, `PgBouncer` `transaction` pooling on port `6432`).
- **Questions** (`evaluation/questions.json`, 12 questions total):
  - `direct_factual` (5): `q01`–`q05`
  - `multi_fact` (3): `q06`–`q08` (cross-document synthesis)
  - `paraphrased` (1): `q09`
  - `unanswerable` (3): `q10`–`q12` (`expected_status: "insufficient_evidence"`)

## 2. Execution Commands

Run from `backend/`:

- **Offline mock verification (default, zero Gemini API calls):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\evaluate_rag.py
  ```
- **Live Gemini evaluation (manual, requires `GEMINI_API_KEY` and Docker Qdrant at `http://localhost:6333`):**
  ```powershell
  .\.venv\Scripts\python.exe scripts\evaluate_rag.py --mode live --output ..\evaluation\live_report.json
  ```

## 3. Preserved Live Gemini Benchmark Results

Recorded from a single live run using `gemini-embedding-2` (1536d) and `gemini-3.5-flash-lite` (`top_k=5`, 27 estimated provider requests, `gemini_max_retries=0`, `generation_max_retries=0`):

| Metric | Measured Value | Denominator / Scope |
| --- | --- | --- |
| Attempted / Succeeded / Failed / Skipped | `12 / 11 / 1 / 0` | All dataset questions (`12`) |
| Hit Rate@5 | `1.0` (`9/9`) | Evaluated answerable questions (`9`) |
| MRR@5 | `1.0` | Evaluated answerable questions (`9`) |
| Expected-Fact Correctness | `0.7778` (`7/9`) | Evaluated answerable questions (`9`) |
| Expected-Fact Recall | `0.8571` (`18/21`) | Total expected facts in evaluated answerable questions (`21`) |
| Structural Citation Validity | `1.0` (`8/8`) | Evaluated responses with `status="answered"` (`8`) |
| Relevant-Source Citation Coverage | `0.8333` (`10/12`) | Total `relevant_document_ids` across answerable questions (`12`) |
| All-Relevant-Sources Cited Rate | `0.8889` (`8/9`) | Evaluated answerable questions (`9`) |
| Abstention Accuracy | `1.0` (`3/3`) | Evaluated unanswerable questions (`3`) |
| Request Error Rate | `0.0833` (`1/12`) | Attempted (non-skipped) questions (`12`) |
| Latency P50 / P95 | `10341.389 ms` / `17319.557 ms` | Attempted (non-skipped) questions (`12`), `time.monotonic()` |

### Metric Denominator Notes

- **Independent retrieval-stage scoring:** Retrieval metrics (`hit_rate_at_5`, `mrr_at_5`) are scored from the `retrieve_relevant_chunks` output captured during `/chat/ask`. Retrieval failures count as misses, whereas downstream generation failures do **not** invalidate successfully observed retrieval results. In the live run, `q08` retrieved both relevant documents (`hit_at_5=true`, `reciprocal_rank_at_5=1.0`) before generation returned `HTTP 502`.
- **Downstream & error accounting:** `q08` counts as a failure in `expected_fact_correctness`, `relevant_source_citation_coverage`, `all_relevant_sources_cited_rate`, and `request_error_rate` (`1/12 = 0.0833`).

## 4. Evaluation Limitations

1. The corpus contains only 3 documents (3 chunks total) evaluated at `top_k=5`.
2. `Hit Rate@5` is weakly discriminative on a 3-chunk corpus because all chunks fit within top-5.
3. Single-digit substring matches (e.g., `"5"`, `"15"`) may produce false positives.
4. Deterministic substring expected-fact matching is not a comprehensive semantic evaluation.
5. Citation validation checks structural resolution and corpus identity, not semantic entailment.
6. Twelve questions from a single run represent a preliminary benchmark, not a production-scale evaluation.
7. `q01` failed to match expected port `8443` despite citing `architecture_gateway.md`.
8. `q08` retrieval succeeded (`hit_at_5=true`, `reciprocal_rank_at_5=1.0`), but downstream generation returned `HTTP 502`.
9. The original generated answer text was not retained in the report, limiting post-hoc diagnosis of `q01`.
10. Live evaluation used zero provider retries (`gemini_max_retries=0`, `generation_max_retries=0`).

## 5. Benchmark Artifacts

- `evaluation/live_report.json` — Original local measured run (preserved unchanged).
- `evaluation/live_report_sanitized.json` — Shareable sanitized copy of `live_report.json` with machine-specific absolute paths replaced by repository-relative paths and all measured results preserved unchanged.
