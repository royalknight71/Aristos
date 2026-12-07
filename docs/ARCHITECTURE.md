# Aristos Architecture

## 1. Product scope and status

Aristos is a single-user Engineering Knowledge Copilot. The MVP accepts PDF, TXT, and Markdown documents; requires explicit user consent before external AI processing; lets the user ask questions; retrieves relevant passages; and generates grounded answers with backend-validated citations while abstaining when evidence is insufficient.

**Current status (Days 1–5 Backend Grounded Answer Generation complete; Day 6 frontend integration is the next milestone):**
- **Implemented:** FastAPI modular monolith, health endpoints (`GET /health`, `GET /health/qdrant`), document upload and validation (`POST /documents/`), local source-file persistence, SQLite metadata (`documents`, `consents`, `provider_consents` with `consent_scope`, `chunks`), explicit Gemini consent (`embedding_and_generation` scope) and synchronous ingestion (`POST /documents/{document_id}/consent`), `cl100k_base` tokenization and page-aware chunking, Google Gemini `gemini-embedding-2` (`1536` dims via `google-genai`), versioned Qdrant `aristos_chunks_gemini_v2` indexing (Cosine), crash/retry recovery, legacy OpenAI exclusion/re-consent migration, document-scoped Qdrant cleanup on retry, read-only semantic retrieval (`POST /retrieval/search`), and grounded answer generation (`POST /chat/ask` via `gemini-3.5-flash-lite` with bounded `6,000`-token context, structured JSON output, backend citation validation, full supplied-evidence pre/post SQLite revalidation, and fail-closed abstention).
- **Planned (Days 6–7):** Day 6 React frontend integration (disclosing Gemini embedding + generation consent before obtaining consent) and document-deletion API lifecycle, followed by Day 7 final end-to-end review.

## 2. Architecture at a glance

```mermaid
flowchart LR
  U[Single user] --> W[React / TypeScript / Vite / Tailwind]
  W -->|HTTP JSON| A[FastAPI modular monolith]
  A --> S[Local file storage]
  A --> D[(SQLite metadata and lifecycle state)]
  A --> Q[(Qdrant vectors and payloads)]
  A --> E[Google Gemini embeddings]
  A --> L[Google Gemini LLM - gemini-3.5-flash-lite]
  C[Docker Compose] -. runs locally .-> Q
```

The browser communicates only with FastAPI. The API owns validation, synchronous use-case orchestration, retrieval, provider calls, citation validation, and response shaping. The modular monolith is one Python application organized into focused modules; it is not split into independently deployed services. Document ingestion, retrieval, and answer generation run synchronously in the request/application process. The MVP does not include a worker, queue, Redis, or asynchronous job lifecycle.

### Selected technologies

| Concern | MVP choice |
|---|---|
| Frontend | React, TypeScript, Vite, Tailwind CSS |
| API and validation | Python 3.14, FastAPI, Pydantic |
| Structured application state | SQLite |
| Original document bytes | Local file storage |
| Tokenization & extraction | `tiktoken` (`cl100k_base`) & PyMuPDF |
| Derived semantic index | Qdrant (`v1.20.0`, `aristos_chunks_gemini_v2`) |
| Embedding and answer models | Google Gemini Developer API (`google-genai`, `gemini-embedding-2`, `gemini-3.5-flash-lite`) |
| Local service orchestration | Docker Compose |

### Why Google Gemini and `gemini-embedding-2`

Aristos originally prototyped Day 3 with OpenAI (`text-embedding-3-small`) and migrated in Day 4 Phase 2 to the **Google Gemini Developer API** (`google-genai` SDK, `gemini-embedding-2` at `1536` dimensions) to run on a zero-cost free tier suitable for local development, automated/manual verification, and software engineering portfolio demonstrations without paid API spend. Because OpenAI and Gemini embedding spaces are incompatible even at matching `1536` dimensions, Gemini vectors are isolated in `aristos_chunks_gemini_v2` with an explicit `embedding_identity` (`gemini:gemini-embedding-2:1536`) while preserving legacy `aristos_chunks` untouched.

### Why SQLite and local files

The first release serves one user in a local/small-scale environment. SQLite provides durable, transactional metadata and document lifecycle state without requiring a separately administered database server, account system, or multi-user coordination. Local files provide a direct, inspectable place for source documents without introducing GridFS or object-storage configuration. Together they reduce setup and operational work while meeting the MVP's persistence needs.

These choices assume one application instance with access to its local data directory. They do not provide shared storage across replicas, managed backups, or multi-user isolation. If the product later needs those properties, storage can be reconsidered with evidence from actual scale and deployment needs. Qdrant is a separate vector store because semantic retrieval needs a vector index; it remains derived data that can be rebuilt from retained originals and the ingestion settings.

## 3. Module boundaries

Backend domain logic resides in focused modules inside `backend/app/`:

```text
backend/app/
  api/
    routes/            # health.py, documents.py, retrieval.py, and chat.py HTTP contracts
  core/                # Pydantic Settings and path/limit configuration
  storage/             # file_store.py (local bytes) and database.py (SQLite)
  ingestion/           # extractor.py, tokenizer.py, service.py
  retrieval/           # schemas.py and service.py (read-only semantic search)
  generation/          # schemas.py, prompts.py, and service.py (grounded QA & citation validation)
  integrations/        # gemini.py, qdrant.py, qdrant_ops.py
  main.py              # FastAPI app factory and lifespan startup/shutdown
```

Planned features (full React frontend workflow and Day 6 document deletion endpoint) are not yet implemented.

Routes handle HTTP input/output. Pydantic validates request and response boundaries. Services and integration modules isolate SQLite, local files, Qdrant, and Google Gemini operations. External clients (`QdrantClient`, `SQLiteDatabase`) are initialized and closed through the FastAPI `lifespan`, while synchronous `genai.Client` instances are created per embedding or generation operation with `GEMINI_API_KEY` and closed in `finally`. Configuration and provider secrets remain strictly server-side.

The frontend remains a minimal scaffold until Day 6 frontend integration connects upload, consent, document listing/deletion, and question/answer views.

## 4. Document ingestion, provider consent, and Qdrant indexing

Approved lifecycle: `processing → awaiting_consent → embedding → ready` (or `failed`, with safe retry for eligible documents).

1. **Upload (`POST /documents/`):**
   - Validates extension (`.pdf`, `.txt`, `.md`) and filename before storage.
   - Streams bytes in 1 MiB chunks up to the 20 MiB upload limit into `upload_dir` under a UUID-derived `storage_key`.
   - Records initial `processing` metadata in SQLite (cleaning up the stored file if DB insert fails).
   - Extracts normalized text (`extractor.py`): validates `%PDF-` header, 300-page PDF limit, periodic 60-second elapsed-time check between pages, non-empty readable text, 1 MiB UTF-8 normalized byte limit, and 100,000 counted `cl100k_base` token limit (`tokenizer.py`). Structured `ExtractedPage` metadata preserves 1-based PDF page numbers and sets `page_number=None` for TXT/Markdown.
   - Transitions status to `awaiting_consent` and returns `{"id", "original_filename", "status": "awaiting_consent"}`. On extraction/limit failure, marks `failed` and deletes the unvalidated source file so failed uploads cannot be retried as embeddings.
   - **Privacy boundary:** Uploading a file never sends document bytes or text to Google Gemini.

2. **Explicit Gemini consent & synchronous indexing (`POST /documents/{document_id}/consent`):**
   - Checks document existence first (`404` without creating orphan consent rows).
   - Rejects `{"granted": false}` with `400` without triggering embeddings and without overwriting previously granted consent.
   - Returns idempotently for already indexed `ready` documents (`is_document_indexed()` requiring `status='ready'`, `provider_consents` granted for `'gemini'`, and `chunks` matching `gemini:gemini-embedding-2:1536`) or in-flight `embedding` requests.
   - Atomically claims eligible `awaiting_consent`, `failed` (only when `resolve_storage_path` confirms the source file exists), or unindexed/legacy-provider `ready` documents via `claim_for_embedding(..., provider="gemini")`, recording provider-scoped consent in `provider_consents` and setting `status='embedding'` in one short SQLite transaction while preserving historical `consents` rows.
   - Re-extracts structured pages, verifies the 100,000-token limit, and splits with `cl100k_base` (`700`-token chunks, `100`-token overlap, `disallowed_special=()`, UTF-8 multi-byte boundary alignment, and strict forward progress). PDF chunks retain sorted unique `page_refs`; TXT/Markdown chunks use `[]`.
   - Validates Qdrant availability and `aristos_chunks_gemini_v2` schema (`1536` dimensions, `Cosine` distance; race-safe creation; never deletes/recreates collections) **before** calling Gemini.
   - Formats each chunk as `title: {sanitized_title} | text: {chunk_text}` (path-stripped title or `none`), wraps each chunk in a separate `types.Content` object so Gemini does not aggregate multiple inputs into one vector, and calls `client.models.embed_content` synchronously on the Gemini Developer API (`vertexai=False`, `output_dimensionality=1536`, no `task_type` field, `GEMINI_API_KEY` read at call time, `30s` per-request timeout in milliseconds, SDK retries disabled via `HttpRetryOptions(attempts=1)`, deadline-aware retries within a `120s` best-effort budget, fail-fast on daily quota exhaustion / invalid credentials, and strict validation of response counts, truncation, dimensions, finite numbers, and non-zero norms).
   - After replacement embeddings succeed, runs document-scoped cleanup (`delete_document_points` on `aristos_chunks_gemini_v2`, `wait=True`, `UpdateStatus.COMPLETED`), upserts deterministic UUID5 points (`uuid5(NAMESPACE_DNS, f"{document_id}_{idx}")`) carrying original extracted `text` (no embedding prefix) and `embedding_identity`, atomically replaces SQLite `chunks` metadata (`replace_chunks`), and marks the document `ready`.
   - On failure during embedding, cleanup, upsert, or finalization, transitions status to `failed` while retaining the source file and granted consent for safe retry.
   - On startup, `lifespan` runs `recover_interrupted_embeddings()` (clearing any crashed `'embedding'` rows to `'failed'`) and `migrate_legacy_unindexed_documents()` (moving any `ready` document lacking Gemini consent or matching `embedding_identity` back to `awaiting_consent` without deleting files, history, or legacy collections).

## 5. Semantic retrieval (implemented Day 4) and planned answering

**Implemented semantic retrieval (`POST /retrieval/search`):**
1. Validate the request schema (`question` trimmed, non-empty, `<= 2,000` chars, Unicode preserved; `top_k` strict integer in `[1, 10]`, default `5`).
2. Check SQLite via `get_eligible_indexed_chunks()` for documents with `status = 'ready'`, granted Gemini consent in `provider_consents`, and valid persisted `chunks` rows matching `gemini:gemini-embedding-2:1536`. If none exist, return HTTP `200` with empty results without calling Gemini or requiring `aristos_chunks_gemini_v2` to exist.
3. Validate read-only Qdrant collection existence and schema (`aristos_chunks_gemini_v2`, `1536` dims, `Cosine`) before calling Gemini.
4. Format the user's question as `task: question answering | query: {question}` and embed it via `embed_query()` using the shared Gemini integration (invoking the external Gemini Developer API when configured) and validate a single finite non-zero `1536`-dim vector.
5. Refresh SQLite eligibility, then execute read-only `query_points(..., with_payload=True, with_vectors=False)` filtered by `document_id` (`MatchAny`), `embedding_identity` (`MatchValue`), and authoritative SQLite point IDs (`HasIdCondition`) so ineligible, legacy OpenAI, unknown-identity, or stale points cannot displace valid `top_k` results.
6. Re-verify final SQLite eligibility (`get_eligible_chunks_by_ids()`) and validate every returned payload (including `embedding_identity`) against SQLite metadata, returning raw Cosine scores in descending order without vectors or local file paths.

**Implemented grounded answer generation (`POST /chat/ask` — Day 5):**
1. Validate `ChatAskRequest` (`question` trimmed, `1–2,000` chars, Unicode preserved; `top_k` strict integer `1–10`, default `5`) and call `retrieve_relevant_chunks(..., required_consent_scope="embedding_and_generation")` directly without duplicating retrieval, embedding, or SQLite eligibility logic. Historical Day 4 records lacking generation-inclusive consent (`consent_scope='embedding_and_generation'`) are excluded unless explicitly re-consented.
2. If zero eligible chunks are returned, return HTTP `200` with `status="insufficient_evidence"`, the backend-owned abstention message, and `citations=[]` without calling the generation model.
3. Deduplicate retrieved chunks, assign request-local source IDs (`S1`, `S2`, ...), strip path prefixes from filenames, serialize evidence as JSON data (`ensure_ascii=False`) separately from `system_instruction`, and select complete chunks within `generation_max_context_tokens` (`6,000` local `cl100k_base` tokens including system instruction, question, and JSON overhead). Partial chunks are never truncated.
4. Revalidate selected chunks against SQLite immediately before calling Gemini (`_revalidate_chunks_against_sqlite`), keeping no SQLite transaction open during external provider calls.
5. Call Gemini Developer API synchronously (`gemini-3.5-flash-lite`, `vertexai=False`, `response_mime_type="application/json"`, `response_json_schema=GENERATED_ANSWER_JSON_SCHEMA`, `temperature=0.1`, `max_output_tokens=1600`, `thinking_level=low`, `30s` request timeout, `60s` best-effort budget, at most `1` transient retry, external tools/search disabled). Reject blocked, truncated, oversized, empty, or malformed responses with HTTP `502` (or `429`/`504` for quota/timeout).
6. Validate the structured JSON response with `GeneratedAnswerPayload`, reject uncited statements, empty answered responses, non-empty statements on `insufficient_evidence`, unknown source IDs, or invalid/malformed inline `[S...]` references, deduplicate citations, revalidate **all supplied chunks** (both cited and uncited) in SQLite post-generation (discarding the entire generated answer and failing closed to `insufficient_evidence` with `citations=[]` if any supplied source became ineligible during generation), and construct `Citation` entries exclusively from authoritative backend metadata and original chunk text for cited sources only.

## 6. Planned deletion and failure handling (Day 6 — not implemented as an HTTP endpoint)

The reusable Qdrant helper `delete_document_points()` (`integrations/qdrant_ops.py`) already implements exact `document_id` payload-filtered deletion with `wait=True`. Full user-triggered deletion (marking the document unavailable in SQLite, removing its Qdrant points, deleting the local file, and surfacing partial cleanup failures for retry) remains planned for Day 6.

API errors must remain consistent and must not expose stack traces, secrets, full provider responses, or document text.

## 7. Configuration and security

Use Pydantic Settings (`ARISTOS_*`) for validated environment-based configuration. Non-secret defaults live in `app/core/config.py` and `backend/.env.example`. Load `GEMINI_API_KEY` solely from the backend process environment at operation time, keep `.env` files out of version control, and fail safely when credentials are missing. Do not add managed authentication or workspace membership: this is a single-user MVP.

Under Google Gemini's free tier, submitted document chunks (for embeddings and answer generation) and query strings may be used by Google to improve products. Users must avoid uploading or submitting confidential, sensitive, personal, or proprietary content when running on the free tier. Treat filenames and document content as untrusted, restrict file paths to `upload_dir` via `resolve_storage_path()`, use safe error messages, bound upload/extraction/provider work, separate `system_instruction` from JSON-serialized evidence, disable external tools/search, and validate citation IDs against backend-owned metadata.

## 8. Testing, verification, and known limitations

**Verified (Day 5 Backend Complete — Post-Correction Regression Verification & Prior Live Smoke Verification):**
- **Ruff (`.\.venv\Scripts\python.exe -m ruff check app tests scripts`):** `All checks passed!` (verified post-correction).
- **pytest (`.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp=.\.pytest_tmp -v -rs`):** `193 passed, 1 skipped` (verified post-correction; zero warnings; automated tests mock Gemini to conserve free-tier quota, never in production code).
- **Dependency lock (`uv lock --check`):** Passed (`Resolved 57 packages`, verified post-correction).
- **Day 4 hybrid & live Gemini embedding smoke tests:** PASSED in Day 4 baseline (`smoke_test_retrieval_hybrid.py`, `smoke_test_gemini_live.py`).
- **Day 5 hybrid RAG smoke test (`backend/scripts/smoke_test_rag_hybrid.py`):** PASSED against Docker Qdrant (`v1.20.0`) with mocked Gemini embeddings and generation (passed both before and after final P1/P3 corrections).
- **Day 5 live Gemini RAG smoke test (`backend/scripts/smoke_test_rag_live.py`):** PASSED during the user's independent manual execution prior to these final P1/P3 corrections (real Gemini `gemini-embedding-2` embeddings, Docker Qdrant indexing/retrieval, and `gemini-3.5-flash-lite` grounded answer generation verified); not re-executed after final corrections to conserve free-tier quota.

**Known limitations:**
1. Gemini free-tier rate/daily limits vary by project, and free-tier inputs (chunks, queries, and generation context) may be used by Google to improve products.
2. Local `cl100k_base` token counting is an estimate rather than an exact Gemini token count.
3. Filtering Qdrant by authoritative SQLite point IDs (`HasIdCondition`) assumes a bounded single-user MVP corpus.
4. Mock Gemini calls are used strictly in automated tests to conserve free-tier quota, never in production code; live Day 5 RAG execution passed prior to the final P1/P3 corrections, and post-correction behavior is verified via mocked regression tests.
5. Startup recovery (`recover_interrupted_embeddings`) assumes a single backend process, and pre/post SQLite revalidation assumes single-user MVP concurrency.
6. Provider timeouts (`30s`) and budgets (`120s` embedding / `60s` generation) are best-effort, not hard OS/process cancellation.
7. Citation validation verifies structural reference existence against supplied evidence, not mathematical semantic entailment; prompt-injection isolation does not provide absolute immunity.
8. Existing development database `consents`-table foreign-key migration is blocked by a legacy orphan consent record, which is intentionally preserved without resetting the database.
9. `test_symlink_escape_detection` skips on Windows when symlink creation privilege (`WinError 1314`) is absent.
10. Day 6 React frontend integration remains pending; the UI is currently a minimal scaffold.

**Optional future improvements:**
- Align request-schema bounds with `Settings` dynamically if looser `top_k` or question-length overrides are ever required.

## 9. Seven-day implementation roadmap

1. **Day 1 — Foundation (Complete):** settings and secret handling, modular backend boundaries, SQLite schema/repositories, local storage root, and Docker Compose for Qdrant.
2. **Day 2 — Upload and validation (Complete):** document API/schema, supported format checks, safe filenames, 20 MiB / 300-page / 1 MiB limits, and local source plus SQLite metadata persistence.
3. **Day 3 — Synchronous ingestion (Complete):** extraction and 100k token limit, `cl100k_base` page-aware chunking (700/100), explicit consent, Qdrant indexing, retry/crash recovery, and hybrid integration verification.
4. **Day 4 — Semantic retrieval & Gemini migration (Complete):** question validation, Google Gemini Developer API (`google-genai`, `gemini-embedding-2`, 1536 dims), asymmetric formatting, versioned `aristos_chunks_gemini_v2` isolation (Cosine), provider-scoped consent/identity checks, read-only vector retrieval, and live Docker Qdrant + Gemini verification.
5. **Day 5 — Grounded answers (Backend Complete):** Gemini LLM answer generation (`POST /chat/ask`, `gemini-3.5-flash-lite`), `embedding_and_generation` consent scope, bounded context selection, structured JSON validation, backend-owned citations, full supplied-evidence post-generation revalidation, and fail-closed abstention (with prior hybrid and live RAG smoke passes plus post-correction mocked regression coverage).
6. **Day 6 — Frontend integration, deletion & tests (Next milestone):** React frontend workflow (disclosing Gemini embedding + generation consent, upload, document list/deletion, and grounded answer/citation views), recoverable vector/source cleanup endpoint, and full lifecycle tests.
7. **Day 7 — Integration and review (Planned):** exercise the full local workflow (including live Gemini), resolve MVP defects, check configuration and secret handling, document limitations, and review scope completion.

## 10. Explicit MVP exclusions

MongoDB, GridFS, Redis, ARQ, managed authentication, multi-workspace support, background workers, multi-provider routing/fallbacks, reranking, SSE streaming, separately deployed microservices, Kubernetes, and advanced observability are outside the MVP. OCR, hybrid retrieval, conversation history, and production hosting are also deferred unless separately approved.
