# Aristos Architecture

## 1. Product scope and status

Aristos is a single-user Engineering Knowledge Copilot. The MVP accepts PDF, TXT, and Markdown documents; requires explicit user consent before external AI processing; lets the user ask questions; retrieves relevant passages; and generates grounded answers with backend-validated citations while abstaining when evidence is insufficient.

**Current status (Days 1–6 Full-Stack Integration & Automated Tests complete; Day 7 integration review is next):**
- **Implemented:** FastAPI modular monolith, health endpoints (`GET /health`, `GET /health/qdrant`), document listing (`GET /documents/`), document upload and validation (`POST /documents/`), local source-file persistence, SQLite metadata (`documents`, `document_lifecycle`, `consents`, `provider_consents` with `consent_scope`, `chunks`), explicit Gemini consent (`embedding_and_generation` scope) and synchronous ingestion (`POST /documents/{document_id}/consent`), safe document deletion (`DELETE /documents/{document_id}`), `cl100k_base` tokenization and page-aware chunking, Google Gemini `gemini-embedding-2` (`1536` dims via `google-genai`), versioned Qdrant `aristos_chunks_gemini_v2` indexing (Cosine), crash/retry recovery, legacy OpenAI exclusion/re-consent migration, document-scoped Qdrant cleanup on retry/deletion, read-only semantic retrieval (`POST /retrieval/search`), grounded answer generation (`POST /chat/ask` via `gemini-3.5-flash-lite` with bounded `6,000`-token context, structured JSON output, backend citation validation, full supplied-evidence pre/post SQLite revalidation, and fail-closed abstention), and the React 19 / TypeScript / Tailwind CSS v4 / Vite 8 frontend integrated via `/api` proxy (`27` Vitest + React Testing Library tests).
- **Planned (Day 7):** Final end-to-end review plus remaining manual browser verification of responsive layout and UI-driven deletion.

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
| Tokenization & extraction | `tiktoken` (`cl100k_base`) & `pypdf` (BSD-3-Clause; migrated from PyMuPDF in Phase 4) |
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

Day 6 full-stack endpoints (`GET /documents/` and `DELETE /documents/{document_id}`) and the React frontend workflow (connected via Vite `/api` proxy in `frontend/vite.config.ts` and `frontend/src/api/aristosApi.ts`) are implemented.

Routes handle HTTP input/output. Pydantic validates request and response boundaries. Services and integration modules isolate SQLite, local files, Qdrant, and Google Gemini operations. External clients (`QdrantClient`, `SQLiteDatabase`) are initialized and closed through the FastAPI `lifespan`, while synchronous `genai.Client` instances are created per embedding or generation operation with `GEMINI_API_KEY` and closed in `finally`. Configuration and provider secrets remain strictly server-side.

## 4. Document ingestion, provider consent, and Qdrant indexing

Approved lifecycle: `processing → awaiting_consent → embedding → ready` (or `failed`, with safe retry for eligible documents).

1. **Upload (`POST /documents/`):**
   - Validates extension (`.pdf`, `.txt`, `.md`) and filename before storage.
   - Streams bytes in 1 MiB chunks up to the 20 MiB upload limit into `upload_dir` under a UUID-derived `storage_key`.
   - Records initial `processing` metadata in SQLite (cleaning up the stored file if DB insert fails).
   - Extracts normalized text (`extractor.py`): validates `%PDF-` header, non-encrypted PDF status, 300-page PDF limit, periodic 60-second elapsed-time check between pages, non-empty readable text, 1 MiB UTF-8 normalized byte limit, and 100,000 counted `cl100k_base` token limit (`tokenizer.py`). Structured `ExtractedPage` metadata preserves 1-based PDF page numbers and sets `page_number=None` for TXT/Markdown.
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

## 6. Document listing and safe deletion (Day 6B)

`GET /documents/` returns deterministic, path-free SQLite document metadata (`id`, `original_filename`, `file_type`, `status`, `created_at`, `consent_granted_at`, `consent_scope`, `requires_generation_consent`, `chunk_count`, and `deletion_pending`) without calling Gemini or mutating Qdrant.

`DELETE /documents/{document_id}` coordinates safe document-scoped removal:
1. `claim_for_deletion()` rejects missing (`404`) or actively `processing`/`embedding` (`409`) documents, then atomically sets `status='failed'` and `document_lifecycle.deletion_requested_at` in one short SQLite transaction so the document is immediately excluded from retrieval, generation, and re-consent/re-indexing before external cleanup begins.
2. `resolve_storage_path()` validates `storage_key` confinement under `upload_dir` before external deletion.
3. `delete_document_points_if_collection_exists()` removes only points matching `document_id` (with `wait=True`) from `aristos_chunks_gemini_v2` and, if present, legacy `aristos_chunks`, without ever deleting or recreating collections.
4. `delete_file()` removes the local source file (`missing_ok=True`), and `delete_document_records()` removes SQLite rows strictly scoped to `document_id` (preserving other documents and legacy orphan `consents` rows). Partial Qdrant (`502`) or local file (`500`) cleanup failures retain metadata with `deletion_pending=True` for idempotent retry.
5. **Frontend conversation invalidation:** Upon confirmed deletion, the React UI immediately aborts pending `/chat/ask` requests and clears the in-memory conversation before sending `DELETE /documents/{document_id}` so partial cleanup failures cannot leave answers from ineligible documents visible.

API errors must remain consistent and must not expose stack traces, secrets, full provider responses, or document text.

## 7. Configuration and security

Use Pydantic Settings (`ARISTOS_*`) for validated environment-based configuration. Non-secret defaults live in `app/core/config.py` and `backend/.env.example`. Load `GEMINI_API_KEY` solely from the backend process environment at operation time, keep `.env` files out of version control, and fail safely when credentials are missing. Do not add managed authentication or workspace membership: this is a single-user MVP.

Under Google Gemini's free tier, submitted document chunks (for embeddings and answer generation) and query strings may be used by Google to improve products. Users must avoid uploading or submitting confidential, sensitive, personal, or proprietary content when running on the free tier. Treat filenames and document content as untrusted, restrict file paths to `upload_dir` via `resolve_storage_path()`, use safe error messages, bound upload/extraction/provider work, separate `system_instruction` from JSON-serialized evidence, disable external tools/search, and validate citation IDs against backend-owned metadata.

## 8. Testing, verification, and known limitations

**Verified (Day 6 Complete — Mocked Backend & Frontend Regression Suites + Prior Live Q&A):**
- **Backend Ruff (`.\.venv\Scripts\python.exe -m ruff check app tests scripts`):** `All checks passed!`.
- **Backend pytest (`.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp=.\.pytest_tmp -v -rs`):** `202 passed, 1 skipped` (zero warnings; automated tests mock Gemini to conserve free-tier quota).
- **Dependency lock (`uv lock --check`):** Passed (`Resolved 57 packages`).
- **Frontend tests (`npm run test`):** `27 passed, 0 failed` (`vitest run` with React Testing Library and mocked `fetch`).
- **Frontend typecheck & build (`npm run typecheck`, `npm run build`):** Passed (`tsc --noEmit` and `vite build`).
- **Live & visual checks:** Live browser-based Gemini Q&A passed prior to Phase 6C.1 UI refinement, and the refined mint-green UI was visually approved; manual browser verification of responsive layouts and UI-driven deletion remains pending.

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
10. Concurrent `DELETE /documents/{document_id}` calls for the same document both pass `claim_for_deletion()` because retries on `deletion_requested_at` are idempotent; external Qdrant (`wait=True`) and local file (`missing_ok=True`) cleanups are idempotent and accepted for this single-user MVP.
11. Manual browser verification of responsive desktop/mobile layouts and UI-driven document deletion remains pending (live browser-based Gemini Q&A passed prior to Phase 6C.1 UI refinement, and the refined UI was visually approved).

**Optional future improvements:**
- Align request-schema bounds with `Settings` dynamically if looser `top_k` or question-length overrides are ever required.

## 9. Seven-day implementation roadmap

1. **Day 1 — Foundation (Complete):** settings and secret handling, modular backend boundaries, SQLite schema/repositories, local storage root, and Docker Compose for Qdrant.
2. **Day 2 — Upload and validation (Complete):** document API/schema, supported format checks, safe filenames, 20 MiB / 300-page / 1 MiB limits, and local source plus SQLite metadata persistence.
3. **Day 3 — Synchronous ingestion (Complete):** extraction and 100k token limit, `cl100k_base` page-aware chunking (700/100), explicit consent, Qdrant indexing, retry/crash recovery, and hybrid integration verification.
4. **Day 4 — Semantic retrieval & Gemini migration (Complete):** question validation, Google Gemini Developer API (`google-genai`, `gemini-embedding-2`, 1536 dims), asymmetric formatting, versioned `aristos_chunks_gemini_v2` isolation (Cosine), provider-scoped consent/identity checks, read-only vector retrieval, and live Docker Qdrant + Gemini verification.
5. **Day 5 — Grounded answers (Backend Complete):** Gemini LLM answer generation (`POST /chat/ask`, `gemini-3.5-flash-lite`), `embedding_and_generation` consent scope, bounded context selection, structured JSON validation, backend-owned citations, full supplied-evidence post-generation revalidation, and fail-closed abstention (with prior hybrid and live RAG smoke passes plus post-correction mocked regression coverage).
6. **Day 6 — Frontend integration, lifecycle & tests (Complete):** React 19 / TypeScript / Tailwind CSS v4 / Vite 8 UI (disclosing Gemini embedding + generation consent, upload, document list/deletion, grounded `/chat/ask` & citation views, refined mint-green UX), `GET /documents/`, `DELETE /documents/{document_id}` with `document_lifecycle` safety and partial-failure retry, and automated backend (`202 passed`) + Vitest frontend (`27 passed`) test suites.
7. **Day 7 — Integration and review (Planned):** exercise the full local workflow (including live Gemini), resolve MVP defects, check configuration and secret handling, document limitations, and review scope completion.

## 10. Explicit MVP exclusions

MongoDB, GridFS, Redis, ARQ, managed authentication, multi-workspace support, background workers, multi-provider routing/fallbacks, reranking, SSE streaming, separately deployed microservices, Kubernetes, and advanced observability are outside the MVP. OCR, hybrid retrieval, conversation history, and production hosting are also deferred unless separately approved.

## 11. Agent Mode & Controlled RAG Gateway (Phase 3B)

To support restricted AI agent integration without weakening the standalone workspace, Aristos adds an opt-in **Agent Mode** (`ARISTOS_AGENT_MODE=true`, default `false`):

- **Role & credential separation (`app/core/auth.py`):** When `agent_mode=false`, standalone endpoints work unchanged while `/agent/*` and `/admin/approvals*` fail closed (`403`). When `agent_mode=true`, the server requires distinct `ARISTOS_ADMIN_API_TOKEN` and `ARISTOS_AGENT_API_TOKEN` (`>= 16` chars, non-identical, `503` if misconfigured). `ARISTOS_AGENT_API_TOKEN` can call only `POST /agent/ask` and is rejected (`403`) on `/documents/*`, `/retrieval/*`, `/chat/*`, and `/admin/approvals*`. Browser-originated/proxy headers (`Origin`, `Referer`, `Sec-Fetch-*`, `X-Forwarded-*`) are rejected on `/agent/*` and `/admin/*`, and `frontend/vite.config.ts` blocks `/api/agent` and `/api/admin` forwarding.
- **Scoped human approval (`agent_approvals` in `app/storage/database.py`, `app/api/routes/admin_approvals.py`, `scripts/manage_approvals.py`):** Human admins issue short-lived approvals bound to `operation="chat_ask"`, exact `bound_question`, explicit `allowed_document_ids`, egress permissions (`share_generated_answer`, `share_source_metadata`, `share_source_excerpts`), expiration, revocation, and `max_uses` (default `1`). Consumption is atomic (`BEGIN IMMEDIATE`) and revalidated post-generation.
- **Document scope & fail-closed egress (`app/api/routes/agent.py`, `app/policy/egress.py`):** Document scope is enforced pre-retrieval (SQLite), inside Qdrant `query_points` filters, during pre/post-generation SQLite revalidation, and through `apply_agent_egress_policy()`.
- **Concurrent instance warning & threat-model limit:** Never run a Standalone Mode (`agent_mode=false`) instance and an Agent Mode (`agent_mode=true`) instance concurrently against the same `backend/data/` or Qdrant store. Application-level auth and egress allowlists do not protect against an agent with unrestricted OS filesystem or shell access to local data or `.env` secrets.
