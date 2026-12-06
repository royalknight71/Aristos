# Aristos Architecture

## 1. Product scope and status

Aristos is a single-user Engineering Knowledge Copilot. The MVP accepts PDF, TXT, and Markdown documents; requires explicit user consent before external AI processing; lets the user ask questions; retrieves relevant passages; and (planned) generates answers grounded in those passages with citations while abstaining when evidence is insufficient.

**Current status (Days 1–4 Semantic Retrieval & Gemini Migration complete; Day 5 grounded answer generation is next):**
- **Implemented:** FastAPI modular monolith, health endpoints (`GET /health`, `GET /health/qdrant`), document upload and validation (`POST /documents/`), local source-file persistence, SQLite metadata (`documents`, `consents`, `provider_consents`, `chunks`), explicit Gemini consent and synchronous ingestion (`POST /documents/{document_id}/consent`), `cl100k_base` tokenization and page-aware chunking, Google Gemini `gemini-embedding-2` (`1536` dims via `google-genai`, verified in automated tests with mocks and live via `smoke_test_gemini_live.py`), versioned Qdrant `aristos_chunks_gemini_v2` indexing (Cosine), crash/retry recovery, legacy OpenAI exclusion/re-consent migration, document-scoped Qdrant cleanup on retry, and read-only semantic retrieval (`POST /retrieval/search`).
- **Planned (Day 5+):** Grounded Gemini LLM question answering, citation validation, and abstention (Day 5), React workflow (only a minimal landing screen exists), full document-deletion API lifecycle (Day 6), and final end-to-end review (Day 7).

## 2. Architecture at a glance

```mermaid
flowchart LR
  U[Single user] --> W[React / TypeScript / Vite / Tailwind]
  W -->|HTTP JSON| A[FastAPI modular monolith]
  A --> S[Local file storage]
  A --> D[(SQLite metadata and lifecycle state)]
  A --> Q[(Qdrant vectors and payloads)]
  A --> E[Google Gemini embeddings]
  A --> L[Google Gemini LLM - planned]
  C[Docker Compose] -. runs locally .-> Q
```

The browser communicates only with FastAPI. The API owns validation, synchronous use-case orchestration, retrieval, provider calls, citation checking (planned), and response shaping. The modular monolith is one Python application organized into focused modules; it is not split into independently deployed services. Document ingestion and retrieval run synchronously in the request/application process. The MVP does not include a worker, queue, Redis, or asynchronous job lifecycle.

### Selected technologies

| Concern | MVP choice |
|---|---|
| Frontend | React, TypeScript, Vite, Tailwind CSS |
| API and validation | Python 3.14, FastAPI, Pydantic |
| Structured application state | SQLite |
| Original document bytes | Local file storage |
| Tokenization & extraction | `tiktoken` (`cl100k_base`) & PyMuPDF |
| Derived semantic index | Qdrant (`v1.20.0`, `aristos_chunks_gemini_v2`) |
| Embedding and answer models | Google Gemini Developer API (`google-genai`, `gemini-embedding-2`) and Gemini LLM (planned) |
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
    routes/            # health.py, documents.py, and retrieval.py HTTP contracts
  core/                # Pydantic Settings and path/limit configuration
  storage/             # file_store.py (local bytes) and database.py (SQLite)
  ingestion/           # extractor.py, tokenizer.py, service.py
  retrieval/           # schemas.py and service.py (read-only semantic search)
  integrations/        # gemini.py, qdrant.py, qdrant_ops.py
  main.py              # FastAPI app factory and lifespan startup/shutdown
```

Planned modules (`answering/`, full frontend workflow, and document deletion endpoint) are not yet implemented.

Routes handle HTTP input/output. Pydantic validates request and response boundaries. Services and integration modules isolate SQLite, local files, Qdrant, and Google Gemini operations. External clients (`QdrantClient`, `SQLiteDatabase`) are initialized and closed through the FastAPI `lifespan`, while synchronous `genai.Client` instances are created per embedding operation with `GEMINI_API_KEY` and closed in `finally`. Configuration and provider secrets remain strictly server-side.

The frontend remains a minimal scaffold until Day 5 connects upload, consent, document listing/deletion, and question/answer views.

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

**Planned answer generation (not yet implemented):**
1. Ask the configured Gemini LLM to answer using retrieved passages as untrusted evidence data (no model tools or actions in the MVP).
2. Validate every citation identifier in the generated response against the passages actually retrieved and build citation labels/page refs from server-side metadata.
3. If retrieval is empty or evidence is inadequate, return a clear abstention instead of asserting an unsupported answer (ordinary JSON response; SSE streaming excluded).

## 6. Planned deletion and failure handling (Day 6 — not implemented as an HTTP endpoint)

The reusable Qdrant helper `delete_document_points()` (`integrations/qdrant_ops.py`) already implements exact `document_id` payload-filtered deletion with `wait=True`. Full user-triggered deletion (marking the document unavailable in SQLite, removing its Qdrant points, deleting the local file, and surfacing partial cleanup failures for retry) remains planned for Day 6.

API errors must remain consistent and must not expose stack traces, secrets, full provider responses, or document text.

## 7. Configuration and security

Use Pydantic Settings (`ARISTOS_*`) for validated environment-based configuration. Non-secret defaults live in `app/core/config.py` and `backend/.env.example`. Load `GEMINI_API_KEY` solely from the backend process environment at operation time, keep `.env` files out of version control, and fail safely when credentials are missing. Do not add managed authentication or workspace membership: this is a single-user MVP.

Under Google Gemini's free tier, submitted document chunks and query strings may be used by Google to improve products. Users must avoid uploading confidential, sensitive, personal, or proprietary content when running on the free tier. Treat filenames and document content as untrusted, restrict file paths to `upload_dir` via `resolve_storage_path()`, use safe error messages, bound upload/extraction/provider work, and validate citation IDs when answering is implemented.

## 8. Testing, verification, and known limitations

**Verified (Day 4 Complete):**
- **Ruff (`.\.venv\Scripts\python.exe -m ruff check app tests scripts`):** `All checks passed!`
- **pytest (`.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp=.\.pytest_tmp -v -rs`):** `138 passed, 1 skipped` (zero warnings; automated tests mock Gemini to conserve free-tier quota, never in production code).
- **Dependency lock (`uv lock --check`):** Passed (`Resolved 57 packages`).
- **Hybrid retrieval smoke test (`backend/scripts/smoke_test_retrieval_hybrid.py`):** PASSED (real FastAPI, SQLite, and Docker Qdrant with mocked Gemini embeddings).
- **Live Gemini integration smoke test (`backend/scripts/smoke_test_gemini_live.py`):** PASSED (real Gemini `gemini-embedding-2` 1536-dim document/query embeddings and real Docker Qdrant indexing/retrieval verified).
- **Pre-merge code review:** Approved.

**Known limitations:**
1. Gemini free-tier rate/daily limits vary by project, and free-tier inputs may be used by Google to improve products.
2. Local `cl100k_base` token counting is an estimate rather than an exact Gemini token count.
3. Filtering Qdrant by authoritative SQLite point IDs (`HasIdCondition`) assumes a bounded single-user MVP corpus.
4. Mock embeddings are used strictly in automated tests to conserve free-tier quota, never in production code.
5. Startup recovery (`recover_interrupted_embeddings`) assumes a single backend process.
6. Provider timeouts (`30s`) and the `120s` embedding budget are best-effort, not hard OS/process cancellation.
7. Existing development database `consents`-table foreign-key migration is blocked by a legacy orphan consent record, which is intentionally preserved without resetting the database.
8. `test_symlink_escape_detection` skips on Windows when symlink creation privilege (`WinError 1314`) is absent.

**Optional future improvements (deferred from Day 4 review):**
- Align request-schema bounds with `Settings` dynamically if looser `top_k` or question-length overrides are ever required.
- Add an explicit Gemini external-provider notice to the `POST /documents/{document_id}/consent` OpenAPI docstring.

## 9. Seven-day implementation roadmap

1. **Day 1 — Foundation (Complete):** settings and secret handling, modular backend boundaries, SQLite schema/repositories, local storage root, and Docker Compose for Qdrant.
2. **Day 2 — Upload and validation (Complete):** document API/schema, supported format checks, safe filenames, 20 MiB / 300-page / 1 MiB limits, and local source plus SQLite metadata persistence.
3. **Day 3 — Synchronous ingestion (Complete):** extraction and 100k token limit, `cl100k_base` page-aware chunking (700/100), explicit consent, Qdrant indexing, retry/crash recovery, and hybrid integration verification.
4. **Day 4 — Semantic retrieval & Gemini migration (Complete):** question validation, Google Gemini Developer API (`google-genai`, `gemini-embedding-2`, 1536 dims), asymmetric formatting, versioned `aristos_chunks_gemini_v2` isolation (Cosine), provider-scoped consent/identity checks, read-only vector retrieval, and live Docker Qdrant + Gemini verification.
5. **Day 5 — Grounded answers & frontend workflow (Next milestone):** Gemini LLM answer generation, citation validation, basic abstention, and React UI for upload, consent, document list/deletion, question input, answer/citation display, and loading/error states.
6. **Day 6 — Deletion and tests (Planned):** complete recoverable vector/source cleanup endpoint and add full lifecycle/retrieval/citation/abstention/deletion tests.
7. **Day 7 — Integration and review (Planned):** exercise the full local workflow (including live Gemini), resolve MVP defects, check configuration and secret handling, document limitations, and review scope completion.

## 10. Explicit MVP exclusions

MongoDB, GridFS, Redis, ARQ, managed authentication, multi-workspace support, background workers, multi-provider routing/fallbacks, reranking, SSE streaming, separately deployed microservices, Kubernetes, and advanced observability are outside the MVP. OCR, hybrid retrieval, conversation history, and production hosting are also deferred unless separately approved.
