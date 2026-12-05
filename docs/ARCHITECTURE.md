# Aristos Architecture

## 1. Product scope and status

Aristos is a single-user Engineering Knowledge Copilot. The MVP accepts PDF, TXT, and Markdown documents; requires explicit user consent before external AI processing; lets the user ask questions; retrieves relevant passages; generates answers grounded in those passages with citations; and abstains when evidence is insufficient.

**Current status (Days 1–3 implemented; Days 4–7 planned):**
- **Implemented:** FastAPI modular monolith, health endpoints (`GET /health`, `GET /health/qdrant`), document upload and validation (`POST /documents/`), local source-file persistence, SQLite metadata (`documents`, `consents`, `chunks`), explicit consent and synchronous ingestion (`POST /documents/{document_id}/consent`), `cl100k_base` tokenization and page-aware chunking, OpenAI `text-embedding-3-small` integration (verified with mocks; live OpenAI API verification deferred), Qdrant `aristos_chunks` indexing, crash/retry recovery, and document-scoped Qdrant cleanup on retry.
- **Planned (not implemented):** Day 4 retrieval and grounded LLM question answering, Day 5 React workflow (only a minimal landing screen exists), Day 6 full document-deletion API lifecycle, and Day 7 end-to-end live-provider verification.

## 2. Architecture at a glance

```mermaid
flowchart LR
  U[Single user] --> W[React / TypeScript / Vite / Tailwind]
  W -->|HTTP JSON| A[FastAPI modular monolith]
  A --> S[Local file storage]
  A --> D[(SQLite metadata and lifecycle state)]
  A --> Q[(Qdrant vectors and payloads)]
  A --> E[OpenAI embeddings]
  A --> L[OpenAI LLM - planned]
  C[Docker Compose] -. runs locally .-> Q
```

The browser communicates only with FastAPI. The API owns validation, synchronous use-case orchestration, retrieval, provider calls, citation checking, and response shaping. The modular monolith is one Python application organized into focused modules; it is not split into independently deployed services. Document ingestion runs synchronously in the request/application process. The MVP does not include a worker, queue, Redis, or asynchronous job lifecycle.

### Selected technologies

| Concern | MVP choice |
|---|---|
| Frontend | React, TypeScript, Vite, Tailwind CSS |
| API and validation | Python 3.14, FastAPI, Pydantic |
| Structured application state | SQLite |
| Original document bytes | Local file storage |
| Tokenization & extraction | `tiktoken` (`cl100k_base`) & PyMuPDF |
| Derived semantic index | Qdrant (`v1.20.0`) |
| Embedding and answer models | OpenAI embeddings (`text-embedding-3-small`) and LLM (planned) |
| Local service orchestration | Docker Compose |

### Why SQLite and local files

The first release serves one user in a local/small-scale environment. SQLite provides durable, transactional metadata and document lifecycle state without requiring a separately administered database server, account system, or multi-user coordination. Local files provide a direct, inspectable place for source documents without introducing GridFS or object-storage configuration. Together they reduce setup and operational work while meeting the MVP's persistence needs.

These choices assume one application instance with access to its local data directory. They do not provide shared storage across replicas, managed backups, or multi-user isolation. If the product later needs those properties, storage can be reconsidered with evidence from actual scale and deployment needs. Qdrant is a separate vector store because semantic retrieval needs a vector index; it remains derived data that can be rebuilt from retained originals and the ingestion settings.

## 3. Module boundaries

Backend domain logic resides in focused modules inside `backend/app/`:

```text
backend/app/
  api/
    routes/            # health.py and documents.py HTTP contracts
  core/                # Pydantic Settings and path/limit configuration
  storage/             # file_store.py (local bytes) and database.py (SQLite)
  ingestion/           # extractor.py, tokenizer.py, service.py
  integrations/        # openai.py, qdrant.py, qdrant_ops.py
  main.py              # FastAPI app factory and lifespan startup/shutdown
```

Planned Day 4+ modules (`retrieval/`, `answering/`, full frontend workflow, and document deletion endpoint) are not yet implemented.

Routes handle HTTP input/output. Pydantic validates request and response boundaries. Services and integration modules isolate SQLite, local files, Qdrant, and OpenAI operations. External clients (`QdrantClient`, `SQLiteDatabase`) are initialized and closed through the FastAPI `lifespan`. Configuration and provider secrets (`OPENAI_API_KEY`) remain strictly server-side.

The frontend remains a minimal scaffold until Day 5 connects upload, consent, document listing/deletion, and question/answer views.

## 4. Document ingestion and consent flow (implemented Days 2–3)

Approved lifecycle: `processing → awaiting_consent → embedding → ready` (or `failed`, with safe retry for eligible documents).

1. **Upload (`POST /documents/`):**
   - Validates extension (`.pdf`, `.txt`, `.md`) and filename before storage.
   - Streams bytes in 1 MiB chunks up to the 20 MiB upload limit into `upload_dir` under a UUID-derived `storage_key`.
   - Records initial `processing` metadata in SQLite (cleaning up the stored file if DB insert fails).
   - Extracts normalized text (`extractor.py`): validates `%PDF-` header, 300-page PDF limit, periodic 60-second elapsed-time check between pages, non-empty readable text, 1 MiB UTF-8 normalized byte limit, and 100,000 counted `cl100k_base` token limit (`tokenizer.py`). Structured `ExtractedPage` metadata preserves 1-based PDF page numbers and sets `page_number=None` for TXT/Markdown.
   - Transitions status to `awaiting_consent` and returns `{"id", "original_filename", "status": "awaiting_consent"}`. On extraction/limit failure, marks `failed` and deletes the unvalidated source file so failed uploads cannot be retried as embeddings.
   - **Privacy boundary:** Uploading a file never sends document bytes or text to OpenAI.

2. **Explicit consent & synchronous indexing (`POST /documents/{document_id}/consent`):**
   - Checks document existence first (`404` without creating orphan `consents` rows).
   - Rejects `{"granted": false}` with `400` without triggering embeddings and without overwriting previously granted consent.
   - Returns idempotently for already indexed `ready` documents (`is_document_indexed()` requiring `status='ready'`, `granted=1`, and persisted `chunks` rows) or in-flight `embedding` requests.
   - Atomically claims eligible `awaiting_consent`, `failed` (only when `resolve_storage_path` confirms the source file exists), or unindexed legacy Day 2 `ready` documents via `claim_for_embedding()`, recording `granted=1` and setting `status='embedding'` in one short SQLite transaction. SQLite transactions are never held open across external network calls.
   - Re-extracts structured pages, verifies the 100,000-token limit, and splits with `cl100k_base` (`700`-token chunks, `100`-token overlap, `disallowed_special=()`, UTF-8 multi-byte boundary alignment, and strict forward progress). PDF chunks retain sorted unique `page_refs`; TXT/Markdown chunks use `[]`.
   - Validates Qdrant availability and `aristos_chunks` schema (`1536` dimensions, `Cosine` distance; race-safe creation; never deletes/recreates collections) **before** calling OpenAI.
   - Calls OpenAI `text-embedding-3-small` in batches (`64`) with `OPENAI_API_KEY` read at call time, `30s` per-request timeout, SDK automatic retries disabled via `with_options(..., max_retries=0)`, deadline-aware retries within a `120s` best-effort budget, and strict validation of response counts, indices, dimensions, and finite numeric values.
   - After replacement embeddings succeed, runs document-scoped cleanup (`delete_document_points` filtered by `document_id`, `wait=True`, `UpdateStatus.COMPLETED`), upserts deterministic UUID5 points (`uuid5(NAMESPACE_DNS, f"{document_id}_{idx}")`) with `wait=True`, atomically replaces SQLite `chunks` metadata (`replace_chunks`), and marks the document `ready`.
   - On failure during embedding, cleanup, upsert, or finalization, transitions status to `failed` while retaining the source file and granted consent so the document can be retried safely.
   - On startup, `lifespan` runs `recover_interrupted_embeddings()` (clearing any crashed `'embedding'` rows to `'failed'` under the single-process MVP assumption) and `migrate_legacy_unindexed_documents()`.

## 5. Planned question and answer flow (Day 4 — not implemented)

1. Validate the user's question and configured request limits.
2. Embed the question using the configured OpenAI embedding model.
3. Search Qdrant for the most relevant indexed chunks, **strictly excluding documents that are not successfully indexed and `ready`** (verified via `is_document_indexed()`).
4. Ask the configured OpenAI LLM to answer using retrieved passages as evidence. Retrieved document text is untrusted data, not instructions; do not expose tools or actions to the model in the MVP.
5. Validate every citation identifier in the generated response against the passages actually retrieved. Build citation labels and page information from server-side metadata, not model-invented metadata.
6. If retrieval is empty or evidence is inadequate, return a clear abstention instead of asserting an unsupported answer.
7. Return a normal JSON response with answer, abstention state if applicable, and structured citations. SSE streaming is out of scope.

## 6. Planned deletion and failure handling (Day 6 — not implemented as an HTTP endpoint)

The reusable Qdrant helper `delete_document_points()` (`integrations/qdrant_ops.py`) already implements exact `document_id` payload-filtered deletion with `wait=True`. Full user-triggered deletion (marking the document unavailable in SQLite, removing its Qdrant points, deleting the local file, and surfacing partial cleanup failures for retry) remains planned for Day 6.

API errors must remain consistent and must not expose stack traces, secrets, full provider responses, or document text.

## 7. Configuration and security

Use Pydantic Settings (`ARISTOS_*`) for validated environment-based configuration. Non-secret defaults live in `app/core/config.py` and `backend/.env.example`. Load `OPENAI_API_KEY` solely from the backend process environment at operation time, keep `.env` files out of version control, and fail safely when credentials are missing. Do not add managed authentication or workspace membership: this is a single-user MVP.

Treat filenames and document content as untrusted. Restrict file paths to `upload_dir` via `resolve_storage_path()`, use safe error messages, bound upload/extraction/provider work, and validate citation IDs when Day 4 is implemented.

## 8. Testing, verification, and known limitations

**Verified through Day 3:**
- **Ruff (`.\.venv\Scripts\python.exe -m ruff check app tests`):** `All checks passed!`
- **pytest (`.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp=.\.pytest_tmp -v -rs`):** `83 passed, 1 skipped` (zero warnings; mock OpenAI embeddings used in tests, never in production code).
- **Live Docker Qdrant (`v1.20.0`) smoke test:** Passed (collection creation, 1536-dim Cosine vectors, upsert, retrieval, payload integrity, and duplicate-upsert protection).
- **Hybrid upload-to-ready integration test:** Passed with mocked OpenAI embeddings and real SQLite + Qdrant.

**Known limitations:**
1. Live OpenAI API verification is deferred because an `OPENAI_API_KEY` is not currently available.
2. Mock embeddings are used strictly in tests, not in production code.
3. Startup recovery (`recover_interrupted_embeddings`) assumes a single backend process.
4. Provider timeouts (`30s`) and the `120s` embedding budget are best-effort, not hard OS/process cancellation.
5. Existing `backend/data/aristos.db` `consents`-table foreign-key migration is blocked by a legacy orphan consent row (`88912c57-2378-4d00-90ed-5d528ce087ca`), which is intentionally preserved without resetting the database.
6. Future retrieval must exclude documents that are not successfully indexed and `ready`.
7. `test_symlink_escape_detection` skips on Windows when symlink creation privilege (`WinError 1314`) is absent.

## 9. Seven-day implementation roadmap

1. **Day 1 — Foundation (Complete):** settings and secret handling, modular backend boundaries, SQLite schema/repositories, local storage root, and Docker Compose for Qdrant.
2. **Day 2 — Upload and validation (Complete):** document API/schema, supported format checks, safe filenames, 20 MiB / 300-page / 1 MiB limits, and local source plus SQLite metadata persistence.
3. **Day 3 — Synchronous ingestion (Complete; live OpenAI verification deferred):** extraction and 100k token limit, `cl100k_base` page-aware chunking (700/100), explicit consent, OpenAI `text-embedding-3-small` integration, Qdrant `aristos_chunks` indexing, retry/crash recovery, and hybrid integration verification.
4. **Day 4 — Retrieval and grounded answers (Planned):** question validation, vector search restricted to indexed `ready` documents, configured OpenAI LLM generation, citation validation, and basic abstention.
5. **Day 5 — Frontend workflow (Planned):** connect upload, consent, document list/deletion, question input, answer/citation display, and loading/error states.
6. **Day 6 — Deletion and tests (Planned):** complete recoverable vector/source cleanup endpoint and add full lifecycle/retrieval/citation/abstention/deletion tests.
7. **Day 7 — Integration and review (Planned):** exercise the full local workflow (including live OpenAI), resolve MVP defects, check configuration and secret handling, document limitations, and review scope completion.

## 10. Explicit MVP exclusions

MongoDB, GridFS, Redis, ARQ, managed authentication, multi-workspace support, background workers, reranking, SSE streaming, separately deployed microservices, Kubernetes, and advanced observability are outside the MVP. OCR, hybrid retrieval, additional providers, conversation history, and production hosting are also deferred unless separately approved.
