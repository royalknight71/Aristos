# Aristos MVP Implementation Decisions

**Status:** Simplified single-user MVP scope approved; **Days 1–3 implemented and hybrid-verified (live OpenAI API verification deferred)**. Days 4–7 remain planned and must not be described as implemented.

## 1. Product and implementation status

Aristos is a single-user Engineering Knowledge Copilot. The MVP accepts PDF, TXT, and Markdown files, requires explicit consent before external AI processing, lets the user ask questions, retrieves relevant passages, generates answers grounded in those passages with citations, and abstains when evidence is insufficient.

**Implemented today (Days 1–3):**
- FastAPI modular monolith with `GET /health` and `GET /health/qdrant`, Pydantic Settings (`ARISTOS_*`), and lifespan-managed `QdrantClient` and `SQLiteDatabase`.
- `POST /documents/` upload validation, safe UUID-derived local file storage (`file_store.py`), PyMuPDF/UTF-8 extraction (`extractor.py`), normalized-byte (`1 MiB`) and token (`100,000`) limit enforcement, and `processing → awaiting_consent` persistence.
- `POST /documents/{document_id}/consent` explicit consent workflow, `cl100k_base` UTF-8-safe chunking (`700` tokens, `100` overlap) with structured PDF `page_refs` (`[]` for TXT/MD), OpenAI `text-embedding-3-small` (`1536` dims) integration with deadline-aware retries (`120s` budget), Qdrant `aristos_chunks` schema validation, document-scoped cleanup (`delete_document_points`), deterministic UUID5 point upserts (`wait=True`), atomic status claiming (`claim_for_embedding`), SQLite `consents`/`chunks` metadata persistence, crash recovery (`recover_interrupted_embeddings`), and legacy Day 2 unindexed `ready` migration (`migrate_legacy_unindexed_documents`).

**Planned (Days 4–7):** retrieval, OpenAI LLM answer generation, citation validation, abstention, user-facing React workflow, and HTTP document deletion endpoint.

## 2. Approved architecture and technology

Use one modular-monolith Python/FastAPI application with Pydantic validation and synchronous ingestion. Keep a React, TypeScript, Vite, and Tailwind frontend. Run local infrastructure through Docker Compose (`qdrant/qdrant:v1.20.0`). Use SQLite for metadata and document lifecycle state, local file storage for originals, Qdrant for derived vector data, and OpenAI for embeddings and (planned) answer generation.

| Area | Approved MVP decision | State |
|---|---|---|
| Product access | Single user; no managed authentication or workspace model | Implemented (no auth by design) |
| Frontend | React, TypeScript, Vite, Tailwind CSS | Scaffold exists; MVP workflow planned (Day 5) |
| Backend | Python 3.14, FastAPI, Pydantic; modular monolith | Implemented through Day 3 |
| Ingestion | Synchronous within the API/application process | Implemented (Days 2–3) |
| Metadata and lifecycle | SQLite (`documents`, `consents`, `chunks`) | Implemented (Days 1–3) |
| Source documents | Local file storage under an application-controlled root | Implemented (Day 2) |
| Vector search | Qdrant (`aristos_chunks`, 1536 dims, `Cosine`) | Indexing implemented (Day 3); search planned (Day 4) |
| Model calls | OpenAI embeddings (`text-embedding-3-small`) and LLM | Embeddings implemented (mock-verified; live API deferred); LLM planned (Day 4) |
| Local orchestration | Docker Compose | Implemented (Day 1) |

### Why SQLite and local file storage

The MVP is a single-user application, so SQLite is sufficient for durable metadata and lifecycle records without the operational overhead of a managed/server database or multi-user coordination. It provides transactions for local application state. Local files keep source documents easy to persist and inspect without GridFS or object-storage setup. These choices fit one application instance with access to its data directory and make local setup and backup straightforward.

This scope does not require horizontal replicas, shared file storage, organization isolation, or large concurrent write volumes. SQLite and local files do not provide those properties; reconsider them only if real deployment needs require it. Qdrant remains separate because it provides vector search. Its vectors are derived from originals and can be rebuilt.

### SQLite metadata schema and migrations

Use Python's built-in `sqlite3`. The default database path is `backend/data/aristos.db`, resolved from the backend project location (`ARISTOS_DATABASE_PATH` overrides it). `PRAGMA foreign_keys = ON` is enabled on every connection opened by `SQLiteDatabase._connection()`.

Tables managed by `SQLiteDatabase.initialize()`:
- `documents`: `id TEXT PRIMARY KEY`, `original_filename TEXT NOT NULL`, `storage_key TEXT NOT NULL`, `status TEXT NOT NULL`. Approved Day 3 statuses: `processing`, `awaiting_consent`, `embedding`, `ready`, `failed`.
- `consents`: `document_id TEXT PRIMARY KEY`, `granted BOOLEAN NOT NULL`, `granted_at TIMESTAMP NOT NULL`, `FOREIGN KEY (document_id) REFERENCES documents(id)`.
- `chunks`: `id TEXT PRIMARY KEY` (deterministic UUID5), `document_id TEXT NOT NULL`, `chunk_index INTEGER NOT NULL`, `chunk_id TEXT NOT NULL`, `page_refs TEXT` (JSON array of ints), `FOREIGN KEY (document_id) REFERENCES documents(id)`.

Migration behavior:
- **Foreign-key migration (`_ensure_foreign_keys`):** On startup, `initialize()` inspects `PRAGMA foreign_key_list(consents)` and `PRAGMA foreign_key_list(chunks)`. Legacy tables lacking foreign keys are transactionally rebuilt to enforce `FOREIGN KEY (document_id) REFERENCES documents(id)` **only when zero orphan rows exist**. If orphan rows exist (as in the current local `backend/data/aristos.db` `consents` table, which holds legacy orphan `'88912c57-2378-4d00-90ed-5d528ce087ca'`), migration for that table is skipped with a warning rather than silently deleting user data or resetting the database.
- **Legacy Day 2 `ready` migration (`migrate_legacy_unindexed_documents`):** Transitions any `documents` row with `status = 'ready'` lacking granted consent or chunk metadata back to `awaiting_consent`, preserving original files and metadata and requiring explicit consent before indexing.
- **Interrupted embedding recovery (`recover_interrupted_embeddings`):** On startup, transitions any row left in `embedding` back to `failed` so eligible documents can be retried via `POST /documents/{document_id}/consent`. **Limitation:** This assumes a single backend process and must be reconsidered before multi-worker deployment.

## 3. Preserved input, tokenization, and chunking decisions

| Limit or default | MVP value | Handling |
|---|---|---|
| File formats | PDF, TXT, Markdown | Reject unsupported extensions (`400`) and invalid headers (`422`) |
| Upload bytes | 20 MiB maximum | Stream-enforced (`400`); never silently truncated |
| PDF pages | 300 maximum | Reject excess pages (`422`) |
| Extraction duration | 60 seconds per document | Periodic elapsed-time check between pages (best-effort, not hard kill) |
| Normalized text | 1 MiB UTF-8 or 100,000 `cl100k_base` tokens, whichever comes first | Reject (`422`) during upload and again before OpenAI calls |
| Tokenizer & chunking | `tiktoken` `cl100k_base`; 700 tokens, 100-token overlap | Validates `max_tokens > 0`, `0 <= overlap < max_tokens`; `disallowed_special=()`; UTF-8 boundary-safe |
| Page references | Structured PyMuPDF 1-based page numbers; `[]` for TXT/MD | Uses `ExtractedPage` metadata, never regex on `"Page X:"` text |
| Embedding model | `text-embedding-3-small` (`1536` dims) | Configurable; `30s` per-request timeout, `max_retries=2` (deadline-aware), `120s` best-effort budget |

OCR remains out of scope; empty or image-only PDFs fail clearly with `422`.

## 4. Synchronous ingestion, consent, and Qdrant indexing decisions

- **No OpenAI calls on upload:** `POST /documents/` stops at `awaiting_consent`.
- **Explicit consent API (`POST /documents/{document_id}/consent`):**
  - Document existence is verified first (`404` with zero orphan `consents` rows).
  - `{"granted": false}` never triggers embeddings and never overwrites previously granted consent (`400`).
  - `{"granted": true}` atomically claims `awaiting_consent`, `failed` (only when `resolve_storage_path` confirms the source file exists), or unindexed legacy `ready` documents via `claim_for_embedding()`.
  - Concurrent consent requests for the same document cannot duplicate embedding work.
- **Qdrant collection & point lifecycle (`qdrant_ops.py`):**
  - Collection `aristos_chunks` uses typed `VectorParams(size=1536, distance=Distance.COSINE)`.
  - `ensure_collection()` validates Qdrant availability and existing collection schema **before** paid OpenAI requests, handles 409/already-exists creation races safely, and never deletes or recreates existing collections automatically.
  - Deterministic point IDs use `uuid5(NAMESPACE_DNS, f"{document_id}_{chunk_index}")`.
  - On retry or re-indexing, after replacement embeddings are generated and validated, `delete_document_points()` removes prior points matching `document_id` (confirmed via `wait=True` and `UpdateStatus.COMPLETED`) before `upsert_points()` writes replacement points (`wait=True`).
  - `replace_chunks()` and `update_document_status(..., "ready")` execute only after confirmed Qdrant upsert. Failures mark the document `failed` while retaining the source file and granted consent for safe retry.

## 5. Retrieval, answers, citations, and abstention (Day 4 — planned)

Start with dense Qdrant vector retrieval filtered to documents verified as indexed and ready (`is_document_indexed()` — future retrieval **must exclude documents that are not successfully indexed and `ready`**). Reranking is excluded. The answer flow uses retrieved passages as evidence for the configured OpenAI LLM. Document content is untrusted input and must not override system instructions; the MVP exposes no model tools or actions.

Validate generated citation IDs against the passages retrieved for that question. Build citation labels and page references from server-side metadata. Return structured citations with the answer. If retrieval yields no useful support or the available evidence is insufficient, return a clear abstention instead of asserting an unsupported answer. Add core pipeline tests for citation validation and abstention.

Use ordinary JSON request/response behavior; SSE streaming is excluded. Conversation history is not required for the MVP unless added through a later scope decision.

A specific chat-model identifier and context/output/token/cost budgets remain unresolved and must be selected before enabling Day 4 answer generation.

## 6. Security, configuration, verification, and known limitations

- Validate request schemas, file type and size, filenames, PDF pages, extracted text, token counts, and (Day 4) question input. Do not trust client-supplied MIME types or file paths.
- Use Pydantic Settings (`ARISTOS_*`) for non-secret configuration and read `OPENAI_API_KEY` from the backend environment at operation time. Never commit secrets, log document contents/vectors/keys, or send secrets to the frontend.
- **Current verification baseline (Day 3):**
  - Ruff: `All checks passed!`
  - pytest: `83 passed, 1 skipped` (zero warnings; automated tests mock OpenAI and do not touch `backend/data/aristos.db`)
  - Live Docker Qdrant (`v1.20.0`) smoke test: Passed
  - Hybrid upload-to-ready integration test (real SQLite + Qdrant, mocked OpenAI embeddings): Passed
- **Documented limitations:**
  1. Live OpenAI API verification is deferred because an `OPENAI_API_KEY` is not currently available.
  2. Mock embeddings are used only in tests, never in production code.
  3. Startup recovery (`recover_interrupted_embeddings`) assumes a single backend process.
  4. Provider timeouts (`30s`) and embedding budget (`120s`) are best-effort, not hard process cancellation.
  5. Existing `backend/data/aristos.db` `consents`-table foreign-key migration is blocked by a legacy orphan record (`88912c57-2378-4d00-90ed-5d528ce087ca`), which is intentionally preserved without data deletion or database reset.
  6. Future retrieval must exclude documents that are not successfully indexed and `ready`.
  7. `test_symlink_escape_detection` skips on Windows when OS symlink privileges (`WinError 1314`) are absent.

## 7. Explicitly superseded or excluded decisions

Older architecture/decision text described a team application with MongoDB/GridFS, Redis/ARQ, separate workers, managed authentication, workspaces, asynchronous jobs, SSE, and larger operational infrastructure. Those choices are superseded by the approved MVP scope and must not be treated as active requirements.

Excluded from MVP: MongoDB, GridFS, Redis, ARQ, managed authentication, multi-workspace support, background workers, reranking, SSE streaming, microservices, Kubernetes, and advanced observability. Also out of scope: OCR, hybrid retrieval, additional model providers, answer caching, production deployment, and organization administration. Do not add dependencies or services for these features.

## 8. Seven-day implementation roadmap

1. **Day 1 — Foundation (Complete):** configure environment/secret handling; establish modular monolith boundaries, SQLite access, local storage paths, and Docker Compose for Qdrant.
2. **Day 2 — Upload and validation (Complete):** implement API schemas and metadata; validate PDF/TXT/Markdown, safe filenames, 20 MiB uploads, PDF pages, and persist source files.
3. **Day 3 — Ingestion (Complete; live OpenAI verification deferred):** extraction, 1 MiB / 100k token limits, `cl100k_base` page-aware chunking (700/100), explicit consent, OpenAI embeddings integration, Qdrant `aristos_chunks` indexing, retry/crash recovery, and hybrid integration testing.
4. **Day 4 — Question answering (Planned):** add query validation, vector retrieval excluding unindexed documents, configured OpenAI LLM answers, citation validation, and basic abstention.
5. **Day 5 — Frontend (Planned):** connect document upload/consent/list/delete and question/answer/citation screens with loading and error states.
6. **Day 6 — Lifecycle and tests (Planned):** finish recoverable deletion endpoint and vector cleanup; add API and core pipeline tests for validation, failures, ingestion, citations, abstention, and deletion.
7. **Day 7 — Integration review (Planned):** exercise the complete local workflow (including live OpenAI), fix MVP blockers, review secret/configuration handling, document limitations, and report actual completion evidence.

## 9. Remaining implementation decisions (Day 4+)

- Select a specific OpenAI chat model and bounded context, output, and cost budgets before enabling Day 4 answer generation.
- Define concrete Day 4 question/answer response schemas, citation format, and abstention threshold policy.
- Define Day 6 deletion API status/retry contracts for partial Qdrant vs local-file cleanup failures.
- Decide whether to resolve the legacy orphan consent record (`88912c57-2378-4d00-90ed-5d528ce087ca`) in `backend/data/aristos.db` before enabling strict schema-level FKs on that dev database.
