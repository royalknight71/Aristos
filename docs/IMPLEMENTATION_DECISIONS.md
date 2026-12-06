# Aristos MVP Implementation Decisions

**Status:** Simplified single-user MVP scope approved; **Days 1–4 Semantic Retrieval & Gemini Migration complete and verified (including live Docker Qdrant and live Gemini smoke tests); Day 5 grounded answer generation is the next milestone.** Grounded LLM answering and Days 5–7 remain planned and must not be described as implemented.

## 1. Product and implementation status

Aristos is a single-user Engineering Knowledge Copilot. The MVP accepts PDF, TXT, and Markdown files, requires explicit consent before external AI processing, lets the user ask questions, retrieves relevant passages, and (planned) generates answers grounded in those passages with citations while abstaining when evidence is insufficient.

**Implemented today (Days 1–4 Semantic Retrieval & Gemini Migration):**
- FastAPI modular monolith with `GET /health` and `GET /health/qdrant`, Pydantic Settings (`ARISTOS_*`), and lifespan-managed `QdrantClient` and `SQLiteDatabase`.
- `POST /documents/` upload validation, safe UUID-derived local file storage (`file_store.py`), PyMuPDF/UTF-8 extraction (`extractor.py`), normalized-byte (`1 MiB`) and local token (`100,000`) limit enforcement, and `processing → awaiting_consent` persistence.
- `POST /documents/{document_id}/consent` explicit provider-scoped consent workflow (`provider_consents`), `cl100k_base` UTF-8-safe chunking (`700` tokens, `100` overlap) with structured PDF `page_refs` (`[]` for TXT/MD), Google Gemini `gemini-embedding-2` (`1536` dims via `google-genai`, asymmetric task prefixes, separate `Content` objects, deadline-aware retries within `120s` budget), versioned Qdrant `aristos_chunks_gemini_v2` schema validation, document-scoped cleanup (`delete_document_points`), deterministic UUID5 point upserts (`wait=True`), atomic status claiming (`claim_for_embedding`), SQLite `chunks.embedding_identity` metadata persistence, crash recovery (`recover_interrupted_embeddings`), and legacy OpenAI/unindexed `ready` migration (`migrate_legacy_unindexed_documents`).
- `POST /retrieval/search` read-only semantic retrieval with question/bounds validation, Gemini query embedding (`task: question answering | query: {question}`), pre-`top_k` Qdrant filtering by `document_id`, `embedding_identity`, and SQLite point IDs, post-search eligibility/payload re-verification, and raw Cosine similarity scoring.

**Planned (Day 5+):** Gemini LLM answer generation, citation validation, abstention, user-facing React workflow, and HTTP document deletion endpoint.

## 2. Approved architecture and technology

Use one modular-monolith Python/FastAPI application with Pydantic validation and synchronous ingestion/retrieval. Keep a React, TypeScript, Vite, and Tailwind frontend. Run local infrastructure through Docker Compose (`qdrant/qdrant:v1.20.0`). Use SQLite for metadata and document lifecycle state, local file storage for originals, Qdrant for derived vector data, and Google Gemini Developer API (`google-genai`) for embeddings and (planned) answer generation.

| Area | Approved MVP decision | State |
|---|---|---|
| Product access | Single user; no managed authentication or workspace model | Implemented (no auth by design) |
| Frontend | React, TypeScript, Vite, Tailwind CSS | Scaffold exists; MVP workflow planned (Day 5) |
| Backend | Python 3.14, FastAPI, Pydantic; modular monolith | Implemented through Day 4 Retrieval |
| Ingestion | Synchronous within the API/application process | Implemented (Days 2–3, migrated to Gemini) |
| Metadata and lifecycle | SQLite (`documents`, `consents`, `provider_consents`, `chunks`) | Implemented (Days 1–4) |
| Source documents | Local file storage under an application-controlled root | Implemented (Day 2) |
| Vector search | Qdrant (`aristos_chunks_gemini_v2`, 1536 dims, `Cosine`) | Indexing & retrieval implemented (Days 3–4) |
| Model calls | Google Gemini (`gemini-embedding-2`, 1536 dims) and Gemini LLM | Embeddings complete & live-verified; LLM planned (Day 5) |
| Local orchestration | Docker Compose | Implemented (Day 1) |

### Why Google Gemini replaced OpenAI

Day 3 initially targeted OpenAI `text-embedding-3-small`, which could not be verified live because paid OpenAI credits were unavailable. For a zero-cost development, testing, and interview-demonstration workflow, the project migrated to Google's Gemini Developer API (`google-genai` SDK, stable `gemini-embedding-2` at `1536` dimensions) using its synchronous free-tier embedding endpoint (`embed_content` / `batchEmbedContents`). The paid asynchronous Gemini Batch API and multi-provider routing layers are explicitly excluded.

### Why SQLite and local file storage

The MVP is a single-user application, so SQLite is sufficient for durable metadata and lifecycle records without the operational overhead of a managed/server database or multi-user coordination. It provides transactions for local application state. Local files keep source documents easy to persist and inspect without GridFS or object-storage setup. These choices fit one application instance with access to its data directory and make local setup and backup straightforward.

This scope does not require horizontal replicas, shared file storage, organization isolation, or large concurrent write volumes. SQLite and local files do not provide those properties; reconsider them only if real deployment needs require it. Qdrant remains separate because it provides vector search. Its vectors are derived from originals and can be rebuilt.

### SQLite metadata schema and migrations

Use Python's built-in `sqlite3`. The default database path is `backend/data/aristos.db`, resolved from the backend project location (`ARISTOS_DATABASE_PATH` overrides it). `PRAGMA foreign_keys = ON` is enabled on every connection opened by `SQLiteDatabase._connection()`.

Tables managed by `SQLiteDatabase.initialize()`:
- `documents`: `id TEXT PRIMARY KEY`, `original_filename TEXT NOT NULL`, `storage_key TEXT NOT NULL`, `status TEXT NOT NULL`. Approved statuses: `processing`, `awaiting_consent`, `embedding`, `ready`, `failed`.
- `consents` (preserved historical/legacy consent table): `document_id TEXT PRIMARY KEY`, `granted BOOLEAN NOT NULL`, `granted_at TIMESTAMP NOT NULL`, `FOREIGN KEY (document_id) REFERENCES documents(id)`.
- `provider_consents` (provider-scoped consent): `document_id TEXT NOT NULL`, `provider TEXT NOT NULL`, `granted BOOLEAN NOT NULL`, `granted_at TIMESTAMP NOT NULL`, `PRIMARY KEY (document_id, provider)`, `FOREIGN KEY (document_id) REFERENCES documents(id)`.
- `chunks`: `id TEXT PRIMARY KEY` (deterministic UUID5), `document_id TEXT NOT NULL`, `chunk_index INTEGER NOT NULL`, `chunk_id TEXT NOT NULL`, `page_refs TEXT` (JSON array of ints), `embedding_identity TEXT`, `FOREIGN KEY (document_id) REFERENCES documents(id)`.

Migration behavior:
- **Foreign-key migration (`_ensure_foreign_keys`):** On startup, `initialize()` inspects `PRAGMA foreign_key_list(consents)` and `PRAGMA foreign_key_list(chunks)`. Legacy tables lacking foreign keys are transactionally rebuilt to enforce `FOREIGN KEY (document_id) REFERENCES documents(id)` **only when zero orphan rows exist**. If orphan rows exist (as in the current local `backend/data/aristos.db` `consents` table), migration for that table is skipped with a warning rather than silently deleting user data or resetting the database.
- **Chunk identity column migration (`_ensure_chunks_embedding_identity_column`):** Idempotently adds nullable `embedding_identity TEXT` to existing `chunks` tables via `ALTER TABLE` without deleting legacy rows.
- **Legacy & incompatible-provider `ready` migration (`migrate_legacy_unindexed_documents`):** Idempotently transitions any `documents` row with `status = 'ready'` lacking `provider_consents` (`provider='gemini', granted=1`) or lacking `chunks` matching `gemini:gemini-embedding-2:1536` back to `awaiting_consent`, preserving original files, historical `consents`, and legacy `chunks` without automatically re-indexing or calling Gemini.
- **Interrupted embedding recovery (`recover_interrupted_embeddings`):** On startup, transitions any row left in `embedding` back to `failed` so eligible documents can be retried via `POST /documents/{document_id}/consent`. **Limitation:** This assumes a single backend process and must be reconsidered before multi-worker deployment.

## 3. Preserved input, tokenization, and chunking decisions

| Limit or default | MVP value | Handling |
|---|---|---|
| File formats | PDF, TXT, Markdown | Reject unsupported extensions (`400`) and invalid headers (`422`) |
| Upload bytes | 20 MiB maximum | Stream-enforced (`400`); never silently truncated |
| PDF pages | 300 maximum | Reject excess pages (`422`) |
| Extraction duration | 60 seconds per document | Periodic elapsed-time check between pages (best-effort, not hard kill) |
| Normalized text | 1 MiB UTF-8 or 100,000 `cl100k_base` tokens, whichever comes first | Reject (`422`) during upload and again before Gemini calls |
| Tokenizer & chunking | `tiktoken` `cl100k_base`; 700 tokens, 100-token overlap | Validates `max_tokens > 0`, `0 <= overlap < max_tokens`; `disallowed_special=()`; UTF-8 boundary-safe; well within Gemini's 8,192-token embedding limit |
| Page references | Structured PyMuPDF 1-based page numbers; `[]` for TXT/MD | Uses `ExtractedPage` metadata, never regex on `"Page X:"` text |
| Embedding model | `gemini-embedding-2` (`1536` dims) | Synchronous `embed_content`; `30s` per-request timeout (ms in `HttpOptions`), SDK retries disabled (`attempts=1`), `max_retries=2` (deadline-aware), batch size `16`, `120s` best-effort budget |

OCR remains out of scope; empty or image-only PDFs fail clearly with `422`.

## 4. Synchronous ingestion, consent, and Qdrant indexing decisions

- **No Gemini calls on upload:** `POST /documents/` stops at `awaiting_consent`.
- **Explicit provider-scoped consent API (`POST /documents/{document_id}/consent`):**
  - Document existence is verified first (`404` with zero orphan consent rows).
  - Prior OpenAI consent in `consents` does **not** grant permission for Google Gemini; legacy documents require explicit Gemini consent in `provider_consents`.
  - `{"granted": false}` never triggers embeddings and never overwrites previously granted consent (`400`).
  - `{"granted": true}` atomically claims `awaiting_consent`, `failed` (only when `resolve_storage_path` confirms the source file exists), or unindexed/legacy-provider `ready` documents via `claim_for_embedding(..., provider="gemini")`.
  - Concurrent consent requests for the same document cannot duplicate embedding work.
- **Gemini Embedding 2 formatting & non-aggregation (`gemini.py`):**
  - Document chunks are formatted as `title: {sanitized_title} | text: {chunk_text}` (path-stripped basename or `none`); user queries are formatted as `task: question answering | query: {question}`.
  - Never passes `task_type` in `EmbedContentConfig`, never mutates stored Qdrant payload `text`, and wraps each input in its own `types.Content` object so Gemini returns separate vectors rather than one aggregated vector.
  - Rejects truncated responses, count mismatches, wrong dimensions, non-finite/boolean/non-numeric elements, and zero-norm vectors.
  - Handles `429` / `RESOURCE_EXHAUSTED` gracefully without retrying exhausted daily quotas.
- **Qdrant collection & point lifecycle (`qdrant_ops.py`):**
  - Default collection `aristos_chunks_gemini_v2` uses `VectorParams(size=1536, distance=Distance.COSINE)`. Legacy `aristos_chunks` is preserved untouched and never queried by Gemini retrieval.
  - `ensure_collection()` validates Qdrant availability and existing collection schema **before** Gemini requests, handles 409/already-exists creation races safely, and never deletes or recreates existing collections automatically.
  - Deterministic point IDs use `uuid5(NAMESPACE_DNS, f"{document_id}_{chunk_index}")`.
  - Payloads persist `embedding_identity` (`gemini:gemini-embedding-2:1536`) alongside `document_id`, `chunk_id`, `chunk_index`, `original_filename`, `page_refs`, and original `text`.
  - On retry or re-indexing, after replacement embeddings succeed, `delete_document_points()` removes prior points matching `document_id` in `aristos_chunks_gemini_v2` before `upsert_points()` writes replacement points (`wait=True`).

## 5. Semantic retrieval (implemented Day 4) and planned answering

**Implemented semantic retrieval (`POST /retrieval/search`):**
- **Configuration defaults (`app/core/config.py`, `app/retrieval/schemas.py`):** `retrieval_default_top_k = 5`, `retrieval_min_top_k = 1`, `retrieval_max_top_k = 10` (strict integer validation rejecting booleans/floats), `retrieval_max_question_length = 2000` (trimmed surrounding whitespace, Unicode preserved), synchronous execution, and descending raw Cosine similarity scores (no arbitrary similarity cutoffs or fabricated confidence percentages).
- **External query embedding:** Reuses `app/integrations/gemini.py` (`embed_query` -> `_embed_formatted_inputs` with `gemini-embedding-2`, `1536` dims, `30s` timeout, `120s` budget). Submitting a question invokes the external Gemini Developer API when `GEMINI_API_KEY` is configured and eligible Gemini-indexed documents exist; empty eligible sets short-circuit to HTTP `200` empty results without calling Gemini. Never logs questions, vectors, document text, or API keys.
- **Read-only Qdrant search & pre-`top_k` eligibility filtering:** Uses `qdrant-client` `query_points(..., with_payload=True, with_vectors=False)` filtered by `document_id` (`MatchAny`), `embedding_identity` (`MatchValue`), and authoritative SQLite `chunks.id` (`HasIdCondition`) so unconsented, `processing`, `awaiting_consent`, `embedding`, `failed`, legacy OpenAI, unknown-identity, orphaned, or stale points cannot displace eligible lower-scoring results—even if dimensions match (`1536`). Re-verifies SQLite eligibility and payload consistency right before returning results. Missing collections succeed with empty `200` when no indexed docs exist, and fail with `502` when SQLite indicates indexed docs exist.

**Planned answering, citations, and abstention (Day 5+):**
Reranking is excluded. The answer flow will use retrieved passages as untrusted evidence for the configured Gemini LLM (no model tools or actions), validate generated citation IDs against retrieved passages using server-side metadata, and return a clear abstention when evidence is insufficient. Use ordinary JSON request/response behavior; SSE streaming is excluded. Conversation history is not required for the MVP unless added through a later scope decision.

A specific Gemini chat-model identifier and context/output/token/cost budgets remain to be selected when implementing Day 5 answer generation.

## 6. Security, configuration, verification, and known limitations

- Validate request schemas, file type and size, filenames, PDF pages, extracted text, token counts, and question input. Do not trust client-supplied MIME types or file paths.
- Use Pydantic Settings (`ARISTOS_*`) for non-secret configuration and read `GEMINI_API_KEY` from the backend environment at operation time. Never commit secrets, log document contents/vectors/keys, or send secrets to the frontend.
- Free-tier Gemini inputs may be used by Google to improve products; confidential, sensitive, personal, or proprietary documents must not be uploaded when using the free tier.
- **Current verification baseline (Day 4 Complete):**
  - Ruff (`app tests scripts`): `All checks passed!`
  - pytest: `138 passed, 1 skipped` (zero warnings; automated tests mock Gemini to conserve free-tier quota and do not touch `backend/data/aristos.db`)
  - Dependency lock (`uv lock --check`): Passed (`Resolved 57 packages`)
  - Hybrid retrieval smoke test (`backend/scripts/smoke_test_retrieval_hybrid.py`): PASSED
  - Live Gemini integration smoke test (`backend/scripts/smoke_test_gemini_live.py`): PASSED (real Gemini `gemini-embedding-2` 1536-dim document/query embeddings and real Docker Qdrant indexing/retrieval verified)
  - Pre-merge code review: Approved
- **Documented limitations:**
  1. Free-tier Gemini rate/daily quotas vary by project and inputs may be used by Google to improve products.
  2. Local `cl100k_base` token counts are estimates rather than exact Gemini token counts.
  3. Filtering Qdrant by authoritative SQLite point IDs (`HasIdCondition`) assumes a bounded single-user MVP corpus.
  4. Mock embeddings are used only in automated tests to conserve free-tier quota, never in production code.
  5. Startup recovery (`recover_interrupted_embeddings`) assumes a single backend process.
  6. Provider timeouts (`30s`) and embedding budget (`120s`) are best-effort, not hard OS/process cancellation.
  7. Existing `backend/data/aristos.db` `consents`-table foreign-key migration is blocked by a legacy orphan record, which is intentionally preserved without data deletion or database reset.
  8. `test_symlink_escape_detection` skips on Windows when OS symlink privileges (`WinError 1314`) are absent.
- **Optional future improvements (deferred from Day 4 review):**
  - Align `RetrievalSearchRequest` bounds dynamically with `Settings` if looser `top_k` or question-length overrides are ever needed.
  - Add an explicit Google Gemini external-provider notice to the `POST /documents/{document_id}/consent` OpenAPI docstring.

## 7. Explicitly superseded or excluded decisions

Older architecture/decision text described a team application with MongoDB/GridFS, Redis/ARQ, separate workers, managed authentication, workspaces, asynchronous jobs, SSE, and larger operational infrastructure, as well as the Day 3 OpenAI embedding provider. Those choices are superseded by the approved single-user Gemini MVP scope and must not be treated as active requirements.

Excluded from MVP: MongoDB, GridFS, Redis, ARQ, managed authentication, multi-workspace support, background workers, multi-provider routing/fallbacks, paid asynchronous Batch API, reranking, SSE streaming, microservices, Kubernetes, and advanced observability. Also out of scope: OCR, hybrid retrieval, answer caching, production deployment, and organization administration. Do not add dependencies or services for these features.

## 8. Seven-day implementation roadmap

1. **Day 1 — Foundation (Complete):** configure environment/secret handling; establish modular monolith boundaries, SQLite access, local storage paths, and Docker Compose for Qdrant.
2. **Day 2 — Upload and validation (Complete):** implement API schemas and metadata; validate PDF/TXT/Markdown, safe filenames, 20 MiB uploads, PDF pages, and persist source files.
3. **Day 3 — Ingestion (Complete):** extraction, 1 MiB / 100k token limits, `cl100k_base` page-aware chunking (700/100), explicit consent, Qdrant indexing, retry/crash recovery, and hybrid integration testing.
4. **Day 4 — Semantic retrieval & Gemini migration (Complete):** query validation (`<= 2,000` chars), `top_k` (`1–10`, default `5`), Google Gemini Developer API (`google-genai`, `gemini-embedding-2`, 1536 dims), asymmetric formatting, versioned `aristos_chunks_gemini_v2` collection (Cosine), provider-scoped consent/identity exclusion, read-only `POST /retrieval/search`, and live Docker Qdrant + Gemini verification.
5. **Day 5 — Grounded answers & frontend (Next milestone):** Gemini LLM answer generation, citation validation, basic abstention, and React screens for document upload/consent/list/delete and question/answer/citation display with loading and error states.
6. **Day 6 — Lifecycle and tests (Planned):** finish recoverable deletion endpoint and vector cleanup; add API and core pipeline tests for validation, failures, ingestion, citations, abstention, and deletion.
7. **Day 7 — Integration review (Planned):** exercise the complete local workflow (including live Gemini), fix MVP blockers, review secret/configuration handling, document limitations, and report actual completion evidence.

## 9. Remaining implementation decisions (Day 5+)

- Select a specific Gemini chat model and bounded context, output, and free-tier rate/token budgets before enabling Day 5 answer generation.
- Define concrete Day 5 question/answer response schemas, citation format, and abstention threshold policy.
- Define Day 6 deletion API status/retry contracts for partial Qdrant vs local-file cleanup failures.
- Decide whether to resolve the legacy orphan consent record in `backend/data/aristos.db` before enabling strict schema-level FKs on `consents`.
