# Aristos MVP Implementation Decisions

**Status:** Simplified single-user MVP scope approved; **Days 1–6 Full-Stack Integration, Refined UI, and Automated Backend/Frontend Test Suites complete; Day 7 integration review is the next milestone.** Day 7 remains planned.

## 1. Product and implementation status

Aristos is a single-user Engineering Knowledge Copilot. The MVP accepts PDF, TXT, and Markdown files, requires explicit consent before external AI processing, lets the user ask questions, retrieves relevant passages, and generates answers grounded in those passages with backend-validated citations while abstaining when evidence is insufficient.

**Implemented today (Days 1–5 Backend Grounded Answer Generation):**
- FastAPI modular monolith with `GET /health` and `GET /health/qdrant`, Pydantic Settings (`ARISTOS_*`), and lifespan-managed `QdrantClient` and `SQLiteDatabase`.
- `POST /documents/` upload validation, safe UUID-derived local file storage (`file_store.py`), `pypdf`/UTF-8 extraction (`extractor.py`, migrated from PyMuPDF in Phase 4 for BSD-3-Clause commercial licensing compatibility), normalized-byte (`1 MiB`) and local token (`100,000`) limit enforcement, and `processing → awaiting_consent` persistence.
- `POST /documents/{document_id}/consent` explicit provider-scoped consent workflow (`provider_consents` with `consent_scope='embedding_and_generation'`), `cl100k_base` UTF-8-safe chunking (`700` tokens, `100` overlap) with structured PDF `page_refs` (`[]` for TXT/MD), Google Gemini `gemini-embedding-2` (`1536` dims via `google-genai`, asymmetric task prefixes, separate `Content` objects, deadline-aware retries within `120s` budget), versioned Qdrant `aristos_chunks_gemini_v2` schema validation, document-scoped cleanup (`delete_document_points`), deterministic UUID5 point upserts (`wait=True`), atomic status claiming (`claim_for_embedding`), SQLite `chunks.embedding_identity` metadata persistence, crash recovery (`recover_interrupted_embeddings`), and legacy OpenAI/unindexed `ready` migration (`migrate_legacy_unindexed_documents`).
- `POST /retrieval/search` read-only semantic retrieval with question/bounds validation, Gemini query embedding (`task: question answering | query: {question}`), pre-`top_k` Qdrant filtering by `document_id`, `embedding_identity`, and SQLite point IDs, post-search eligibility/payload re-verification, and raw Cosine similarity scoring.
- `POST /chat/ask` grounded answer generation reusing `retrieve_relevant_chunks(..., required_consent_scope='embedding_and_generation')` directly, bounded `6,000`-token `cl100k_base` prompt construction (`app/generation/prompts.py`), synchronous Google Gemini Developer API structured JSON output (`gemini-3.5-flash-lite`, `temperature=0.1`, `max_output_tokens=1600`, `thinking_level=low`, `30s` timeout, `60s` budget, max `1` transient retry, tools/search disabled), strict Pydantic + citation-reference validation, pre/post SQLite revalidation of all supplied evidence (including uncited chunks), backend-owned citation resolution, and fail-closed `insufficient_evidence` abstention.

- `GET /documents/` deterministic, path-free document listing backed by `documents`, `document_lifecycle`, `provider_consents`, and `chunks` counts, exposing `requires_generation_consent` and `deletion_pending`.
- `DELETE /documents/{document_id}` safe deletion using `claim_for_deletion()` (`status='failed'` + `document_lifecycle.deletion_requested_at`) before document-scoped Qdrant cleanup (`aristos_chunks_gemini_v2` and legacy `aristos_chunks` if present), path-validated local file deletion, and SQLite record removal, retaining metadata for retry on `502`/`500` partial failures.
- React 19, TypeScript 5.9, Tailwind CSS v4, and Vite 8 frontend (`frontend/src/api/aristosApi.ts`, `/api` dev proxy in `frontend/vite.config.ts`) with refined warm mint-green UI, fail-closed conversation invalidation on confirmed deletion, and Vitest + React Testing Library test coverage (`npm run test`, `npm run test:watch`).

**Planned (Day 7):** Final end-to-end integration review and remaining manual browser verification of responsive layouts and UI-driven deletion.

## 2. Approved architecture and technology

Use one modular-monolith Python/FastAPI application with Pydantic validation and synchronous ingestion, retrieval, and answer generation. Keep a React, TypeScript, Vite, and Tailwind frontend. Run local infrastructure through Docker Compose (`qdrant/qdrant:v1.20.0`). Use SQLite for metadata and document lifecycle state, local file storage for originals, Qdrant for derived vector data, and Google Gemini Developer API (`google-genai`) for embeddings and answer generation (creating and closing synchronous `genai.Client` instances per embedding or generation operation).

| Area | Approved MVP decision | State |
|---|---|---|
| Product access | Single user; no managed authentication or workspace model | Implemented (no auth by design) |
| Frontend | React 19, TypeScript 5.9, Vite 8, Tailwind CSS v4 | Implemented (Days 6A–6C: `/api` proxy, refined UI, `27` Vitest tests) |
| Backend | Python 3.14, FastAPI, Pydantic; modular monolith | Implemented through Day 5 Grounded Generation |
| Ingestion | Synchronous within the API/application process | Implemented (Days 2–3, migrated to Gemini) |
| Metadata and lifecycle | SQLite (`documents`, `consents`, `provider_consents`, `chunks`) | Implemented (Days 1–5; `consent_scope` added) |
| Source documents | Local file storage under an application-controlled root | Implemented (Day 2) |
| Vector search | Qdrant (`aristos_chunks_gemini_v2`, 1536 dims, `Cosine`) | Indexing & retrieval implemented (Days 3–4) |
| Model calls | Google Gemini (`gemini-embedding-2`, `gemini-3.5-flash-lite`) | Embeddings & RAG live-verified prior to P1/P3 fix; post-fix mock-verified |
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
- `document_lifecycle` (Day 6B): `document_id TEXT PRIMARY KEY`, `created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP`, `deletion_requested_at TIMESTAMP`, `FOREIGN KEY (document_id) REFERENCES documents(id)`. Preserves the exact 4-column `documents` schema while supporting deterministic listing order and non-retrievable deletion-pending markers (`claim_for_deletion`).
- `consents` (preserved historical/legacy consent table): `document_id TEXT PRIMARY KEY`, `granted BOOLEAN NOT NULL`, `granted_at TIMESTAMP NOT NULL`, `FOREIGN KEY (document_id) REFERENCES documents(id)`.
- `provider_consents` (provider-scoped consent): `document_id TEXT NOT NULL`, `provider TEXT NOT NULL`, `granted BOOLEAN NOT NULL`, `granted_at TIMESTAMP NOT NULL`, `consent_scope TEXT`, `PRIMARY KEY (document_id, provider)`, `FOREIGN KEY (document_id) REFERENCES documents(id)`.
- `chunks`: `id TEXT PRIMARY KEY` (deterministic UUID5), `document_id TEXT NOT NULL`, `chunk_index INTEGER NOT NULL`, `chunk_id TEXT NOT NULL`, `page_refs TEXT` (JSON array of ints), `embedding_identity TEXT`, `FOREIGN KEY (document_id) REFERENCES documents(id)`.

Migration behavior:
- **Foreign-key migration (`_ensure_foreign_keys`):** On startup, `initialize()` inspects `PRAGMA foreign_key_list(consents)` and `PRAGMA foreign_key_list(chunks)`. Legacy tables lacking foreign keys are transactionally rebuilt to enforce `FOREIGN KEY (document_id) REFERENCES documents(id)` **only when zero orphan rows exist**. If orphan rows exist (as in the current local `backend/data/aristos.db` `consents` table), migration for that table is skipped with a warning rather than silently deleting user data or resetting the database.
- **Chunk identity column migration (`_ensure_chunks_embedding_identity_column`):** Idempotently adds nullable `embedding_identity TEXT` to existing `chunks` tables via `ALTER TABLE` without deleting legacy rows.
- **Consent scope column migration (`_ensure_provider_consents_scope_column`):** Idempotently adds nullable `consent_scope TEXT` to existing `provider_consents` tables via `ALTER TABLE`. Historical Day 4 rows retain `consent_scope = NULL` so prior embedding-only consent is never silently broadened to Day 5 answer generation.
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
| Page references | Structured `pypdf` 1-based page numbers (`[]` for TXT/MD) | Uses `ExtractedPage` metadata, never regex on `"Page X:"` text (migrated from PyMuPDF to `pypdf` in Phase 4) |
| Embedding model | `gemini-embedding-2` (`1536` dims) | Synchronous `embed_content`; `30s` per-request timeout (ms in `HttpOptions`), SDK retries disabled (`attempts=1`), `max_retries=2` (deadline-aware), batch size `16`, `120s` best-effort budget |

OCR remains out of scope; empty or image-only PDFs fail clearly with `422`.

## 4. Synchronous ingestion, consent, and Qdrant indexing decisions

- **No Gemini calls on upload:** `POST /documents/` stops at `awaiting_consent`.
- **Explicit provider-scoped consent API (`POST /documents/{document_id}/consent`):**
  - Document existence is verified first (`404` with zero orphan consent rows).
  - Prior OpenAI consent in `consents` does **not** grant permission for Google Gemini; legacy documents require explicit Gemini consent in `provider_consents`.
  - `{"granted": false}` never triggers embeddings and never overwrites previously granted consent (`400`).
  - `{"granted": true}` atomically claims `awaiting_consent`, `failed` (only when `resolve_storage_path` confirms the source file exists), or unindexed/legacy-provider `ready` documents via `claim_for_embedding(..., provider="gemini", consent_scope="embedding_and_generation")` (or upgrades already-indexed Day 4 `ready` documents via `upsert_consent` without re-embedding).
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

**Implemented grounded answer generation (`POST /chat/ask` — Day 5):**
- **Configuration defaults (`app/core/config.py`):** `generation_model = "gemini-3.5-flash-lite"`, `generation_max_context_tokens = 6000` (local `cl100k_base` estimate covering system instruction, serialized user question, JSON framing, and complete chunks), `generation_max_output_tokens = 1600`, `generation_timeout_seconds = 30.0`, `generation_budget_seconds = 60.0` (best-effort), `generation_max_retries = 1` (transient failures within remaining budget), `generation_temperature = 0.1`, `generation_thinking_level = "low"`.
- **Consent scope & retrieval reuse (`app/generation/service.py`):** Reuses `retrieve_relevant_chunks(..., required_consent_scope="embedding_and_generation")` directly without duplicating retrieval, query embedding, or database eligibility logic. Historical Day 4 records lacking `consent_scope='embedding_and_generation'` remain retrievable via `/retrieval/search` but are excluded from `/chat/ask` until explicitly re-consented via `POST /documents/{document_id}/consent`.
- **Prompt construction (`app/generation/prompts.py`):** Separates `system_instruction` from user data using `GenerateContentConfig.system_instruction`, strips path prefixes from filenames via `sanitize_document_title`, serializes question and evidence as JSON (`ensure_ascii=False`) so embedded delimiters cannot alter prompt framing, never truncates partial chunks, and disables all tools/search/code execution.
- **Structured generation & error handling (`app/integrations/gemini.py`, `app/generation/schemas.py`):** Enforces `response_mime_type="application/json"` and `response_json_schema=GENERATED_ANSWER_JSON_SCHEMA`, ignores model `thought=True` parts, validates `GeneratedAnswerPayload` (`extra="forbid"`), and rejects blocked, truncated (`MAX_TOKENS`), oversized, empty, malformed JSON, uncited, malformed inline-bracket (`[S1; S99]`, `[S1 S99]`), or unknown-citation responses with sanitized HTTP `502` (or `429` for rate/daily quota, `504` for timeout/budget). Creates and closes a synchronous `genai.Client` per operation.
- **Backend citation validation & TOCTOU safety:** Resolves `source_id` (`S1`, `S2`, ...), `document_id`, `chunk_id`, `chunk_index`, `original_filename`, `page_refs` (1-based PDF ints or `[]` for TXT/MD), and original `excerpt` exclusively from authoritative metadata for cited sources only; deduplicates citations; revalidates selected chunks immediately before calling Gemini and **all supplied chunks** (both cited and uncited) immediately before returning (holding no SQLite transaction open during external calls), discarding the entire generated answer and failing closed to `insufficient_evidence` if any supplied source became ineligible during generation.
- **Abstention policy:** Returns HTTP `200` with `status="insufficient_evidence"`, backend-owned `INSUFFICIENT_EVIDENCE_ANSWER`, and `citations=[]` when zero eligible evidence is retrieved, zero complete chunks fit the context budget, post-generation revalidation detects any ineligible supplied source, or Gemini returns `status="insufficient_evidence"` with `statements=[]`.

## 6. Security, configuration, verification, and known limitations

- Validate request schemas, file type and size, filenames, PDF pages, extracted text, token counts, and question input. Do not trust client-supplied MIME types or file paths.
- Use Pydantic Settings (`ARISTOS_*`) for non-secret configuration and read `GEMINI_API_KEY` from the backend environment at operation time. Never commit secrets, log document contents/vectors/keys, or send secrets to the frontend.
- Free-tier Gemini inputs (document chunks for embedding and generation, plus user questions) may be used by Google to improve products; confidential, sensitive, personal, or proprietary documents must not be uploaded when using the free tier.
- **Current verification baseline (Day 6 Complete — Mocked Backend & Frontend Regression Suites + Prior Live Q&A):**
  - Backend Ruff (`app tests scripts`): `All checks passed!`
  - Backend pytest: `202 passed, 1 skipped` (zero warnings; automated tests mock Gemini to conserve free-tier quota and do not touch `backend/data/aristos.db`)
  - Dependency lock (`uv lock --check`): Passed (`Resolved 57 packages`)
  - Frontend tests (`npm run test`): `27 passed, 0 failed` (Vitest + React Testing Library with mocked `fetch`)
  - Frontend typecheck & build (`npm run typecheck`, `npm run build`): Passed (`tsc --noEmit` and `vite build`)
  - Live & visual checks: Live browser-based Gemini Q&A passed prior to Phase 6C.1 UI refinement, and the refined mint-green UI was visually approved by the user; manual browser verification of responsive layouts and UI-driven deletion remains pending.
- **Documented limitations:**
  1. Free-tier Gemini rate/daily quotas vary by project and inputs (chunks, queries, and generation context) may be used by Google to improve products.
  2. Local `cl100k_base` token counts are estimates rather than exact Gemini token counts.
  3. Filtering Qdrant by authoritative SQLite point IDs (`HasIdCondition`) assumes a bounded single-user MVP corpus.
  4. Mock Gemini calls are used in automated tests to conserve free-tier quota, never in production code; live Day 5 RAG verification passed prior to the final P1/P3 corrections, and post-correction behavior is verified via mocked regression tests.
  5. Startup recovery (`recover_interrupted_embeddings`) assumes a single backend process, and pre/post SQLite revalidation assumes single-user MVP concurrency.
  6. Provider timeouts (`30s`) and budgets (`120s` embedding / `60s` generation) are best-effort, not hard OS/process cancellation.
  7. Citation-reference validation proves cited IDs exist in supplied evidence, not mathematical claim entailment; prompt isolation does not provide absolute prompt-injection immunity.
  8. Existing `backend/data/aristos.db` `consents`-table foreign-key migration is blocked by a legacy orphan record, which is intentionally preserved without data deletion or database reset.
  9. `test_symlink_escape_detection` skips on Windows when OS symlink privileges (`WinError 1314`) are absent.
  10. Concurrent `DELETE /documents/{document_id}` requests both pass `claim_for_deletion()` because retries on `deletion_requested_at` are idempotent; external Qdrant (`wait=True`) and local file (`missing_ok=True`) cleanups are idempotent and accepted for this single-user MVP.
  11. Manual browser verification of responsive desktop/mobile layouts and UI-driven document deletion remains pending (live browser-based Gemini Q&A passed prior to Phase 6C.1 UI refinement, and the refined UI was visually approved).
- **Optional future improvements:**
  - Align `RetrievalSearchRequest` bounds dynamically with `Settings` if looser `top_k` or question-length overrides are ever needed.

## 7. Explicitly superseded or excluded decisions

Older architecture/decision text described a team application with MongoDB/GridFS, Redis/ARQ, separate workers, managed authentication, workspaces, asynchronous jobs, SSE, and larger operational infrastructure, as well as the Day 3 OpenAI embedding provider. Those choices are superseded by the approved single-user Gemini MVP scope and must not be treated as active requirements.

Excluded from MVP: MongoDB, GridFS, Redis, ARQ, managed authentication, multi-workspace support, background workers, multi-provider routing/fallbacks, paid asynchronous Batch API, reranking, SSE streaming, microservices, Kubernetes, and advanced observability. Also out of scope: OCR, hybrid retrieval, answer caching, production deployment, and organization administration. Do not add dependencies or services for these features.

## 8. Seven-day implementation roadmap

1. **Day 1 — Foundation (Complete):** configure environment/secret handling; establish modular monolith boundaries, SQLite access, local storage paths, and Docker Compose for Qdrant.
2. **Day 2 — Upload and validation (Complete):** implement API schemas and metadata; validate PDF/TXT/Markdown, safe filenames, 20 MiB uploads, PDF pages, and persist source files.
3. **Day 3 — Ingestion (Complete):** extraction, 1 MiB / 100k token limits, `cl100k_base` page-aware chunking (700/100), explicit consent, Qdrant indexing, retry/crash recovery, and hybrid integration testing.
4. **Day 4 — Semantic retrieval & Gemini migration (Complete):** query validation (`<= 2,000` chars), `top_k` (`1–10`, default `5`), Google Gemini Developer API (`google-genai`, `gemini-embedding-2`, 1536 dims), asymmetric formatting, versioned `aristos_chunks_gemini_v2` collection (Cosine), provider-scoped consent/identity exclusion, read-only `POST /retrieval/search`, and live Docker Qdrant + Gemini verification.
5. **Day 5 — Grounded answers (Backend Complete):** Gemini LLM answer generation (`POST /chat/ask`, `gemini-3.5-flash-lite`), `embedding_and_generation` consent scope, bounded context selection, structured output + backend citation validation, full supplied-evidence post-generation revalidation, and fail-closed abstention (with prior hybrid and live RAG smoke passes plus post-correction mocked regression coverage).
6. **Day 6 — Frontend integration, lifecycle & tests (Complete):** React 19 / TypeScript / Tailwind CSS v4 / Vite 8 UI (disclosing Gemini embedding + generation consent, upload, document list/deletion, grounded `/chat/ask` & citation views, refined mint-green UX, fail-closed chat invalidation on confirmed deletion), `GET /documents/`, `DELETE /documents/{document_id}` with `document_lifecycle` safety and partial-failure retry, and automated backend (`202 passed`) + Vitest frontend (`27 passed`) test suites.
7. **Day 7 — Integration review (Next milestone):** exercise the complete local workflow (including live Gemini), complete remaining manual responsive/deletion browser checks, fix any MVP blockers, review secret/configuration handling, document limitations, and report actual completion evidence.

## 9. Remaining implementation decisions (Day 7)

- Complete manual browser verification of responsive desktop/mobile layouts and UI-driven deletion (including partial-failure retry).
- Decide whether to resolve the legacy orphan consent record in `backend/data/aristos.db` before enabling strict schema-level FKs on `consents`.
