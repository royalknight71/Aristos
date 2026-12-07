# Aristos — Engineering Knowledge Copilot

Aristos is a single-user Engineering Knowledge Copilot. Its MVP lets one user upload PDF, TXT, and Markdown documents, grant explicit consent for external AI processing, ask questions, retrieve relevant passages, and receive grounded answers with backend-validated citations while abstaining when evidence is insufficient.

## MVP status

**Implemented (Days 1–6 Full-Stack MVP Integration & Automated Tests):**
- **Day 1 — Foundation:** FastAPI modular monolith, Pydantic Settings, SQLite metadata initialization, local storage path validation, Docker Compose for Qdrant (`v1.20.0`), and `GET /health` / `GET /health/qdrant`.
- **Day 2 — Upload and validation:** `POST /documents/` validating PDF, TXT, and Markdown files, 20 MiB upload limit, 300-page PDF limit, 60-second periodic extraction elapsed-time check, 1 MiB UTF-8 normalized text limit, safe local storage keys, and SQLite metadata persistence.
- **Day 3 — Synchronous ingestion & indexing:** `POST /documents/{document_id}/consent` enforcing explicit consent before external AI processing, `cl100k_base` tokenization (`700`-token chunks, `100`-token overlap, `100,000`-token document limit), structured PDF page references, synchronous embedding generation (`1536` dimensions), Qdrant collection validation and indexing with deterministic UUID5 point IDs, atomic status claiming, crash recovery, document-scoped vector cleanup on retry, and SQLite metadata/FK handling.
- **Day 4 — Semantic retrieval engine & Gemini migration:**
  - Migrated embeddings from OpenAI to the **Google Gemini Developer API** (`google-genai` SDK, stable `gemini-embedding-2`, `1536` dimensions) to provide a zero-cost free-tier setup for development and demonstration.
  - Added versioned Qdrant collection `aristos_chunks_gemini_v2` (preserving legacy `aristos_chunks` untouched) and explicit embedding identity `gemini:gemini-embedding-2:1536`.
  - Added provider-scoped consent (`provider_consents`) and chunk identity (`chunks.embedding_identity`) so legacy OpenAI-indexed documents are safely migrated to `awaiting_consent` and excluded from retrieval until explicitly re-consented for Gemini.
  - Added `POST /retrieval/search` with strict request validation (`question` `1–2,000` trimmed chars, Unicode preserved; `top_k` `1–10`, default `5`), read-only Qdrant schema validation, pre-`top_k` SQLite eligibility filtering, post-search payload/readiness re-verification, and descending raw Cosine similarity scores.
- **Day 5 — Grounded answer generation & validated citations (`POST /chat/ask`):**
  - Added `POST /chat/ask` reusing the Day 4 retrieval service (`retrieve_relevant_chunks`) directly with zero duplicated retrieval, query-embedding, or SQLite eligibility logic.
  - Extended `provider_consents` with an explicit `consent_scope` (`embedding_and_generation`) so historical Day 4 embedding-only consent is never silently broadened to Day 5 answer generation.
  - Added bounded evidence selection and prompt construction (`app/generation/prompts.py`) within a `6,000`-token `cl100k_base` budget (counting system instruction, question, JSON framing, and complete chunks without silent truncation).
  - Integrated Google Gemini Developer API structured JSON output (`gemini-3.5-flash-lite`, `temperature=0.1`, `max_output_tokens=1600`, `thinking_level=low`, `30s` request timeout, `60s` best-effort budget, at most `1` transient retry, external tools/search disabled).
  - Added strict Pydantic and backend citation validation (`app/generation/service.py`) resolving `document_id`, `chunk_id`, `chunk_index`, `original_filename`, `page_refs`, and original `excerpt` exclusively from authoritative metadata, with pre-generation and post-generation SQLite TOCTOU revalidation and backend-owned abstention (`insufficient_evidence`).
- **Day 6A, 6B & 6C — React UI, document listing/deletion APIs, UX refinement & frontend tests:**
  - Added `GET /documents/` returning deterministic, path-free persisted document metadata (`id`, `original_filename`, `file_type`, `status`, timestamps, `consent_scope`, `requires_generation_consent`, `chunk_count`, `deletion_pending`).
  - Added `DELETE /documents/{document_id}` using the `document_lifecycle` deletion marker (`claim_for_deletion`) to exclude documents from retrieval and re-indexing before cleaning Qdrant (`aristos_chunks_gemini_v2` and document-scoped legacy `aristos_chunks` if present), local storage, and SQLite records (`502`/`500` partial failures retain metadata for retry).
  - Built and refined the React 19 / TypeScript / Tailwind CSS v4 / Vite 8 workspace (`#171918` / `#111312` / `#212622` / `#BDE8CF`) wired via a native `fetch` client (`frontend/src/api/aristosApi.ts`) and Vite `/api` proxy (`frontend/vite.config.ts`). Confirmed deletion immediately invalidates any in-memory conversation and pending chat requests (including on `502` partial failure).
  - Added Vitest + React Testing Library regression coverage (`npm run test`, `npm run test:watch`).

**Planned / Pending:**
- Manual browser verification of responsive desktop/mobile layout and UI-driven document deletion.
- Day 7: Full MVP integration review.

## MVP technology

| Area | Technology |
|---|---|
| Web client | React, TypeScript, Vite, Tailwind CSS |
| API and application | Python 3.14, FastAPI, Pydantic |
| Metadata and document state | SQLite |
| Original files | Local file storage |
| Tokenization | `tiktoken` (`cl100k_base`) |
| PDF extraction | PyMuPDF |
| Vector retrieval | Qdrant (`aristos_chunks_gemini_v2`, Cosine, 1536 dims) |
| Embeddings and answer generation | Google Gemini Developer API (`google-genai`, `gemini-embedding-2`, `gemini-3.5-flash-lite`) |
| Local services | Docker Compose |

The backend is a modular monolith. Ingestion, retrieval, and answer generation run synchronously in the API process; the MVP has no background worker, Redis, or job broker. SQLite and local files keep a single-user local deployment simple to run, inspect, and back up. Qdrant holds derived vectors and can be rebuilt from retained source files. Synchronous `genai.Client` instances are created per embedding or generation operation using `GEMINI_API_KEY` and closed in `finally`. `GEMINI_API_KEY` is backend-only configuration and must never be committed, logged, or sent to the browser.

## Document lifecycle, consent, and privacy

Approved document status lifecycle:

`processing → awaiting_consent → embedding → ready` (with transitions to `failed` on errors and safe retry support for eligible documents).

1. **Upload (`POST /documents/`):** Validates file extension (`.pdf`, `.txt`, `.md`), stores the bytes under a UUID-derived local storage key, inserts SQLite metadata with status `processing`, extracts normalized text (preserving structured PyMuPDF 1-based page numbers for PDFs and `[]` for TXT/Markdown), enforces the 1 MiB UTF-8 and 100,000-token limits, and transitions status to `awaiting_consent`. **No content is sent to Google Gemini during upload.**
2. **Explicit Gemini consent & indexing (`POST /documents/{document_id}/consent`):**
   - Unknown document IDs return `404` without creating orphan consent rows.
   - `{"granted": false}` records declined Gemini consent (without overwriting previously granted consent) and returns `400` without calling Gemini.
   - `{"granted": true}` atomically claims eligible `awaiting_consent`, `failed` (when the original source file remains safely on disk), or unindexed/legacy-provider `ready` records into `embedding`, validates Qdrant collection availability/schema (`aristos_chunks_gemini_v2`, `1536` dimensions, `Cosine`) *before* making Gemini API calls, chunks with `700`/`100` defaults, formats each chunk as `title: {document_title} | text: {chunk_text}` (path-stripped filename or `none`), wraps each chunk in a separate `types.Content` object so Gemini does not aggregate inputs, generates `gemini-embedding-2` (`output_dimensionality=1536`) embeddings synchronously, removes any prior Qdrant points for that `document_id` in `aristos_chunks_gemini_v2`, upserts deterministic UUID5 points (`uuid5(NAMESPACE_DNS, f"{document_id}_{chunk_index}")`) with original chunk text and `embedding_identity`, persists chunk metadata in SQLite, and marks the document `ready`.
   - On failure during embedding or indexing, the document transitions to `failed` while retaining the original source file and granted consent so it can be retried safely.
3. **Semantic retrieval (`POST /retrieval/search`):**
   - Validates `question` and `top_k`, checks SQLite eligibility (`status='ready'`, granted Gemini consent, matching `embedding_identity`) before external calls, validates `aristos_chunks_gemini_v2` read-only, formats the query as `task: question answering | query: {question}`, embeds via Gemini when configured and eligible documents exist, filters Qdrant `query_points` by `document_id`, `embedding_identity`, and SQLite point IDs before `top_k` selection, re-verifies final eligibility and payload consistency against SQLite, and returns raw Cosine scores.
   - If zero eligible Gemini-indexed documents exist, returns HTTP `200` with empty results without calling Gemini.
4. **Grounded answer generation (`POST /chat/ask`):**
   - Reuses `retrieve_relevant_chunks(..., required_consent_scope="embedding_and_generation")` directly so only ready, compatibly indexed documents with explicit consent covering both embedding and answer generation are used. Historical Day 4 records lacking generation-inclusive consent are excluded until explicitly re-consented.
   - If no eligible evidence is retrieved (or zero complete chunks fit the `6,000`-token `cl100k_base` budget), returns HTTP `200` with `status="insufficient_evidence"` and a backend-owned abstention message without calling the generation model.
   - Revalidates selected evidence in SQLite immediately before calling Gemini (`gemini-3.5-flash-lite` structured JSON output), holds no SQLite transaction open during external provider calls, and revalidates **all supplied evidence** (including uncited chunks) immediately after generation. If any supplied source became ineligible during generation, the entire generated answer is discarded and the endpoint fails closed to `insufficient_evidence` with `citations=[]`.

> [!IMPORTANT]
> **Free-tier Gemini privacy notice:** After explicit user consent, extracted document chunks are sent to Google Gemini for both indexing and grounded answer generation, and submitted questions are sent to Google Gemini for query embedding and answer generation. Under Google's Gemini API free tier, inputs may be used to improve Google's products. Do **not** upload or submit confidential, sensitive, personal, or proprietary documents or questions when running on the free tier.

## Preserved processing defaults

- Accept PDF, TXT, and Markdown only; maximum upload size is 20 MiB.
- Maximum PDF length is 300 pages; periodic elapsed-time extraction limit is 60 seconds (checked between pages, not a hard process kill).
- Maximum normalized text is 1 MiB UTF-8 and 100,000 counted `cl100k_base` local input tokens per document, whichever comes first. Over-limit files are rejected rather than truncated.
- Default chunking uses `cl100k_base` with 700-token chunks and 100-token overlap (local tokenization estimates well below `gemini-embedding-2`'s 8,192-token input limit).
- Embedding model defaults to `gemini-embedding-2` (`1536` dimensions) on the standard synchronous Gemini Developer API (`batchEmbedContents` via separate `Content` items; no paid Batch API) with `30s` per-request timeouts, SDK internal retries disabled (`attempts=1`), deadline-aware retries (`max_retries=2`), batching (`16`), `120s` overall embedding budget, and fail-fast handling for exhausted daily quotas.
- Semantic retrieval defaults to `top_k=5` (bounds `1–10`), `2,000`-character maximum trimmed question length, Cosine distance on `aristos_chunks_gemini_v2`, descending raw similarity score ordering (no arbitrary similarity thresholds or fabricated confidence percentages), and strict read-only SQLite eligibility filtering.
- Grounded generation defaults to `gemini-3.5-flash-lite` (`ARISTOS_GENERATION_MODEL`), `6,000` local `cl100k_base` context tokens (`ARISTOS_GENERATION_MAX_CONTEXT_TOKENS`, conservatively counting system instruction + question + JSON framing + complete chunks), `1,600` max output tokens (`ARISTOS_GENERATION_MAX_OUTPUT_TOKENS`), `30s` per-request timeout (`ARISTOS_GENERATION_TIMEOUT_SECONDS`), `60s` best-effort budget (`ARISTOS_GENERATION_BUDGET_SECONDS`), at most `1` transient retry (`ARISTOS_GENERATION_MAX_RETRIES`), `temperature=0.1` (`ARISTOS_GENERATION_TEMPERATURE`), and `thinking_level=low` (`ARISTOS_GENERATION_THINKING_LEVEL`), with schema-constrained JSON output and all external tools/search disabled.

## API endpoints (implemented through Day 6B)

| Method & Path | Purpose | Request / Notes |
|---|---|---|
| `GET /health` | API liveness check | Returns `{"status": "ok"}` |
| `GET /health/qdrant` | Qdrant connectivity check | Returns `{"status": "ok"}` or `503` `{"status": "unavailable"}` |
| `GET /documents/` | List persisted documents | Returns `{"documents": [...]}` with lifecycle status, timestamps, consent scope, `requires_generation_consent`, `chunk_count`, and `deletion_pending` (never exposes paths or keys) |
| `POST /documents/` | Upload & validate document | `multipart/form-data` field `file`; returns `200` `{"id", "original_filename", "status": "awaiting_consent"}` |
| `POST /documents/{document_id}/consent` | Record Gemini consent (embedding + generation) & index synchronously | JSON `{"granted": true}` (or `false`); returns `200` `{"id", "original_filename", "status": "ready"}` on completion |
| `DELETE /documents/{document_id}` | Safely delete one document | Rejects active `processing`/`embedding` (`409`); marks `deletion_requested_at` & `failed` first, cleans Qdrant (`aristos_chunks_gemini_v2` & legacy `aristos_chunks` if present), deletes local file, then deletes SQLite rows (`502`/`500` retain metadata for retry) |
| `POST /retrieval/search` | Semantic evidence retrieval | JSON `{"question": "...", "top_k": 5}`; returns ranked eligible chunks with raw Cosine scores and `total_results` |
| `POST /chat/ask` | Grounded answer generation with validated citations | JSON `{"question": "...", "top_k": 5}`; returns `{"question", "status": "answered" \| "insufficient_evidence", "answer", "citations"}` (`422` validation, `429` quota/rate limit, `502` provider/citation failure, `504` timeout/budget) |

## Local development

### Qdrant (Docker Compose)

```powershell
docker compose up -d qdrant
```

### Backend

Set non-secret settings in `backend/.env` (see [backend/.env.example](backend/.env.example)) and provide `GEMINI_API_KEY` securely in the backend process environment only when running live embedding, retrieval, or answer-generation operations:

```powershell
cd backend
uv sync
$env:GEMINI_API_KEY = "<your-gemini-api-key>"  # Required for live consent/indexing, query embedding, and generation
uv run uvicorn app.main:app --reload
```

Do not commit `.env` files or API keys, and never expose `GEMINI_API_KEY` in frontend configuration or logs. The API runs at `http://127.0.0.1:8000`.

### Smoke tests

Reproducible smoke-test scripts are provided in `backend/scripts/`:

```powershell
cd backend
# 1. Hybrid retrieval smoke test (mocked Gemini embeddings + real SQLite & Docker Qdrant)
.\.venv\Scripts\python.exe scripts\smoke_test_retrieval_hybrid.py

# 2. Manual live Gemini embeddings smoke test (requires GEMINI_API_KEY and running Qdrant)
.\.venv\Scripts\python.exe scripts\smoke_test_gemini_live.py

# 3. Hybrid Day 5 RAG smoke test (mocked Gemini embeddings & generation + real SQLite & Docker Qdrant)
.\.venv\Scripts\python.exe scripts\smoke_test_rag_hybrid.py

# 4. Manual live Day 5 Gemini RAG smoke test (requires GEMINI_API_KEY and running Qdrant)
.\.venv\Scripts\python.exe scripts\smoke_test_rag_live.py
```

### Frontend

In development, Vite proxies `/api/*` requests to `VITE_DEV_PROXY_TARGET` (default `http://127.0.0.1:8000`) so the frontend works without broad CORS rules on FastAPI. See [frontend/.env.example](frontend/.env.example) for `VITE_API_BASE_URL` and `VITE_DEV_PROXY_TARGET` (never place `GEMINI_API_KEY` in `VITE_*` variables).

```powershell
cd frontend
npm ci
npm run dev
```

Frontend verification commands (Vitest + React Testing Library):

```powershell
cd frontend
npm run test
npm run test:watch
npm run typecheck
npm run build
```

Run the three terminals together (`docker compose up -d qdrant`, `backend` uvicorn on `:8000`, and `frontend` Vite on `:5173`) to use the full local application.

## Security and quality

The backend validates all uploads and boundaries, enforces upload/page/text/token limits, isolates storage paths to `upload_dir`, returns safe errors without leaking stack traces, secrets, or document contents, requires explicit provider-scoped consent before sending document content to Google Gemini, and isolates Gemini embeddings in `aristos_chunks_gemini_v2` away from legacy OpenAI collections (`aristos_chunks`).

## Verification and known limitations

**Verified results (Day 6 Complete — Mocked Backend & Frontend Regression Suites + Prior Live Q&A):**
- **Backend Ruff (`.\.venv\Scripts\python.exe -m ruff check app tests scripts`):** `All checks passed!`.
- **Backend pytest (`.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp=.\.pytest_tmp -v -rs`):** `202 passed, 1 skipped` (zero warnings; automated tests mock Gemini to conserve free-tier quota).
- **Dependency lock (`uv lock --check`):** Passed (`Resolved 57 packages`).
- **Frontend tests (`npm run test`):** `27 passed, 0 failed` (`vitest run` with mocked `fetch` and React Testing Library).
- **Frontend typecheck & build (`npm run typecheck`, `npm run build`):** Passed (`tsc --noEmit` and `vite build`).
- **Live & visual checks:** Live browser-based Gemini Q&A passed prior to the Phase 6C.1 UI refinement, and the refined mint-green UI was visually approved by the user; manual browser verification of responsive layouts and UI-driven deletion remains pending.

**Remaining limitations:**
1. **Free-tier Gemini quota & privacy constraints:** Gemini Developer API free-tier rate/daily limits vary by project, and free-tier inputs (document chunks, query embeddings, and questions/excerpts sent for generation) may be used by Google to improve products.
2. **Local `cl100k_base` token counting is an estimate**, not an exact Gemini tokenizer count (both `700`-token chunks and the `6,000`-token generation context budget retain conservative safety margin without sending unconsented text externally).
3. **Citation validation is structural, not semantic entailment:** Backend citation validation proves that cited source IDs (`S1`, `S2`, ...) belong to the supplied eligible evidence chunks and resolves authoritative metadata/excerpts from backend state, but does not mathematically prove every generated claim is entailed by that evidence.
4. **Prompt-injection mitigation is defense-in-depth, not absolute:** Separating `system_instruction` from JSON-serialized untrusted evidence data and disabling tools reduces injection risk, but does not guarantee absolute prompt-injection immunity.
5. **Bounded single-user retrieval & synchronous concurrency:** Filtering Qdrant by authoritative SQLite point IDs (`HasIdCondition`) fits the single-user MVP corpus, `recover_interrupted_embeddings` assumes a single backend process, and no SQLite transaction is held during external Gemini calls (pre/post SQLite revalidation assumes single-user MVP concurrency).
6. **Mock Gemini calls are used in automated tests**, never in production application code; live Gemini RAG behavior was verified via `smoke_test_rag_live.py` prior to the final P1/P3 backend corrections (post-correction behavior is covered by mocked regression tests).
7. **Provider timeouts (`30s`) and budgets (`120s` embedding / `60s` generation) are best-effort**, not hard OS/process cancellation.
8. **Existing development database `consents` foreign-key migration is blocked** by a pre-existing legacy orphan consent record, which is intentionally preserved without deleting user data or resetting the database.
9. **The Windows symlink test (`test_symlink_escape_detection`) skips** due to operating-system symlink privilege restrictions (`WinError 1314`).
10. **Concurrent deletion cleanup:** Simultaneous `DELETE /documents/{document_id}` calls for the same document both pass `claim_for_deletion()` because retries on `deletion_requested_at` are idempotent; external Qdrant (`wait=True`) and local file (`missing_ok=True`) cleanups are idempotent and accepted for this single-user MVP.
11. **Manual responsive & deletion browser verification pending:** Live browser-based Gemini Q&A passed prior to Phase 6C.1 UI refinement and the refined UI was visually approved, while manual browser verification of responsive layouts and UI-driven deletion remains pending.

**Optional future improvements:**
- Dynamically align request-schema `top_k` and question-length bounds with `Settings` if looser environment overrides are ever needed beyond the approved MVP limits (`1–10`, `2,000` chars).

## Seven-day MVP roadmap

1. **Day 1 — Foundation (Complete):** settings and secret handling, modular-monolith boundaries, SQLite access, local storage paths, and Docker Compose for Qdrant.
2. **Day 2 — Upload and validation (Complete):** document API/schema, PDF/TXT/Markdown validation, 20 MiB / 300-page / 1 MiB limits, and local source plus SQLite metadata persistence.
3. **Day 3 — Synchronous ingestion (Complete):** extraction, `cl100k_base` chunking (700/100, 100k token limit), explicit consent workflow, vector indexing, retry/crash recovery, and hybrid integration verification.
4. **Day 4 — Semantic retrieval & Gemini migration (Complete):** `POST /retrieval/search`, Google Gemini Developer API (`google-genai`, `gemini-embedding-2`, 1536 dims), asymmetric formatting, versioned `aristos_chunks_gemini_v2` collection (Cosine), provider-scoped consent and legacy OpenAI exclusion, and live Docker Qdrant + Gemini verification.
5. **Day 5 — Grounded answers (Backend Complete):** grounded Gemini LLM answers (`POST /chat/ask`, `gemini-3.5-flash-lite`), consent scope extension (`embedding_and_generation`), bounded context construction, structured output + backend citation validation, full supplied-evidence post-generation revalidation, fail-closed abstention, and hybrid + live RAG smoke verification (prior to final P1/P3 regression hardening).
6. **Day 6 — Frontend integration, lifecycle & tests (Complete):** React 19 / TypeScript / Tailwind CSS v4 / Vite 8 UI, `GET /documents/`, `DELETE /documents/{document_id}`, Vite `/api` proxy, grounded `/chat/ask` UI, refined mint-green UX, and Vitest + React Testing Library suite (`27 passed`).
7. **Day 7 — Integration and review (Planned):** end-to-end local workflow verification (including live Gemini), defect resolution, security/doc review, and known limitations.

## License

No `LICENSE` file is present, and a project license has not yet been selected.
