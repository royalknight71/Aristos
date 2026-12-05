# Aristos — Engineering Knowledge Copilot

Aristos is a single-user Engineering Knowledge Copilot. Its MVP lets one user upload PDF, TXT, and Markdown documents, grant explicit consent for indexing, ask questions, retrieve relevant passages, and receive answers grounded in those passages with citations. It abstains when the available evidence is insufficient.

## MVP status

**Implemented (Days 1–3):**
- **Day 1 — Foundation:** FastAPI modular monolith, Pydantic Settings, SQLite metadata initialization, local storage path validation, Docker Compose for Qdrant (`v1.20.0`), and `GET /health` / `GET /health/qdrant`.
- **Day 2 — Upload and validation:** `POST /documents/` validating PDF, TXT, and Markdown files, 20 MiB upload limit, 300-page PDF limit, 60-second periodic extraction elapsed-time check, 1 MiB UTF-8 normalized text limit, safe local storage keys, and SQLite metadata persistence.
- **Day 3 — Synchronous ingestion & indexing:** `POST /documents/{document_id}/consent` enforcing explicit consent before external AI processing, `cl100k_base` tokenization (`700`-token chunks, `100`-token overlap, `100,000`-token document limit), structured PDF page references, OpenAI `text-embedding-3-small` (1536 dimensions), Qdrant `aristos_chunks` collection validation and indexing with deterministic UUID5 point IDs, atomic status claiming, crash recovery, document-scoped vector cleanup on retry, and SQLite metadata/FK handling. Hybrid integration testing (real SQLite + Qdrant with mocked OpenAI embeddings) is complete; **live OpenAI API verification is explicitly deferred** (see [Verification and known limitations](#verification-and-known-limitations)).

**Planned (Days 4–7, not yet implemented):**
- Question answering, vector retrieval, grounded LLM generation, citation validation, and abstention (Day 4).
- React frontend workflow (Day 5; currently only a minimal landing screen exists).
- End-to-end document deletion endpoint/lifecycle and full MVP integration review (Days 6–7).

## MVP technology

| Area | Technology |
|---|---|
| Web client | React, TypeScript, Vite, Tailwind CSS |
| API and application | Python 3.14, FastAPI, Pydantic |
| Metadata and document state | SQLite |
| Original files | Local file storage |
| Tokenization | `tiktoken` (`cl100k_base`) |
| PDF extraction | PyMuPDF |
| Vector retrieval | Qdrant |
| Embeddings and answer generation | OpenAI embeddings (`text-embedding-3-small`) and LLM (planned) |
| Local services | Docker Compose |

The backend is a modular monolith. Ingestion runs synchronously in the API process; the MVP has no background worker, Redis, or job broker. SQLite and local files keep a single-user local deployment simple to run, inspect, and back up. Qdrant holds derived vectors and can be rebuilt from retained source files. OpenAI credentials are backend-only configuration and must never be committed, logged, or sent to the browser.

## Document lifecycle and indexing flow (Days 2–3)

Approved document status lifecycle:

`processing → awaiting_consent → embedding → ready` (with transitions to `failed` on errors and safe retry support for eligible documents).

1. **Upload (`POST /documents/`):** Validates file extension (`.pdf`, `.txt`, `.md`), stores the bytes under a UUID-derived local storage key, inserts SQLite metadata with status `processing`, extracts normalized text (preserving structured PyMuPDF 1-based page numbers for PDFs and `[]` for TXT/Markdown), enforces the 1 MiB UTF-8 and 100,000-token limits, and transitions status to `awaiting_consent`. **No content is sent to OpenAI during upload.**
2. **Explicit consent & indexing (`POST /documents/{document_id}/consent`):**
   - Unknown document IDs return `404` without creating orphan consent rows.
   - `{"granted": false}` records declined consent (without overwriting previously granted consent) and returns `400` without calling OpenAI.
   - `{"granted": true}` atomically claims eligible `awaiting_consent`, `failed` (when the original source file remains safely on disk), or unindexed legacy Day 2 records into `embedding`, validates Qdrant collection availability/schema (`aristos_chunks`, 1536 dimensions, `Cosine`) *before* making paid API calls, chunks with `700`/`100` defaults, generates `text-embedding-3-small` embeddings, removes any prior Qdrant points for that `document_id`, upserts deterministic UUID5 points (`uuid5(NAMESPACE_DNS, f"{document_id}_{chunk_index}")`) with `wait=True`, persists chunk metadata in SQLite, and marks the document `ready`.
   - On failure during embedding or indexing, the document transitions to `failed` while retaining the original source file and granted consent so it can be retried safely.

Planned flows for question answering (Day 4) and document deletion (Day 6) are described in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Preserved processing defaults

- Accept PDF, TXT, and Markdown only; maximum upload size is 20 MiB.
- Maximum PDF length is 300 pages; periodic elapsed-time extraction limit is 60 seconds (checked between pages, not a hard process kill).
- Maximum normalized text is 1 MiB UTF-8 and 100,000 counted `cl100k_base` input tokens per document, whichever comes first. Over-limit files are rejected rather than truncated.
- Default chunking uses `cl100k_base` with 700-token chunks and 100-token overlap (configurable experimental defaults, not an optimality claim).
- Embedding model defaults to `text-embedding-3-small` (1536 dimensions) with bounded per-request timeouts (`30s`), deadline-aware retries (`max_retries=2`), batching (`64`), and a `120s` overall embedding budget.

## API endpoints (implemented through Day 3)

| Method & Path | Purpose | Request / Notes |
|---|---|---|
| `GET /health` | API liveness check | Returns `{"status": "ok"}` |
| `GET /health/qdrant` | Qdrant connectivity check | Returns `{"status": "ok"}` or `503` `{"status": "unavailable"}` |
| `POST /documents/` | Upload & validate document | `multipart/form-data` field `file`; returns `200` `{"id", "original_filename", "status": "awaiting_consent"}` |
| `POST /documents/{document_id}/consent` | Record consent & index synchronously | JSON `{"granted": true}` (or `false`); returns `200` `{"id", "original_filename", "status": "ready"}` on completion |

## Local development

### Qdrant (Docker Compose)

```powershell
docker compose up -d qdrant
```

### Backend

Set non-secret settings in `backend/.env` (see [backend/.env.example](backend/.env.example)) and provide `OPENAI_API_KEY` securely in the backend process environment only when running live embedding operations:

```powershell
cd backend
uv sync
$env:OPENAI_API_KEY = "<your-openai-api-key>"  # Only required at consent/embedding time
uv run uvicorn app.main:app --reload
```

Do not commit `.env` files or API keys, and never expose `OPENAI_API_KEY` in frontend configuration or logs. The API runs at `http://127.0.0.1:8000`.

### Frontend scaffold

```powershell
cd frontend
npm ci
npm run dev
```

## Security and quality

The backend validates all uploads and boundaries, enforces upload/page/text/token limits, isolates storage paths to `upload_dir`, returns safe errors without leaking stack traces, secrets, or document contents, and requires explicit user consent before sending document content to OpenAI. Retrieval (Day 4) and deletion (Day 6) remain planned and must enforce document readiness and recoverable cleanup.

## Verification and known limitations

**Verified results (Day 3):**
- **Ruff (`.\.venv\Scripts\python.exe -m ruff check app tests`):** `All checks passed!`
- **pytest (`.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --basetemp=.\.pytest_tmp -v -rs`):** `83 passed, 1 skipped` (zero warnings; mock OpenAI embeddings used in automated tests).
- **Dependency lock (`uv lock --check`):** Valid (`Resolved 51 packages`).
- **Live Docker Qdrant (`v1.20.0`) smoke test:** Passed (collection creation, 1536-dim Cosine vectors, upsert, retrieval, payload integrity, and duplicate-upsert protection verified).
- **Hybrid upload-to-ready integration test:** Passed using mocked OpenAI embeddings with real SQLite and Qdrant.

**Remaining limitations:**
1. **Live OpenAI API verification is deferred** because an `OPENAI_API_KEY` is not currently available for live execution.
2. **Mock embeddings are used only in tests**, never in production application code.
3. **Startup recovery (`recover_interrupted_embeddings`) assumes a single backend process** and must be reconsidered before multi-worker deployment.
4. **Provider timeouts and the 120-second embedding budget are best-effort**, not hard OS/process cancellation.
5. **Existing development database (`backend/data/aristos.db`) `consents` foreign-key migration is blocked** by a pre-existing legacy orphan consent row (`88912c57-2378-4d00-90ed-5d528ce087ca`); the row is intentionally preserved without deleting user data or resetting the database.
6. **Future retrieval (Day 4) must exclude documents that are not successfully indexed and ready** (requiring `status = 'ready'`, granted consent, and persisted chunk metadata).
7. **The Windows symlink test (`test_symlink_escape_detection`) skips** due to operating-system symlink privilege restrictions (`WinError 1314`).

## Seven-day MVP roadmap

1. **Day 1 — Foundation (Complete):** settings and secret handling, modular-monolith boundaries, SQLite access, local storage paths, and Docker Compose for Qdrant.
2. **Day 2 — Upload and validation (Complete):** document API/schema, PDF/TXT/Markdown validation, 20 MiB / 300-page / 1 MiB limits, safe filenames, and local source persistence.
3. **Day 3 — Synchronous ingestion (Complete; live OpenAI verification deferred):** extraction, `cl100k_base` chunking (700/100, 100k token limit), explicit consent workflow, OpenAI `text-embedding-3-small` integration, Qdrant `aristos_chunks` indexing, retry/crash recovery, and hybrid integration verification.
4. **Day 4 — Retrieval and answers (Planned):** question validation, vector retrieval (restricted to indexed `ready` documents), grounded LLM answers, citation validation, and abstention.
5. **Day 5 — User workflow (Planned):** React UI for upload, consent, document listing/deletion, question entry, answers, citations, loading, and error states.
6. **Day 6 — Lifecycle and tests (Planned):** deletion with vector/file cleanup and failure reporting; full lifecycle and retrieval/citation tests.
7. **Day 7 — Integration and review (Planned):** end-to-end local workflow verification (including live OpenAI), defect resolution, security/doc review, and known limitations.

## License

No `LICENSE` file is present, and a project license has not yet been selected.
