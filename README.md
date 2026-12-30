# Aristos — Engineering Knowledge Copilot

**Your knowledge, amplified.**

![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.128+-009688?logo=fastapi&logoColor=white)
![React 19](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![TypeScript](https://img.shields.io/badge/TypeScript-5.9-3178C6?logo=typescript&logoColor=white)
![Qdrant](https://img.shields.io/badge/Qdrant-v1.20.0-DC244C)
![Gemini](https://img.shields.io/badge/Google_Gemini-Developer_API-4285F4?logo=google&logoColor=white)
[![Agensi Marketplace](https://img.shields.io/badge/Agensi-Agent_Skill-0F766E)](https://www.agensi.io/skills/aristos-privacy-first-document-q-a)

Engineering teams store critical operational knowledge across scattered PDFs, Markdown runbooks, and text specifications. Generic LLM chats either hallucinate unverified claims or silently transmit local files to external providers. **Aristos** is a single-user, local-first Retrieval-Augmented Generation (RAG) workspace that validates and stores documents locally, requires explicit per-document consent before any external AI processing, retrieves eligible passages from Qdrant, and returns grounded answers with backend-validated citations—or abstains when evidence is insufficient.

> [!NOTE]
> Aristos is a **single-user local MVP workspace**, not a cloud-deployed or production-hardened multi-tenant service.

---

## Core Product Features

- **Local-First Document Ingestion:** Upload `.pdf`, `.txt`, and `.md` files (`<= 20 MiB`, `<= 300` PDF pages, `<= 1 MiB` UTF-8 / `100,000` `cl100k_base` tokens) with deterministic local storage and SQLite metadata tracking.
- **Explicit Consent Gate:** Documents remain in `awaiting_consent` with zero external API calls until the user explicitly grants `embedding_and_generation` consent.
- **Grounded Q&A with Backend-Validated Citations:** Structured Gemini JSON responses are verified against authoritative SQLite chunk metadata (`document_id`, `chunk_id`, `original_filename`, `page_refs`, `excerpt`), preventing fabricated source IDs.
- **Fail-Closed Abstention:** When no eligible evidence matches or post-generation revalidation detects a state change, Aristos returns `insufficient_evidence` with zero citations.
- **Safe Lifecycle Deletion:** Removing a document marks it ineligible in SQLite before cleaning Qdrant vectors, local files, and database rows, with idempotent retry support on partial failures.
- **Reproducible Evaluation Harness:** Includes an offline mock mode and a live Gemini + Qdrant evaluation runner ([evaluate_rag.py](backend/scripts/evaluate_rag.py)).

---

## Product Demonstration Workflow (60–90 Seconds)

Use the synthetic engineering documents in [evaluation/documents/](evaluation/documents/) (`architecture_gateway.md`, `deployment_runbook.md`, `database_ledger.txt`) so no confidential data is sent externally:

1. **Start the workspace** (`qdrant`, FastAPI backend on `:8000`, Vite frontend on `:5173`) and open `http://127.0.0.1:5173`.
2. **Upload** `architecture_gateway.md` and `database_ledger.txt`; verify both appear in the sidebar as `awaiting_consent`.
3. **Grant Consent** in the consent dialog for each document; watch status transition to `ready`.
4. **Ask a multi-document question:** *"Which PostgreSQL isolation level does the Aether Ledger use, and what per-tenant rate limit does the Edge Gateway enforce?"* Inspect the inline `[S1]`/`[S2]` citations and expandable source excerpts.
5. **Ask an out-of-corpus question:** *"What is the Redis Sentinel quorum size for the Aether session cache?"* Confirm Aristos abstains cleanly with `insufficient_evidence`.
6. **Delete** a document from the sidebar and verify its chunks are immediately excluded from subsequent queries.

Manual UI screenshot capture instructions are tracked in [docs/assets/README.md](docs/assets/README.md).

### UI Highlights

#### Knowledge Workspace

A welcoming engineering knowledge workspace with contextual question suggestions.

![Aristos workspace welcome view showing starter prompt cards](docs/assets/workspace-welcome.png)

#### Explicit AI Consent

Documents require explicit permission before external AI processing.

![Aristos explicit Gemini consent dialog showing free-tier privacy notice and approval controls](docs/assets/consent-dialog.png)

#### Grounded Answer Generation

Aristos retrieves relevant document passages and prepares an evidence-based response.

![Aristos answer generation loading state](docs/assets/answer-generation.png)

#### Grounded Answers with Citations

![Aristos grounded answer with inline S1 citation and expandable source item](docs/assets/grounded-answer.png)

#### Insufficient Evidence

![Aristos insufficient_evidence abstention response on an out-of-corpus Redis Sentinel query](docs/assets/insufficient-evidence.png)

---

## System Architecture

Aristos is structured as a modular FastAPI monolith paired with a React/TypeScript SPA, SQLite metadata store, local file store, Qdrant vector database, and the Google Gemini Developer API. Detailed design rationale is documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/IMPLEMENTATION_DECISIONS.md](docs/IMPLEMENTATION_DECISIONS.md).

```mermaid
flowchart LR
    UI["React 19 + Vite SPA (localhost:5173)"] -->|"/api proxy"| API["FastAPI Modular Monolith (localhost:8000)"]
    API -->|"Metadata & Consent State"| DB["SQLite (backend/data/aristos.db)"]
    API -->|"Validated Source Bytes"| FS["Local File Store (backend/data/uploads)"]
    API -->|"1536d Cosine Vectors"| Qdrant["Qdrant (aristos_chunks_gemini_v2)"]
    API -->|"Embeddings & Structured JSON"| Gemini["Google Gemini Developer API"]
```

---

## Document Ingestion & Consent Pipeline

No document text leaves the local machine during upload. External embedding calls occur only after explicit user consent (`granted: true`) and Qdrant schema validation.

```mermaid
flowchart TD
    Upload["POST /documents/"] --> Validate["Validate ext, 20 MiB, 300 PDF pages, 1 MiB / 100k tokens"]
    Validate -->|"Valid"| Await["SQLite status = awaiting_consent (No Gemini call)"]
    Validate -->|"Invalid"| Err422["HTTP 400 / 413 / 422"]
    Await -->|"POST /documents/{id}/consent (granted=false)"| Declined["Record declined consent -> HTTP 400"]
    Await -->|"POST /documents/{id}/consent (granted=true)"| Claim["Atomic claim: status = embedding"]
    Claim --> CheckQ["Validate Qdrant collection (1536d Cosine)"]
    CheckQ --> Embed["Chunk (700/100) + gemini-embedding-2"]
    Embed --> Upsert["Upsert UUID5 points to Qdrant + save SQLite chunks"]
    Upsert --> Ready["SQLite status = ready"]
    CheckQ -->|"Qdrant error"| Failed["status = failed (source & consent retained for retry)"]
    Embed -->|"Gemini 429/502/504"| Failed
```

---

## Grounded Question-Answering Pipeline

`POST /chat/ask` reuses `retrieve_relevant_chunks` directly with `required_consent_scope="embedding_and_generation"`, keeping retrieval, eligibility filtering, and citation resolution strictly backend-owned.

```mermaid
flowchart TD
    Ask["POST /chat/ask"] --> EligPre["SQLite eligibility check (ready + embedding_and_generation)"]
    EligPre -->|"0 eligible docs"| Abstain["HTTP 200: insufficient_evidence (citations = [])"]
    EligPre --> QSchema["Qdrant read-only collection check"]
    QSchema --> QEmbed["gemini-embedding-2 query vector"]
    QEmbed --> QSearch["Qdrant filtered query_points (top_k = 1..10)"]
    QSearch --> EligPost["SQLite final chunk eligibility check"]
    EligPost -->|"0 chunks"| Abstain
    EligPost --> Prompt["Build bounded prompt (<= 6,000 cl100k_base tokens)"]
    Prompt --> PreGen["Pre-generation SQLite revalidation"]
    PreGen --> Gen["gemini-3.5-flash-lite (JSON schema, temp 0.1)"]
    Gen --> CiteVal["Backend structural citation & tag validation"]
    CiteVal -->|"Model insufficient_evidence"| Abstain
    CiteVal --> PostGen["Post-generation SQLite revalidation (all supplied chunks)"]
    PostGen -->|"Any source ineligible"| Abstain
    PostGen -->|"All valid"| Answered["HTTP 200: answered + authoritative citations"]
    QSchema -->|"Qdrant failure"| OpErr["Operational Error: HTTP 422 / 429 / 502 / 504"]
    QEmbed -->|"Provider failure"| OpErr
    Gen -->|"Provider / schema failure"| OpErr
```

---

## Technology Stack & Engineering Decisions

| Layer | Technology | Rationale |
| --- | --- | --- |
| **Frontend** | React 19, TypeScript 5.9, Vite 8, Tailwind CSS v4 | Fast local SPA with `/api` dev proxy avoiding broad CORS rules. |
| **Backend API** | Python 3.14, FastAPI, Pydantic v2 | Synchronous modular monolith; no background worker or Redis required for single-user MVP. |
| **Metadata & State** | SQLite | Authoritative source of truth for lifecycle states, consent scopes, and chunk eligibility. |
| **Vector Store** | Qdrant (`v1.20.0`, `aristos_chunks_gemini_v2`) | Cosine similarity search over `1536`-dim vectors with `HasIdCondition` SQLite pre-filtering. |
| **AI Provider** | Google Gemini (`gemini-embedding-2`, `gemini-3.5-flash-lite`) | Asymmetric retrieval embeddings + schema-constrained JSON generation via `google-genai`. |
| **Extraction & Tokens** | `pypdf`, `tiktoken` (`cl100k_base`) | Local 1-based PDF page tracking (migrated from PyMuPDF to BSD-3-Clause `pypdf`) and conservative `700`/`100` chunking without external calls. |

---

## Quick Start (Windows PowerShell)

### Prerequisites
- Docker Desktop (for Qdrant)
- Python 3.14 with `uv`
- Node.js 24 (`frontend/.nvmrc`)
- A Google Gemini Developer API key (`GEMINI_API_KEY`) for live embedding and generation

### 1. Start Qdrant
```powershell
docker compose up -d qdrant
```

### 2. Start Backend API (`http://127.0.0.1:8000`)
Copy [backend/.env.example](backend/.env.example) to `backend/.env` if needed, keep `GEMINI_API_KEY` strictly inside the human-operated backend server environment (never in frontend `VITE_*` variables or external agent shells), and either pass `--env-file .env` so `uvicorn` loads `backend/.env` or export `$env:GEMINI_API_KEY` directly in that shell (`uvicorn` does not load `.env` automatically without `--env-file`):
```powershell
cd backend
uv sync
# Option A: Load GEMINI_API_KEY from backend/.env in the backend shell
uv run uvicorn app.main:app --env-file .env --reload

# Option B: Or set GEMINI_API_KEY explicitly in the backend shell before starting uvicorn
# $env:GEMINI_API_KEY = "<your-gemini-api-key>"
# uv run uvicorn app.main:app --reload
```

### 3. Start Frontend (`http://127.0.0.1:5173`)
```powershell
cd frontend
npm ci
npm run dev
```

---

## API Endpoint Reference

| Method & Path | Purpose | Notes |
| --- | --- | --- |
| `GET /health` | API liveness check | Returns `{"status": "ok"}`. |
| `GET /health/qdrant` | Qdrant connectivity check | Returns `{"status": "ok"}` or `503` `{"status": "unavailable"}`. |
| `GET /documents/` | List persisted documents | Returns status, consent scope, `chunk_count`, `deletion_pending` (no filesystem paths). |
| `POST /documents/` | Upload & validate document | `multipart/form-data` (`file`); returns `awaiting_consent` (`200`). |
| `POST /documents/{document_id}/consent` | Grant/decline Gemini consent & index | `{"granted": true\|false}`; indexes synchronously to `ready` (`200`) or declines (`400`). |
| `DELETE /documents/{document_id}` | Delete document across all stores | Rejects active `processing`/`embedding` (`409`); cleans Qdrant, local file, and SQLite. |
| `POST /retrieval/search` | Semantic chunk retrieval | `{"question": "...", "top_k": 5}`; returns ranked chunks with raw Cosine scores. |
| `POST /chat/ask` | Grounded Q&A with citations | Returns `answered` + `citations` or `insufficient_evidence`; operational errors return `422`/`429`/`502`/`504`. |
| `POST /admin/approvals` | Issue scoped Agent Mode approval | Opt-in `ARISTOS_AGENT_MODE=true` + `ARISTOS_ADMIN_API_TOKEN` only (`403` in standalone mode). |
| `GET /admin/approvals` | List Agent Mode approvals | Opt-in `ARISTOS_AGENT_MODE=true` + `ARISTOS_ADMIN_API_TOKEN` only. |
| `POST /admin/approvals/{approval_id}/revoke` | Revoke Agent Mode approval | Opt-in `ARISTOS_AGENT_MODE=true` + `ARISTOS_ADMIN_API_TOKEN` only. |
| `POST /agent/ask` | Scoped Agent Mode Q&A gateway | Opt-in `ARISTOS_AGENT_MODE=true` + `ARISTOS_AGENT_API_TOKEN` + valid `approval_id`; filtered via egress policy. |

---

## Live Evaluation Results

Live evaluation was executed once against `gemini-embedding-2` (1536d) and `gemini-3.5-flash-lite` using the 3-document, 12-question synthetic corpus (`top_k=5`, `27` estimated requests, `gemini_max_retries=0`, `generation_max_retries=0`).

Source: [evaluation/live_report_sanitized.json](evaluation/live_report_sanitized.json) | Methodology & denominators: [evaluation/README.md](evaluation/README.md)

| Metric | Live Result | Notes |
| --- | --- | --- |
| **Requests (Attempted / Succeeded / Failed)** | `12 / 11 / 1` (`0` skipped) | `q08` failed at generation with `HTTP 502` after retrieval succeeded. |
| **Hit Rate@5** | `100%` (`1.0`) | Answerable questions (`9/9`); retrieval scored independently of downstream generation. |
| **MRR@5** | `1.00` | Every answerable question ranked a relevant chunk at position `1`. |
| **Expected-Fact Correctness** | `77.78%` (`7/9`) | `q01` missed `"8443"`; `q08` failed with `HTTP 502`. |
| **Expected-Fact Recall** | `85.71%` (`18/21`) | Micro-averaged deterministic substring match across all expected facts. |
| **Structural Citation Validity** | `100%` (`8/8`) | Validated on `answered` responses; verifies tag/corpus integrity, not semantic entailment. |
| **Relevant-Source Citation Coverage** | `83.33%` (`10/12`) | Required sources cited across answerable questions. |
| **Abstention Accuracy** | `100%` (`3/3`) | All unanswerable questions returned `insufficient_evidence` with `citations=[]`. |
| **Request Error Rate** | `8.33%` (`1/12`) | Includes the `q08` `HTTP 502` generation failure. |
| **Latency (P50 / P95)** | `10.34 s` / `17.32 s` | `10341.389 ms` / `17319.557 ms` (`time.monotonic()`). |

**Evaluation Caveats:** Because the synthetic corpus has only 3 single-chunk documents evaluated at `top_k=5`, `Hit Rate@5` is weakly discriminative. Expected-fact matching uses deterministic substring checks (where single-digit tokens may false-positive) rather than an LLM judge, citation validation is structural rather than semantic entailment, and results reflect a single run with zero provider retries. Offline mock runs (`evaluate_rag.py --mode offline`) verify harness logic only and are never reported as AI quality.

---

## Automated Testing & Verification

- **Verified Full Regression Suite (277 passed, 1 skipped):** **250 backend tests passed** (`1` skipped on Windows due to OS symlink privileges in `test_symlink_escape_detection`, `WinError 1314`) and **27 frontend tests passed**, alongside passing `ruff check`, `uv lock --check`, `tsc --noEmit`, and `vite build`.
- **Pending Manual Checks:** Manual browser verification of responsive desktop/mobile layouts and UI-driven document deletion has not yet been completed, and live `ARISTOS_AGENT_MODE=true` Gemini Q&A remains separate from the mocked automated suite.

```powershell
# Backend unit & integration tests (mocked Gemini)
cd backend
.\.venv\Scripts\pytest.exe tests -v -p no:cacheprovider --basetemp=.\.pytest_tmp

# Evaluation harness unit tests & offline harness check
.\.venv\Scripts\pytest.exe tests/test_evaluate_rag.py -v --basetemp=.\.pytest_tmp
.\.venv\Scripts\python.exe scripts\evaluate_rag.py

# Lint & dependency lock
.\.venv\Scripts\ruff.exe check app tests scripts
uv lock --check

# Frontend tests, typecheck, and production build
cd ..\frontend
npm run test
npm run typecheck
npm run build
```

---

## Privacy & Security Considerations

- **Backend-Only Credentials:** `GEMINI_API_KEY` is read strictly at runtime by the backend process and must never be committed, logged, or placed in `frontend/` (`VITE_*`) environment variables.
- **Explicit Consent Boundary:** Uploaded documents remain local until `POST /documents/{id}/consent` receives `{"granted": true}`.
- **Provider Plan & Data Handling:** Under Google Gemini's free tier, submitted chunks, query embeddings, and questions may be used by Google to improve products. Do not upload confidential, personal, or proprietary files; verify your active Gemini API billing/plan settings before running live workloads.
- **Path & Error Isolation:** Uploaded files are stored under UUID-derived keys confined to `upload_dir`, API responses never expose local filesystem paths, and provider errors are sanitized.

---

## Repository Structure

```text
Aristos/
├── backend/
│   ├── app/
│   │   ├── api/routes/        # health, documents, retrieval, chat, admin_approvals, agent endpoints
│   │   ├── core/              # Pydantic settings, configuration & Agent Mode auth
│   │   ├── generation/        # bounded prompt builder, schemas, citation validation
│   │   ├── ingestion/         # pypdf/text extraction & cl100k_base chunking
│   │   ├── integrations/      # Google Gemini SDK & Qdrant client wrappers
│   │   ├── policy/            # fail-closed agent egress output policy
│   │   ├── retrieval/         # semantic search & SQLite eligibility checks
│   │   └── storage/           # SQLite database & local file store
│   ├── scripts/               # smoke tests, manage_approvals.py & evaluate_rag.py harness
│   ├── tests/                 # backend, security, policy & evaluation pytest suites
│   ├── .env.example
│   └── pyproject.toml
├── docs/
│   ├── assets/README.md       # manual screenshot capture checklist
│   ├── ARCHITECTURE.md
│   ├── IMPLEMENTATION_DECISIONS.md
│   └── RELEASE_NOTES_v0.2.0.md
├── evaluation/
│   ├── documents/             # 3 synthetic engineering documents
│   ├── questions.json         # 12-question evaluation dataset
│   ├── live_report_sanitized.json
│   └── README.md
├── frontend/
│   ├── src/                   # React 19 / TypeScript / Tailwind CSS v4 workspace
│   ├── package.json
│   └── vite.config.ts
├── docker-compose.yml
├── LICENSE
├── README.md
└── THIRD_PARTY_NOTICES.md
```

---

## Known Limitations & Future Improvements

- **Single-User Local Scope:** Synchronous request processing, single-process startup recovery, and SQLite/local file storage are designed for one local user, not horizontal scaling or multi-tenant deployment.
- **Approximate Local Tokenization:** `cl100k_base` estimates token budgets locally with conservative safety margins rather than calling an external tokenizer API.
- **Structural Citation Checking:** Citation validation guarantees source/chunk/excerpt integrity and tag resolution, not formal semantic entailment.
- **Pre-Existing Dev DB Legacy Record:** An existing local `backend/data/aristos.db` legacy orphan consent record blocks automatic `consents` foreign-key migration when present without resetting local user data.
- **Future Improvements:** Manual responsive/deletion browser sign-off (Phase 7C), dynamic alignment of schema bounds (`top_k`, question length) with `Settings`, and optional multi-run benchmark aggregation.

---

## Aristos Agent Skill

Aristos is also published on the Agensi marketplace as an optional commercial skill: **[Aristos — Privacy-First Document Q&A on Agensi](https://www.agensi.io/skills/aristos-privacy-first-document-q-a)**.

- **Free Aristos Community Edition (MIT License):** This public repository contains the complete, standalone local-first RAG workspace (React frontend, FastAPI backend, Qdrant retrieval, explicit per-document Gemini consent gate, citation validation, and opt-in Agent Mode API endpoints). It is free to install and use under the MIT License and requires no commercial package. External API usage may incur costs.
- **Optional Commercial Agent Skill (Agensi):** Sold and distributed separately on Agensi, the commercial skill provides a **bundled local setup** and agent workflow package for connecting compatible Agensi skill environments to your self-hosted Aristos backend. It supports **approval-controlled document Q&A** (human-issued scoped approvals via `/admin/approvals` and `/agent/ask`) and **grounded answers with citations** (or `insufficient_evidence` abstention); Agent Mode uses scoped credentials and does not bypass document consent or require sharing administrative credentials or Gemini API keys with the agent.

> [!NOTE]
> The commercial Aristos Agent Skill is **strictly optional** and is **not required** to install, run, or use Aristos Community Edition. Document uploads, Gemini processing consent, and Agent Mode approvals remain explicitly human-controlled.

---

## License

**Aristos Community Edition** (this public core repository, including the React workspace, FastAPI backend, opt-in Agent Mode backend endpoints, evaluation harness, and documentation) is licensed under the **MIT License** — see [LICENSE](LICENSE).

Third-party dependencies and assets retain their respective licenses as documented in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The **commercial Aristos Agent Skill** is maintained and distributed separately under its own commercial terms and is not included in this repository. All core Aristos Community Edition RAG functionality (document upload, explicit Gemini consent, semantic retrieval, grounded answer generation, and citation validation) remains independently usable directly through the local web workspace and FastAPI API.
