# Aristos Community Edition v0.2.0 — Release Notes (Draft)

> **Status:** Release preparation on branch `feature/aristos-agent-skill` (pending PR review and merge into `main`).

## Highlights

1. **MIT License & Third-Party Notices:**
   - Added [LICENSE](../LICENSE) (`MIT License`, `Copyright (c) 2026 Krish Kumar Gupta`) for **Aristos Community Edition** (this public core repository).
   - Added [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) preserving upstream licenses and copyright attributions for all resolved backend dependencies.
   - The standalone Aristos web application and FastAPI RAG pipeline remain completely usable under MIT; the separate commercial Aristos Agent Skill is distributed independently and is not included in this repository.

2. **Permissive PDF Extraction Migration (`pymupdf` → `pypdf`):**
   - Replaced `pymupdf==1.28.2` (dual-licensed `AGPL-3.0` / Artifex Commercial) with `pypdf==7.4.2` (`BSD-3-Clause`) in [backend/pyproject.toml](../backend/pyproject.toml), [backend/uv.lock](../backend/uv.lock), and [extractor.py](../backend/app/ingestion/extractor.py).
   - Preserved `%PDF-` header validation, `300`-page limit, `1 MiB` normalized UTF-8 byte cap (checked incrementally per page), `100,000` `cl100k_base` token limit, `1`-based PDF page tracking, empty/image-only PDF rejection, and added explicit encrypted-PDF rejection (`ValueError` -> HTTP `422`).

3. **Opt-In Agent Mode & Role-Separated Localhost Authentication:**
   - Preserves existing unauthenticated standalone MVP defaults when `ARISTOS_AGENT_MODE=false` (default), keeping `/agent/*` and `/admin/approvals*` disabled (`403`).
   - When `ARISTOS_AGENT_MODE=true` ([auth.py](../backend/app/core/auth.py)):
     - Requires two distinct `>= 16`-character tokens (`ARISTOS_ADMIN_API_TOKEN` and `ARISTOS_AGENT_API_TOKEN`), failing closed with `503` if missing, short, or identical.
     - Restricts `ARISTOS_AGENT_API_TOKEN` exclusively to `POST /agent/ask`, blocking agent access (`403`) to `/documents/*`, `/retrieval/*`, `/chat/*`, and `/admin/approvals*`.
     - Rejects browser/proxy headers (`Origin`, `Referer`, `Sec-Fetch-*`, `X-Forwarded-*`, `X-Real-IP`, `Via`, `Forwarded`) on `/agent/*` and `/admin/*`, and blocks `/api/agent*` and `/api/admin*` in [vite.config.ts](../frontend/vite.config.ts).
     - Sanitizes `422` validation responses on `/agent/*` and `/admin/*` ([main.py](../backend/app/main.py)) so rejected input values are never echoed.

4. **Human-Controlled Scoped Approvals & Document Scope Enforcement:**
   - Added SQLite `agent_approvals` persistence ([database.py](../backend/app/storage/database.py)), admin API routes ([admin_approvals.py](../backend/app/api/routes/admin_approvals.py)), and local CLI helper ([manage_approvals.py](../backend/scripts/manage_approvals.py)).
   - Approvals bind server-generated `approval_id`, `operation="chat_ask"`, exact `bound_question`, explicit `allowed_document_ids`, granular egress flags, TTL (`1..3600s`, default `300s`), `revoked_at`, and bounded `max_uses` (default `1`) with atomic SQLite `BEGIN IMMEDIATE` consumption.
   - Document scope is enforced before retrieval, inside Qdrant `query_points` filters, during pre/post-generation SQLite revalidation, and in [agent.py](../backend/app/api/routes/agent.py).

5. **Fail-Closed Agent Output Egress Policy:**
   - Added [backend/app/policy/egress.py](../backend/app/policy/egress.py) separating Google Gemini processing consent from agent output sharing across four allowlisted levels: `no_document_output` (default denial), `answer_only`, `answer_with_metadata`, and `answer_with_excerpts`, while preserving authoritative citation validation and `insufficient_evidence` abstention.

## Known Limitations

- **Live External API Verification in Agent Mode:** All automated Phase 3–7 tests mock Gemini providers and use `:memory:` Qdrant / temporary SQLite stores; a live Gemini + Docker Qdrant smoke run in `ARISTOS_AGENT_MODE=true` remains pending explicit operator execution.
- **OS-Level Isolation Boundary:** Application-layer localhost authentication, SQLite approvals, and egress allowlists do not protect against an agent process running with unrestricted same-user OS filesystem or shell access to `backend/.env`, `backend/data/`, or environment secrets.
- **Single-Instance Mode Constraint:** Standalone (`agent_mode=false`) and Agent Mode (`agent_mode=true`) servers must never run concurrently over the same `backend/data/` directory or Qdrant collection.
- **PDF Extraction Timeout & Parsing Trade-offs:** `pypdf` checks `pdf_extraction_timeout_seconds` between pages rather than performing a hard OS thread kill inside a single slow page, and pure-Python `pypdf` extraction may differ in layout whitespace from C-backed MuPDF.
- **Manual Browser Verification:** Manual browser sign-off for responsive layouts and UI-driven deletion (noted in README) remains pending; external marketplace/Agensi skill publication is separate and not yet published.
