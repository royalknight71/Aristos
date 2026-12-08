# Aristos UI Screenshot Checklist

Manual screenshot capture guide for the Aristos web workspace (`http://127.0.0.1:5173`). Use only synthetic documents (for example, `evaluation/documents/`) and ensure no API keys, personal documents, or local filesystem paths appear in any capture.

| Expected Filename | Viewport | What to Capture |
| --- | --- | --- |
| `workspace-welcome.png` | Desktop (`1440×900`) | Initial workspace state showing the empty/ready document sidebar and welcome chat prompt. |
| `consent-dialog.png` | Desktop (`1440×900`) | Explicit Gemini consent modal/prompt for an `awaiting_consent` uploaded document before external indexing. |
| `grounded-answer.png` | Desktop (`1440×900`) | Answered question in chat displaying inline `[S1]`/`[S2]` citations and ready synthetic documents in the sidebar. |
| `source-citations.png` | Desktop (`1440×900`) | Expanded source citations panel showing `original_filename`, `page_refs`, `chunk_index`, and verbatim `excerpt`. |
| `insufficient-evidence.png` | Desktop (`1440×900`) | Out-of-corpus question returning the canonical `insufficient_evidence` abstention response with zero citations. |
| `mobile-workspace.png` | Mobile (`390×844`) | Responsive mobile layout showing the collapsed/drawer document controls and readable grounded Q&A view. |

## Capture Notes

1. Start Qdrant (`docker compose up -d qdrant`), the FastAPI backend (`uv run uvicorn app.main:app --reload`), and the Vite dev server (`npm run dev`).
2. Save all six PNG files directly in `docs/assets/` using the exact filenames above.
3. Do not commit screenshots containing real company data, personal files, or environment secrets.
