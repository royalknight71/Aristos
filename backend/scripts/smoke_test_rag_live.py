"""Manual live Gemini RAG smoke test (real embeddings + real generation + Docker Qdrant).

Requires:
- GEMINI_API_KEY configured in the current shell environment
- Docker Qdrant running at http://localhost:6333

Uses a small synthetic engineering corpus in temporary SQLite, temporary upload
directory, and a unique temporary Qdrant collection. Never modifies production
collections or exposes the API key or full raw provider responses.

Run manually from backend/:
    .\\.venv\\Scripts\\python.exe scripts\\smoke_test_rag_live.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import uuid
from pathlib import Path

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import Settings
from app.generation.schemas import INSUFFICIENT_EVIDENCE_ANSWER
from app.main import create_app


def main() -> None:
    if not os.getenv("GEMINI_API_KEY", "").strip():
        raise SystemExit("GEMINI_API_KEY must be set in the environment before running.")

    collection_name = f"aristos_smoke_rag_live_{uuid.uuid4().hex[:12]}"
    qdrant_url = os.getenv("ARISTOS_QDRANT_URL", "http://localhost:6333")
    qdrant_client = QdrantClient(url=qdrant_url)
    try:
        qdrant_client.get_collections()
    except Exception as exc:
        qdrant_client.close()
        raise SystemExit(
            f"Docker Qdrant is not reachable at {qdrant_url}. "
            "Start it first with: docker compose up -d qdrant"
        ) from exc

    with tempfile.TemporaryDirectory(prefix="aristos_rag_live_smoke_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        settings = Settings(
            _env_file=None,
            qdrant_url=qdrant_url,
            qdrant_collection=collection_name,
            database_path=tmp_path / "rag_live_smoke.db",
            upload_dir=tmp_path / "uploads",
        )

        try:
            app = create_app(settings)
            with TestClient(app) as client:
                # 1. Upload two small synthetic documents without calling Gemini
                saved_key = os.environ.pop("GEMINI_API_KEY")
                try:
                    doc_helios = client.post(
                        "/documents/",
                        files={
                            "file": (
                                "helios_architecture.md",
                                (
                                    b"# Helios Runtime Architecture\n\n"
                                    b"The Helios telemetry collector listens on TCP port 7429 "
                                    b"and persists local checkpoint metadata in SQLite using WAL mode."
                                ),
                                "text/markdown",
                            )
                        },
                    )
                    assert doc_helios.status_code == 200, doc_helios.text

                    doc_garden = client.post(
                        "/documents/",
                        files={
                            "file": (
                                "botany_notes.txt",
                                b"Basil plants thrive in warm sunlight with well-drained soil.",
                                "text/plain",
                            )
                        },
                    )
                    assert doc_garden.status_code == 200, doc_garden.text
                finally:
                    os.environ["GEMINI_API_KEY"] = saved_key

                helios_id = doc_helios.json()["id"]
                garden_id = doc_garden.json()["id"]

                # 2. Grant explicit Gemini consent (embedding + generation) and index
                c1 = client.post(f"/documents/{helios_id}/consent", json={"granted": True})
                assert c1.status_code == 200, c1.text
                assert c1.json()["status"] == "ready"

                c2 = client.post(f"/documents/{garden_id}/consent", json={"granted": True})
                assert c2.status_code == 200, c2.text
                assert c2.json()["status"] == "ready"

                # 3. Question clearly answered by distinctive synthetic fact
                answered_resp = client.post(
                    "/chat/ask",
                    json={
                        "question": "Which TCP port and SQLite mode does the Helios telemetry collector use?",
                        "top_k": 2,
                    },
                )
                assert answered_resp.status_code == 200, answered_resp.text
                answered_body = answered_resp.json()
                assert answered_body["status"] == "answered", answered_body
                answer_text = answered_body["answer"]
                assert "7429" in answer_text, answered_body
                assert "wal" in answer_text.lower(), answered_body
                citations = answered_body["citations"]
                assert len(citations) >= 1, answered_body
                assert any(f"[{cit['source_id']}]" in answer_text for cit in citations)
                assert any(
                    cit["document_id"] == helios_id
                    and cit["original_filename"] == "helios_architecture.md"
                    and cit["page_refs"] == []
                    and "7429" in cit["excerpt"]
                    for cit in citations
                ), citations

                # 4. Question clearly unrelated to the supplied synthetic corpus
                unanswered_resp = client.post(
                    "/chat/ask",
                    json={
                        "question": "What is the production Kubernetes ingress TLS cipher suite for Project Zephyr?",
                        "top_k": 2,
                    },
                )
                assert unanswered_resp.status_code == 200, unanswered_resp.text
                unanswered_body = unanswered_resp.json()
                assert unanswered_body["status"] == "insufficient_evidence", unanswered_body
                assert unanswered_body["answer"] == INSUFFICIENT_EVIDENCE_ANSWER
                assert unanswered_body["citations"] == []

            print(f"Live Gemini RAG smoke test PASSED (collection={collection_name}).")
        finally:
            if qdrant_client.collection_exists(collection_name):
                qdrant_client.delete_collection(collection_name)
            qdrant_client.close()


if __name__ == "__main__":
    main()
