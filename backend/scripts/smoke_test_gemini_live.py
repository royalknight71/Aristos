"""Manual live Gemini Developer API + Docker Qdrant smoke test.

Requires:
- GEMINI_API_KEY configured in the current shell environment
- Docker Qdrant running at http://localhost:6333

Uses minimal synthetic engineering documents in temporary SQLite, temporary
upload directory, and a unique temporary Qdrant collection. Never exposes the
API key, full provider response bodies, or raw embedding vectors.

Run manually from backend/:
    .\\.venv\\Scripts\\python.exe scripts\\smoke_test_gemini_live.py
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
from app.main import create_app
from app.storage.database import SQLiteDatabase


def main() -> None:
    if not os.getenv("GEMINI_API_KEY", "").strip():
        raise SystemExit("GEMINI_API_KEY must be set in the environment before running.")

    collection_name = f"aristos_smoke_gemini_{uuid.uuid4().hex[:12]}"
    qdrant_url = os.getenv("ARISTOS_QDRANT_URL", "http://localhost:6333")
    qdrant_client = QdrantClient(url=qdrant_url)

    with tempfile.TemporaryDirectory(prefix="aristos_gemini_live_smoke_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        settings = Settings(
            _env_file=None,
            qdrant_url=qdrant_url,
            qdrant_collection=collection_name,
            database_path=tmp_path / "live_smoke.db",
            upload_dir=tmp_path / "uploads",
        )

        try:
            app = create_app(settings)
            with TestClient(app) as client:
                # 1. Upload documents without triggering Gemini calls
                saved_key = os.environ.pop("GEMINI_API_KEY")
                try:
                    doc_ready = client.post(
                        "/documents/",
                        files={
                            "file": (
                                "fastapi_notes.md",
                                (
                                    b"# FastAPI Concurrency\n\n"
                                    b"FastAPI uses ASGI and an async event loop to handle "
                                    b"concurrent I/O-bound HTTP requests efficiently."
                                ),
                                "text/markdown",
                            )
                        },
                    )
                    assert doc_ready.status_code == 200, doc_ready.text
                    assert doc_ready.json()["status"] == "awaiting_consent"

                    doc_other = client.post(
                        "/documents/",
                        files={
                            "file": (
                                "baking_notes.txt",
                                b"Sourdough bread requires flour, water, salt, and fermentation.",
                                "text/plain",
                            )
                        },
                    )
                    assert doc_other.status_code == 200, doc_other.text

                    doc_unconsented = client.post(
                        "/documents/",
                        files={
                            "file": (
                                "private_draft.txt",
                                b"Unconsented draft mentioning FastAPI event loop secrets.",
                                "text/plain",
                            )
                        },
                    )
                    assert doc_unconsented.status_code == 200, doc_unconsented.text
                finally:
                    os.environ["GEMINI_API_KEY"] = saved_key

                ready_id = doc_ready.json()["id"]
                other_id = doc_other.json()["id"]
                unconsented_id = doc_unconsented.json()["id"]

                # 2. Explicit consent indexes only the two consented documents
                c1 = client.post(f"/documents/{ready_id}/consent", json={"granted": True})
                assert c1.status_code == 200, c1.text
                assert c1.json()["status"] == "ready"

                c2 = client.post(f"/documents/{other_id}/consent", json={"granted": True})
                assert c2.status_code == 200, c2.text
                assert c2.json()["status"] == "ready"

                # 3. Verify 1536-dimensional Qdrant storage without printing raw vectors
                info = qdrant_client.get_collection(collection_name)
                assert info.config.params.vectors.size == 1536

                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{ready_id}_0"))
                stored_points = qdrant_client.retrieve(
                    collection_name=collection_name,
                    ids=[point_id],
                    with_payload=True,
                    with_vectors=True,
                )
                assert len(stored_points) == 1
                assert len(stored_points[0].vector) == 1536
                assert stored_points[0].payload["embedding_identity"] == settings.embedding_identity

                # 4. Run real Gemini query embedding + retrieval
                search_resp = client.post(
                    "/retrieval/search",
                    json={"question": "How does FastAPI handle concurrent HTTP requests?", "top_k": 2},
                )
                assert search_resp.status_code == 200, search_resp.text
                body = search_resp.json()
                assert body["total_results"] >= 1
                assert body["results"][0]["document_id"] == ready_id
                assert body["results"][0]["original_filename"] == "fastapi_notes.md"
                assert body["results"][0]["page_refs"] == []
                assert all(r["document_id"] != unconsented_id for r in body["results"])

                db = SQLiteDatabase(settings.database_path)
                assert db.get_document(unconsented_id)["status"] == "awaiting_consent"

            print(f"Live Gemini integration smoke test PASSED (collection={collection_name}).")
        finally:
            if qdrant_client.collection_exists(collection_name):
                qdrant_client.delete_collection(collection_name)
            qdrant_client.close()


if __name__ == "__main__":
    main()
