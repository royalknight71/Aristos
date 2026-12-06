"""Hybrid retrieval smoke test using mocked Gemini embeddings and real Docker Qdrant.

Uses temporary SQLite, temporary upload storage, and a unique temporary Qdrant
collection so the development database and production collections remain untouched.

Run from backend/:
    .\\.venv\\Scripts\\python.exe scripts\\smoke_test_retrieval_hybrid.py
"""

from __future__ import annotations

import sys
import tempfile
import uuid
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import Settings
from app.main import create_app
from app.storage.database import SQLiteDatabase


def main() -> None:
    collection_name = f"aristos_smoke_hybrid_{uuid.uuid4().hex[:12]}"
    qdrant_url = "http://localhost:6333"
    qdrant_client = QdrantClient(url=qdrant_url)

    with tempfile.TemporaryDirectory(prefix="aristos_hybrid_smoke_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        settings = Settings(
            _env_file=None,
            qdrant_url=qdrant_url,
            qdrant_collection=collection_name,
            database_path=tmp_path / "smoke.db",
            upload_dir=tmp_path / "uploads",
            embedding_dim=4,
            chunk_size_tokens=50,
            chunk_overlap_tokens=10,
        )

        # Deterministic synthetic embeddings (do not claim real Gemini semantic quality)
        vectors_by_marker = {
            "RANK_FIRST_DOC": [0.95, 0.3122499, 0.0, 0.0],
            "RANK_SECOND_DOC": [0.7, 0.7141428, 0.0, 0.0],
            "INELIGIBLE_HIGH": [1.0, 0.0, 0.0, 0.0],
        }

        def fake_embed_texts(
            texts: list[str],
            *,
            settings: Settings | None = None,
            title: str | None = None,
        ) -> list[list[float]]:
            out: list[list[float]] = []
            for text in texts:
                if "RANK_FIRST_DOC" in text:
                    out.append(vectors_by_marker["RANK_FIRST_DOC"])
                elif "RANK_SECOND_DOC" in text:
                    out.append(vectors_by_marker["RANK_SECOND_DOC"])
                else:
                    out.append([1.0, 0.0, 0.0, 0.0])
            return out

        def fake_embed_query(
            question: str,
            *,
            settings: Settings | None = None,
        ) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0]

        try:
            with (
                patch("app.api.routes.documents.embed_texts", side_effect=fake_embed_texts),
                patch("app.retrieval.service.embed_query", side_effect=fake_embed_query),
            ):
                app = create_app(settings)
                with TestClient(app) as client:
                    doc1 = client.post(
                        "/documents/",
                        files={
                            "file": (
                                "primary.txt",
                                b"RANK_FIRST_DOC architecture details",
                                "text/plain",
                            )
                        },
                    ).json()
                    doc2 = client.post(
                        "/documents/",
                        files={
                            "file": (
                                "secondary.md",
                                b"# Notes\nRANK_SECOND_DOC background",
                                "text/markdown",
                            )
                        },
                    ).json()
                    doc3 = client.post(
                        "/documents/",
                        files={
                            "file": (
                                "unconsented.txt",
                                b"INELIGIBLE_HIGH unconsented",
                                "text/plain",
                            )
                        },
                    ).json()

                    assert (
                        client.post(
                            f"/documents/{doc1['id']}/consent", json={"granted": True}
                        ).status_code
                        == 200
                    )
                    assert (
                        client.post(
                            f"/documents/{doc2['id']}/consent", json={"granted": True}
                        ).status_code
                        == 200
                    )

                    # Seed a higher-scoring point for awaiting_consent doc3 directly in Qdrant
                    qdrant_client.upsert(
                        collection_name=collection_name,
                        points=[
                            models.PointStruct(
                                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc3['id']}_0")),
                                vector=vectors_by_marker["INELIGIBLE_HIGH"],
                                payload={
                                    "document_id": doc3["id"],
                                    "chunk_id": f"{doc3['id']}_c0",
                                    "chunk_index": 0,
                                    "original_filename": "unconsented.txt",
                                    "page_refs": [],
                                    "text": "INELIGIBLE_HIGH unconsented",
                                    "embedding_identity": settings.embedding_identity,
                                },
                            )
                        ],
                        wait=True,
                    )

                    before_count = qdrant_client.count(collection_name, exact=True).count
                    db = SQLiteDatabase(settings.database_path)
                    before_statuses = {
                        d: db.get_document(d)["status"]
                        for d in (doc1["id"], doc2["id"], doc3["id"])
                    }

                    top1 = client.post(
                        "/retrieval/search",
                        json={"question": "What are the architecture details?", "top_k": 1},
                    )
                    assert top1.status_code == 200, top1.text
                    top1_body = top1.json()
                    assert top1_body["total_results"] == 1
                    assert top1_body["results"][0]["document_id"] == doc1["id"]
                    assert top1_body["results"][0]["original_filename"] == "primary.txt"
                    assert top1_body["results"][0]["page_refs"] == []
                    assert "RANK_FIRST_DOC" in top1_body["results"][0]["text"]

                    all_resp = client.post(
                        "/retrieval/search",
                        json={"question": "What are the architecture details?", "top_k": 5},
                    )
                    assert all_resp.status_code == 200, all_resp.text
                    all_body = all_resp.json()
                    assert [r["document_id"] for r in all_body["results"]] == [
                        doc1["id"],
                        doc2["id"],
                    ]
                    assert all(r["document_id"] != doc3["id"] for r in all_body["results"])

                    # Confirm retrieval remained strictly read-only
                    assert qdrant_client.count(collection_name, exact=True).count == before_count
                    for d, st in before_statuses.items():
                        assert db.get_document(d)["status"] == st

            print(f"Hybrid retrieval smoke test PASSED (collection={collection_name}).")
        finally:
            if qdrant_client.collection_exists(collection_name):
                qdrant_client.delete_collection(collection_name)
            qdrant_client.close()


if __name__ == "__main__":
    main()
