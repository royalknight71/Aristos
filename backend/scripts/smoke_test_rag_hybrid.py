"""Hybrid grounded-answer RAG smoke test using mocked Gemini and real SQLite + Docker Qdrant.

Uses temporary SQLite, temporary upload storage, and a unique temporary Qdrant
collection so the development database and production collections remain untouched.

Run from backend/:
    .\\.venv\\Scripts\\python.exe scripts\\smoke_test_rag_hybrid.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import uuid
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.config import Settings
from app.generation.schemas import INSUFFICIENT_EVIDENCE_ANSWER
from app.main import create_app


def main() -> None:
    collection_name = f"aristos_smoke_rag_hybrid_{uuid.uuid4().hex[:12]}"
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

    with tempfile.TemporaryDirectory(prefix="aristos_rag_hybrid_smoke_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        settings = Settings(
            _env_file=None,
            qdrant_url=qdrant_url,
            qdrant_collection=collection_name,
            database_path=tmp_path / "rag_hybrid_smoke.db",
            upload_dir=tmp_path / "uploads",
            embedding_dim=4,
            chunk_size_tokens=60,
            chunk_overlap_tokens=10,
        )

        def fake_embed_texts(
            texts: list[str],
            *,
            settings: Settings | None = None,
            title: str | None = None,
        ) -> list[list[float]]:
            vectors: list[list[float]] = []
            for text in texts:
                if "PORT_7429" in text:
                    vectors.append([0.98, 0.198997, 0.0, 0.0])
                else:
                    vectors.append([0.2, 0.979796, 0.0, 0.0])
            return vectors

        def fake_embed_query(
            question: str,
            *,
            settings: Settings | None = None,
        ) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0]

        gen_mode = {"value": "valid"}
        gen_calls = 0

        def fake_generate_grounded_answer(**kwargs) -> str:
            nonlocal gen_calls
            gen_calls += 1
            if gen_mode["value"] == "fabricated":
                return json.dumps(
                    {
                        "status": "answered",
                        "statements": [
                            {
                                "text": "Fabricated source reference.",
                                "source_ids": ["S99"],
                            }
                        ],
                    }
                )
            if gen_mode["value"] == "insufficient":
                return json.dumps(
                    {
                        "status": "insufficient_evidence",
                        "statements": [],
                    }
                )
            return json.dumps(
                {
                    "status": "answered",
                    "statements": [
                        {
                            "text": "The service binds to port 7429 in local development.",
                            "source_ids": ["S1"],
                        }
                    ],
                }
            )

        try:
            with (
                patch("app.api.routes.documents.embed_texts", side_effect=fake_embed_texts),
                patch("app.retrieval.service.embed_query", side_effect=fake_embed_query),
                patch(
                    "app.generation.service.generate_grounded_answer",
                    side_effect=fake_generate_grounded_answer,
                ),
            ):
                app = create_app(settings)
                with TestClient(app) as client:
                    # 1. Verify insufficient_evidence without calling generation when no docs exist
                    empty_resp = client.post(
                        "/chat/ask",
                        json={"question": "What port does the service use?"},
                    )
                    assert empty_resp.status_code == 200, empty_resp.text
                    assert empty_resp.json()["status"] == "insufficient_evidence"
                    assert empty_resp.json()["answer"] == INSUFFICIENT_EVIDENCE_ANSWER
                    assert empty_resp.json()["citations"] == []
                    assert gen_calls == 0

                    # 2. Upload and grant explicit embedding + generation consent
                    up1 = client.post(
                        "/documents/",
                        files={
                            "file": (
                                "service_config.md",
                                b"# Config\nPORT_7429 is the local development bind port.",
                                "text/markdown",
                            )
                        },
                    )
                    assert up1.status_code == 200, up1.text
                    doc1_id = up1.json()["id"]

                    up2 = client.post(
                        "/documents/",
                        files={
                            "file": (
                                "other_notes.txt",
                                b"Unrelated notes about build tooling.",
                                "text/plain",
                            )
                        },
                    )
                    assert up2.status_code == 200, up2.text
                    doc2_id = up2.json()["id"]

                    assert (
                        client.post(
                            f"/documents/{doc1_id}/consent",
                            json={"granted": True},
                        ).status_code
                        == 200
                    )
                    assert (
                        client.post(
                            f"/documents/{doc2_id}/consent",
                            json={"granted": True},
                        ).status_code
                        == 200
                    )

                    # 3. Verify retrieval works directly
                    ret_resp = client.post(
                        "/retrieval/search",
                        json={"question": "What port does the service use?", "top_k": 2},
                    )
                    assert ret_resp.status_code == 200, ret_resp.text
                    assert ret_resp.json()["results"][0]["document_id"] == doc1_id

                    # 4. Verify grounded answer generation and backend-resolved citation metadata
                    gen_mode["value"] = "valid"
                    ask_resp = client.post(
                        "/chat/ask",
                        json={"question": "What port does the service use?", "top_k": 2},
                    )
                    assert ask_resp.status_code == 200, ask_resp.text
                    ask_body = ask_resp.json()
                    assert ask_body["status"] == "answered"
                    assert "[S1]" in ask_body["answer"]
                    assert len(ask_body["citations"]) == 1
                    cit = ask_body["citations"][0]
                    assert cit["source_id"] == "S1"
                    assert cit["document_id"] == doc1_id
                    assert cit["chunk_id"] == f"{doc1_id}_c0"
                    assert cit["chunk_index"] == 0
                    assert cit["original_filename"] == "service_config.md"
                    assert cit["page_refs"] == []
                    assert "PORT_7429" in cit["excerpt"]

                    # 5. Verify insufficient_evidence from model returns backend abstention
                    gen_mode["value"] = "insufficient"
                    insuff_resp = client.post(
                        "/chat/ask",
                        json={"question": "What is the admin password?"},
                    )
                    assert insuff_resp.status_code == 200, insuff_resp.text
                    assert insuff_resp.json()["status"] == "insufficient_evidence"
                    assert insuff_resp.json()["answer"] == INSUFFICIENT_EVIDENCE_ANSWER
                    assert insuff_resp.json()["citations"] == []

                    # 6. Verify fabricated citation IDs are rejected with HTTP 502
                    gen_mode["value"] = "fabricated"
                    bad_resp = client.post(
                        "/chat/ask",
                        json={"question": "What port does the service use?"},
                    )
                    assert bad_resp.status_code == 502, bad_resp.text

            print(f"Hybrid RAG smoke test PASSED (collection={collection_name}).")
        finally:
            if qdrant_client.collection_exists(collection_name):
                qdrant_client.delete_collection(collection_name)
            qdrant_client.close()


if __name__ == "__main__":
    main()
