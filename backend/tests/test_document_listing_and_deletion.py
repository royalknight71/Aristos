from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from qdrant_client.models import UpdateStatus

from app.core.config import get_settings
from app.main import create_app
from app.storage.database import CONSENT_SCOPE_EMBEDDING_AND_GENERATION, SQLiteDatabase


class _InMemoryQdrantStub:
    def __init__(self, *, collections: set[str] | None = None) -> None:
        self.collections: set[str] = set(collections or set())
        self.points_by_collection: dict[str, dict[str, dict]] = {
            name: {} for name in self.collections
        }
        self.dropped_collections: list[str] = []
        self.recreated_collections: list[str] = []
        self.fail_on_delete_collection: str | None = None

    def close(self) -> None:
        pass

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def delete(self, *, collection_name: str, points_selector, wait: bool = True):
        assert wait is True
        if self.fail_on_delete_collection == collection_name:
            raise RuntimeError("Simulated Qdrant delete outage")

        doc_id = points_selector.filter.must[0].match.value
        store = self.points_by_collection.setdefault(collection_name, {})
        to_remove = [
            pid for pid, payload in store.items() if payload.get("document_id") == doc_id
        ]
        for pid in to_remove:
            del store[pid]
        return SimpleNamespace(status=UpdateStatus.COMPLETED)


@pytest.fixture
def isolated_env(tmp_path, monkeypatch):
    db_path = tmp_path / "test_phase6b.db"
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("ARISTOS_DATABASE_PATH", str(db_path))
    monkeypatch.setenv("ARISTOS_UPLOAD_DIR", str(upload_dir))
    get_settings.cache_clear()
    settings = get_settings()
    try:
        yield settings
    finally:
        get_settings.cache_clear()


@pytest.fixture
def qdrant_stub():
    return _InMemoryQdrantStub(collections={"aristos_chunks_gemini_v2"})


@pytest.fixture
def client(isolated_env, qdrant_stub, monkeypatch):
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _settings: qdrant_stub)
    app = create_app(isolated_env)
    with TestClient(app) as test_client:
        yield test_client


def _seed_document(
    db: SQLiteDatabase,
    settings,
    *,
    doc_id: str,
    filename: str,
    status: str,
    consent_granted: bool | None = None,
    consent_scope: str | None = None,
    chunk_count: int = 0,
    create_file: bool = True,
    qdrant_stub: _InMemoryQdrantStub | None = None,
    legacy_qdrant_points: bool = False,
) -> None:
    ext = "." + filename.rsplit(".", 1)[-1].lower()
    storage_key = f"{doc_id}{ext}"
    if create_file:
        (settings.upload_dir / storage_key).write_text(f"Content for {filename}", encoding="utf-8")

    db.insert_document(
        document_id=doc_id,
        original_filename=filename,
        storage_key=storage_key,
        status=status,
    )

    if consent_granted is not None:
        db.upsert_consent(
            doc_id,
            consent_granted,
            provider=settings.embedding_provider,
            consent_scope=consent_scope,
        )

    if chunk_count > 0:
        chunks = []
        for idx in range(chunk_count):
            point_id = f"{doc_id}_pt_{idx}"
            chunks.append(
                {
                    "id": point_id,
                    "chunk_index": idx,
                    "chunk_id": f"{doc_id}_c{idx}",
                    "page_refs": json.dumps([idx + 1] if ext == ".pdf" else []),
                    "embedding_identity": settings.embedding_identity,
                }
            )
            if qdrant_stub is not None:
                qdrant_stub.points_by_collection.setdefault(
                    settings.qdrant_collection, {}
                )[point_id] = {"document_id": doc_id, "chunk_index": idx}
        db.replace_chunks(doc_id, chunks, embedding_identity=settings.embedding_identity)

    if legacy_qdrant_points and qdrant_stub is not None:
        qdrant_stub.collections.add("aristos_chunks")
        qdrant_stub.points_by_collection.setdefault("aristos_chunks", {})[
            f"{doc_id}_legacy_0"
        ] = {"document_id": doc_id}


def test_list_documents_empty(client):
    resp = client.get("/documents/")
    assert resp.status_code == 200
    assert resp.json() == {"documents": []}


def test_list_documents_states_scopes_ordering_and_no_sensitive_fields(
    client, isolated_env, qdrant_stub
):
    db = client.app.state.database
    _seed_document(
        db,
        isolated_env,
        doc_id="doc-1-legacy",
        filename="legacy-notes.pdf",
        status="ready",
        consent_granted=True,
        consent_scope=None,
        chunk_count=2,
        qdrant_stub=qdrant_stub,
    )
    _seed_document(
        db,
        isolated_env,
        doc_id="doc-2-ready",
        filename="runbook.md",
        status="ready",
        consent_granted=True,
        consent_scope=CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
        chunk_count=3,
        qdrant_stub=qdrant_stub,
    )
    _seed_document(
        db,
        isolated_env,
        doc_id="doc-3-awaiting",
        filename="spec.txt",
        status="awaiting_consent",
    )
    _seed_document(
        db,
        isolated_env,
        doc_id="doc-4-failed",
        filename="broken.pdf",
        status="failed",
    )

    resp = client.get("/documents/")
    assert resp.status_code == 200
    body = resp.json()
    docs = body["documents"]

    # Deterministic reverse-chronological / rowid ordering
    assert [d["id"] for d in docs] == [
        "doc-4-failed",
        "doc-3-awaiting",
        "doc-2-ready",
        "doc-1-legacy",
    ]

    by_id = {d["id"]: d for d in docs}
    assert by_id["doc-1-legacy"]["requires_generation_consent"] is True
    assert by_id["doc-1-legacy"]["consent_scope"] is None
    assert by_id["doc-1-legacy"]["consent_granted_at"] is not None
    assert by_id["doc-1-legacy"]["chunk_count"] == 2
    assert by_id["doc-1-legacy"]["file_type"] == "pdf"

    assert by_id["doc-2-ready"]["requires_generation_consent"] is False
    assert by_id["doc-2-ready"]["consent_scope"] == CONSENT_SCOPE_EMBEDDING_AND_GENERATION
    assert by_id["doc-2-ready"]["chunk_count"] == 3
    assert by_id["doc-2-ready"]["file_type"] == "md"

    assert by_id["doc-3-awaiting"]["requires_generation_consent"] is False
    assert by_id["doc-3-awaiting"]["file_type"] == "txt"

    raw_text = json.dumps(body)
    assert "storage_key" not in raw_text
    assert str(isolated_env.upload_dir) not in raw_text
    assert "GEMINI_API_KEY" not in raw_text


def test_delete_unknown_document_returns_404(client):
    resp = client.delete("/documents/does-not-exist")
    assert resp.status_code == 404


def test_delete_rejects_active_processing_or_embedding(client, isolated_env):
    db = client.app.state.database
    _seed_document(
        db, isolated_env, doc_id="doc-proc", filename="proc.txt", status="processing"
    )
    _seed_document(
        db, isolated_env, doc_id="doc-emb", filename="emb.txt", status="embedding"
    )

    assert client.delete("/documents/doc-proc").status_code == 409
    assert client.delete("/documents/doc-emb").status_code == 409
    assert db.get_document("doc-proc")["status"] == "processing"
    assert db.get_document("doc-emb")["status"] == "embedding"


def test_delete_success_preserves_other_docs_legacy_orphans_and_collections(
    client, isolated_env, qdrant_stub
):
    db = client.app.state.database
    _seed_document(
        db,
        isolated_env,
        doc_id="doc-target",
        filename="target.pdf",
        status="ready",
        consent_granted=True,
        consent_scope=CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
        chunk_count=2,
        qdrant_stub=qdrant_stub,
        legacy_qdrant_points=True,
    )
    _seed_document(
        db,
        isolated_env,
        doc_id="doc-keep",
        filename="keep.md",
        status="ready",
        consent_granted=True,
        consent_scope=CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
        chunk_count=1,
        qdrant_stub=qdrant_stub,
        legacy_qdrant_points=True,
    )

    # Simulate historical orphan consent row (with FK temporarily disabled as in legacy DBs)
    conn = sqlite3.connect(isolated_env.database_path)
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.execute(
        "INSERT INTO consents (document_id, granted, granted_at) VALUES (?, 1, CURRENT_TIMESTAMP)",
        ("legacy-orphan-id",),
    )
    conn.execute(
        "INSERT INTO consents (document_id, granted, granted_at) VALUES (?, 1, CURRENT_TIMESTAMP)",
        ("doc-target",),
    )
    conn.commit()
    conn.close()

    resp = client.delete("/documents/doc-target")
    assert resp.status_code == 200
    assert resp.json() == {"id": "doc-target", "deleted": True}

    # Target removed everywhere
    assert db.get_document("doc-target") is None
    assert db.get_chunks("doc-target") == []
    assert not (isolated_env.upload_dir / "doc-target.pdf").exists()
    assert all(
        payload["document_id"] != "doc-target"
        for payload in qdrant_stub.points_by_collection["aristos_chunks_gemini_v2"].values()
    )
    assert all(
        payload["document_id"] != "doc-target"
        for payload in qdrant_stub.points_by_collection["aristos_chunks"].values()
    )

    # Other doc, collections, and legacy orphan preserved
    assert db.get_document("doc-keep") is not None
    assert (isolated_env.upload_dir / "doc-keep.md").is_file()
    assert "doc-keep_pt_0" in qdrant_stub.points_by_collection["aristos_chunks_gemini_v2"]
    assert "doc-keep_legacy_0" in qdrant_stub.points_by_collection["aristos_chunks"]
    assert qdrant_stub.collections == {"aristos_chunks_gemini_v2", "aristos_chunks"}

    conn = sqlite3.connect(isolated_env.database_path)
    orphan = conn.execute(
        "SELECT document_id FROM consents WHERE document_id = 'legacy-orphan-id'"
    ).fetchone()
    conn.close()
    assert orphan is not None


def test_delete_partial_qdrant_failure_blocks_retrieval_and_reindexing_until_retry(
    client, isolated_env, qdrant_stub
):
    db = client.app.state.database
    _seed_document(
        db,
        isolated_env,
        doc_id="doc-partial",
        filename="partial.txt",
        status="ready",
        consent_granted=True,
        consent_scope=CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
        chunk_count=2,
        qdrant_stub=qdrant_stub,
    )

    qdrant_stub.fail_on_delete_collection = isolated_env.qdrant_collection
    fail_resp = client.delete("/documents/doc-partial")
    assert fail_resp.status_code == 502

    # Metadata preserved for retry, but excluded from retrieval & re-indexing
    doc = db.get_document("doc-partial")
    assert doc is not None
    assert doc["status"] == "failed"
    assert db.is_deletion_pending("doc-partial") is True
    assert (
        db.get_eligible_indexed_chunks(
            expected_provider=isolated_env.embedding_provider,
            expected_embedding_identity=isolated_env.embedding_identity,
            required_consent_scope=CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
        )
        == {}
    )
    assert (
        db.claim_for_embedding(
            "doc-partial",
            "failed",
            provider=isolated_env.embedding_provider,
            consent_scope=CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
        )
        is False
    )
    assert client.post("/documents/doc-partial/consent", json={"granted": True}).status_code == 409
    chat_resp = client.post("/chat/ask", json={"question": "What does partial.txt say?"})
    assert chat_resp.status_code == 200
    assert chat_resp.json()["status"] == "insufficient_evidence"
    assert chat_resp.json()["citations"] == []

    listed = client.get("/documents/").json()["documents"]
    assert listed[0]["id"] == "doc-partial"
    assert listed[0]["deletion_pending"] is True
    assert listed[0]["requires_generation_consent"] is False

    # Retry succeeds once Qdrant recovers
    qdrant_stub.fail_on_delete_collection = None
    retry_resp = client.delete("/documents/doc-partial")
    assert retry_resp.status_code == 200
    assert db.get_document("doc-partial") is None
    assert not (isolated_env.upload_dir / "doc-partial.txt").exists()


def test_delete_succeeds_when_file_and_collection_absent(client, isolated_env, qdrant_stub):
    db = client.app.state.database
    qdrant_stub.collections.clear()
    _seed_document(
        db,
        isolated_env,
        doc_id="doc-missing-assets",
        filename="missing.md",
        status="awaiting_consent",
        create_file=False,
    )

    resp = client.delete("/documents/doc-missing-assets")
    assert resp.status_code == 200
    assert db.get_document("doc-missing-assets") is None


def test_delete_rejects_unsafe_storage_key_without_deleting_outside_upload_dir(
    client, isolated_env, tmp_path
):
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("do not delete", encoding="utf-8")

    conn = sqlite3.connect(isolated_env.database_path)
    conn.execute(
        "INSERT INTO documents (id, original_filename, storage_key, status) VALUES (?, ?, ?, ?)",
        ("doc-escape", "escape.txt", "../outside.txt", "failed"),
    )
    conn.commit()
    conn.close()

    resp = client.delete("/documents/doc-escape")
    assert resp.status_code == 409
    assert outside_file.is_file()


def test_delete_partial_file_failure_preserves_metadata_for_retry(
    client, isolated_env, qdrant_stub, monkeypatch
):
    db = client.app.state.database
    _seed_document(
        db,
        isolated_env,
        doc_id="doc-file-err",
        filename="locked.txt",
        status="ready",
        consent_granted=True,
        consent_scope=CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
        chunk_count=1,
        qdrant_stub=qdrant_stub,
    )

    def _fail_delete_file(*_args, **_kwargs):
        raise OSError("Simulated file lock")

    monkeypatch.setattr("app.api.routes.documents.delete_file", _fail_delete_file)
    fail_resp = client.delete("/documents/doc-file-err")
    assert fail_resp.status_code == 500
    assert db.get_document("doc-file-err") is not None
    assert db.is_deletion_pending("doc-file-err") is True

    monkeypatch.undo()
    retry_resp = client.delete("/documents/doc-file-err")
    assert retry_resp.status_code == 200
    assert db.get_document("doc-file-err") is None
    assert not (isolated_env.upload_dir / "doc-file-err.txt").exists()
