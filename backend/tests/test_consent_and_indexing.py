import json
import sqlite3
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pymupdf
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.main import create_app
from app.storage.database import SQLiteDatabase
from app.storage.file_store import resolve_storage_path


def _create_pdf(path, pages_text: list[str]) -> None:
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()


@pytest.fixture
def memory_qdrant() -> QdrantClient:
    client = QdrantClient(":memory:")
    try:
        yield client
    finally:
        client.close()


def _make_settings(tmp_path, **overrides) -> Settings:
    defaults = {
        "_env_file": None,
        "database_path": tmp_path / "aristos.db",
        "upload_dir": tmp_path / "uploads",
        "embedding_dim": 4,
        "chunk_size_tokens": 20,
        "chunk_overlap_tokens": 5,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def test_upload_returns_awaiting_consent_and_does_not_call_gemini(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    embed_called = False

    def fail_if_called(*args, **kwargs):
        nonlocal embed_called
        embed_called = True
        raise AssertionError("Gemini embed_texts must not be called on upload")

    monkeypatch.setattr("app.api.routes.documents.embed_texts", fail_if_called)

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post(
            "/documents/",
            files={"file": ("guide.txt", b"Hello Aristos", "text/plain")},
        )

    assert resp.status_code == 200
    assert resp.json()["status"] == "awaiting_consent"
    assert not embed_called


def test_upload_rejects_over_token_limit_before_consent(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path, max_normalized_text_tokens=10)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post(
            "/documents/",
            files={
                "file": (
                    "too_many_tokens.txt",
                    ("token " * 30).encode("utf-8"),
                    "text/plain",
                )
            },
        )

    assert resp.status_code == 422
    assert "token limit" in resp.json()["detail"].lower()


def test_unknown_document_consent_returns_404_with_no_orphan_record(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post(
            "/documents/nonexistent-doc-id/consent",
            json={"granted": True},
        )

    assert resp.status_code == 404
    with sqlite3.connect(settings.database_path) as conn:
        legacy_count = conn.execute("SELECT COUNT(*) FROM consents").fetchone()[0]
        provider_count = conn.execute("SELECT COUNT(*) FROM provider_consents").fetchone()[0]
    assert legacy_count == 0
    assert provider_count == 0


def test_false_consent_does_not_trigger_embedding(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    called = False

    def fail_embed(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("embed_texts must not be called when consent is False")

    monkeypatch.setattr("app.api.routes.documents.embed_texts", fail_embed)

    app = create_app(settings)
    with TestClient(app) as client:
        upload = client.post(
            "/documents/",
            files={"file": ("note.md", b"# Heading\n\nBody text", "text/markdown")},
        ).json()
        resp = client.post(
            f"/documents/{upload['id']}/consent",
            json={"granted": False},
        )

    assert resp.status_code == 400
    assert not called
    db = SQLiteDatabase(settings.database_path)
    assert db.get_consent(upload["id"], provider="gemini") is False
    assert db.get_document(upload["id"])["status"] == "awaiting_consent"


def test_consent_to_ready_end_to_end_and_duplicate_request(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    embed_calls: list[tuple[list[str], str | None]] = []

    def fake_embed(texts, *, settings=None, title=None):
        embed_calls.append((list(texts), title))
        return [[0.25, 0.5, 0.75, 1.0] for _ in texts]

    monkeypatch.setattr("app.api.routes.documents.embed_texts", fake_embed)

    pdf_path = tmp_path / "manual.pdf"
    _create_pdf(
        pdf_path,
        [
            " ".join([f"page1_{i}" for i in range(15)]),
            " ".join([f"page2_{i}" for i in range(15)]),
        ],
    )

    app = create_app(settings)
    with TestClient(app) as client:
        with open(pdf_path, "rb") as f:
            upload = client.post(
                "/documents/",
                files={"file": ("manual.pdf", f, "application/pdf")},
            ).json()
        doc_id = upload["id"]

        consent_resp = client.post(
            f"/documents/{doc_id}/consent",
            json={"granted": True},
        )
        assert consent_resp.status_code == 200
        assert consent_resp.json()["status"] == "ready"
        assert len(embed_calls) == 1

        # Verify Qdrant payload & deterministic UUID5 IDs
        expected_count = len(embed_calls[0][0])
        assert embed_calls[0][1] == "manual.pdf"
        assert memory_qdrant.count("aristos_chunks_gemini_v2", exact=True).count == expected_count
        first_point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}_0"))
        points = memory_qdrant.retrieve(
            "aristos_chunks_gemini_v2",
            ids=[first_point_id],
            with_payload=True,
        )
        assert len(points) == 1
        assert points[0].payload == {
            "document_id": doc_id,
            "chunk_id": f"{doc_id}_c0",
            "chunk_index": 0,
            "original_filename": "manual.pdf",
            "page_refs": [1],
            "text": embed_calls[0][0][0],
            "embedding_identity": settings.embedding_identity,
        }

        # Verify SQLite metadata & chunks
        db = SQLiteDatabase(settings.database_path)
        assert (
            db.is_document_indexed(
                doc_id,
                expected_provider="gemini",
                expected_embedding_identity=settings.embedding_identity,
            )
            is True
        )
        chunk_rows = db.get_chunks(doc_id)
        assert len(chunk_rows) == expected_count
        assert chunk_rows[0]["id"] == first_point_id
        assert json.loads(chunk_rows[0]["page_refs"]) == [1]
        assert chunk_rows[0]["embedding_identity"] == settings.embedding_identity

        # Duplicate consent request must not repeat embedding calls
        dup_resp = client.post(
            f"/documents/{doc_id}/consent",
            json={"granted": True},
        )
        assert dup_resp.status_code == 200
        assert dup_resp.json()["status"] == "ready"
        assert len(embed_calls) == 1

        # False consent request must not overwrite granted consent
        false_resp = client.post(
            f"/documents/{doc_id}/consent",
            json={"granted": False},
        )
        assert false_resp.status_code == 400
        assert db.get_consent(doc_id, provider="gemini") is True
        assert db.get_document(doc_id)["status"] == "ready"


def test_concurrent_consent_requests_do_not_duplicate_embedding(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    embed_lock = threading.Lock()
    embed_count = 0

    def slow_embed(texts, *, settings=None, title=None):
        nonlocal embed_count
        with embed_lock:
            embed_count += 1
        threading.Event().wait(0.1)
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]

    monkeypatch.setattr("app.api.routes.documents.embed_texts", slow_embed)

    app = create_app(settings)
    with TestClient(app) as client:
        doc_id = client.post(
            "/documents/",
            files={"file": ("concurrent.txt", b"Concurrent test content", "text/plain")},
        ).json()["id"]

        barrier = threading.Barrier(2)

        def send_consent():
            barrier.wait(timeout=5)
            return client.post(
                f"/documents/{doc_id}/consent",
                json={"granted": True},
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(send_consent)
            f2 = pool.submit(send_consent)
            r1 = f1.result(timeout=10)
            r2 = f2.result(timeout=10)

    assert r1.status_code == 200
    assert r2.status_code == 200
    assert {r1.json()["status"], r2.json()["status"]} <= {"embedding", "ready"}
    assert "ready" in {r1.json()["status"], r2.json()["status"]}
    assert embed_count == 1


def test_qdrant_collection_failure_skips_gemini_and_marks_failed(
    tmp_path,
    monkeypatch,
) -> None:
    settings = _make_settings(tmp_path)

    class FailingQdrantClient:
        def collection_exists(self, name: str) -> bool:
            raise OSError("Qdrant unreachable")

        def close(self) -> None:
            pass

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: FailingQdrantClient())

    embed_called = False

    def fail_if_called(*args, **kwargs):
        nonlocal embed_called
        embed_called = True
        raise AssertionError("Gemini must not be called when Qdrant check fails")

    monkeypatch.setattr("app.api.routes.documents.embed_texts", fail_if_called)

    app = create_app(settings)
    with TestClient(app) as client:
        doc_id = client.post(
            "/documents/",
            files={"file": ("doc.txt", b"Hello world", "text/plain")},
        ).json()["id"]
        resp = client.post(f"/documents/{doc_id}/consent", json={"granted": True})

    assert resp.status_code == 502
    assert not embed_called
    db = SQLiteDatabase(settings.database_path)
    assert db.get_document(doc_id)["status"] == "failed"
    assert resolve_storage_path(f"{doc_id}.txt", settings=settings).is_file()


def test_incompatible_qdrant_collection_fails_before_gemini(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path, embedding_dim=4)
    memory_qdrant.create_collection(
        collection_name="aristos_chunks_gemini_v2",
        vectors_config=models.VectorParams(size=99, distance=models.Distance.COSINE),
    )
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    embed_called = False

    def fail_if_called(*args, **kwargs):
        nonlocal embed_called
        embed_called = True
        return [[0.1, 0.2, 0.3, 0.4]]

    monkeypatch.setattr("app.api.routes.documents.embed_texts", fail_if_called)

    app = create_app(settings)
    with TestClient(app) as client:
        doc_id = client.post(
            "/documents/",
            files={"file": ("doc.txt", b"Hello world", "text/plain")},
        ).json()["id"]
        resp = client.post(f"/documents/{doc_id}/consent", json={"granted": True})

    assert resp.status_code == 502
    assert not embed_called
    assert SQLiteDatabase(settings.database_path).get_document(doc_id)["status"] == "failed"


def test_qdrant_upsert_failure_marks_failed_and_preserves_source(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.api.routes.documents.embed_texts",
        lambda texts, *, settings=None, title=None: [[0.1, 0.2, 0.3, 0.4] for _ in texts],
    )
    monkeypatch.setattr(
        memory_qdrant,
        "upsert",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("upsert failed")),
    )

    app = create_app(settings)
    with TestClient(app) as client:
        doc_id = client.post(
            "/documents/",
            files={"file": ("doc.txt", b"Hello world", "text/plain")},
        ).json()["id"]
        resp = client.post(f"/documents/{doc_id}/consent", json={"granted": True})

    assert resp.status_code == 502
    db = SQLiteDatabase(settings.database_path)
    assert db.get_document(doc_id)["status"] == "failed"
    assert db.get_chunks(doc_id) == []
    assert resolve_storage_path(f"{doc_id}.txt", settings=settings).is_file()


def test_gemini_failure_then_retry_succeeds_with_deterministic_point_ids(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    should_fail = True

    def flaky_embed(texts, *, settings=None, title=None):
        if should_fail:
            from fastapi import HTTPException

            raise HTTPException(status_code=502, detail="Provider failure")
        return [[0.5, 0.5, 0.5, 0.5] for _ in texts]

    monkeypatch.setattr("app.api.routes.documents.embed_texts", flaky_embed)

    app = create_app(settings)
    with TestClient(app) as client:
        doc_id = client.post(
            "/documents/",
            files={"file": ("retry.txt", b"Alpha beta gamma delta", "text/plain")},
        ).json()["id"]

        # First consent attempt fails in Gemini
        first = client.post(f"/documents/{doc_id}/consent", json={"granted": True})
        assert first.status_code == 502

        db = SQLiteDatabase(settings.database_path)
        assert db.get_document(doc_id)["status"] == "failed"
        assert db.get_consent(doc_id, provider="gemini") is True

        # False consent on failed document must not overwrite granted consent
        revocation = client.post(f"/documents/{doc_id}/consent", json={"granted": False})
        assert revocation.status_code == 400
        assert db.get_consent(doc_id, provider="gemini") is True

        # Retry succeeds once Gemini recovers
        should_fail = False
        retry = client.post(f"/documents/{doc_id}/consent", json={"granted": True})
        assert retry.status_code == 200
        assert retry.json()["status"] == "ready"
        assert (
            db.is_document_indexed(
                doc_id,
                expected_provider="gemini",
                expected_embedding_identity=settings.embedding_identity,
            )
            is True
        )

        expected_point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}_0"))
        assert memory_qdrant.count("aristos_chunks_gemini_v2", exact=True).count == 1
        assert (
            memory_qdrant.retrieve("aristos_chunks_gemini_v2", ids=[expected_point_id])[0].id
            == expected_point_id
        )


def test_failed_ingestion_without_stored_source_cannot_retry(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post(
            "/documents/",
            files={"file": ("empty.txt", b"", "text/plain")},
        )
        assert resp.status_code == 422

        with sqlite3.connect(settings.database_path) as conn:
            doc_id, status_val = conn.execute(
                "SELECT id, status FROM documents LIMIT 1"
            ).fetchone()
        assert status_val == "failed"

        retry = client.post(f"/documents/{doc_id}/consent", json={"granted": True})
        assert retry.status_code == 409
        assert SQLiteDatabase(settings.database_path).get_document(doc_id)["status"] == "failed"


def test_legacy_day2_ready_unindexed_document_requires_consent(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    legacy_id = "legacy-day2-doc"
    (settings.upload_dir / f"{legacy_id}.txt").write_text("Legacy Day 2 content", encoding="utf-8")

    db = SQLiteDatabase(settings.database_path)
    db.initialize()
    db.insert_document(
        document_id=legacy_id,
        original_filename="legacy.txt",
        storage_key=f"{legacy_id}.txt",
        status="ready",
    )
    assert db.is_document_indexed(legacy_id) is False

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.api.routes.documents.embed_texts",
        lambda texts, *, settings=None, title=None: [[0.2, 0.4, 0.6, 0.8] for _ in texts],
    )

    app = create_app(settings)
    with TestClient(app) as client:
        # Startup migration moved legacy unindexed ready -> awaiting_consent without deleting file/metadata
        migrated = db.get_document(legacy_id)
        assert migrated is not None
        assert migrated["status"] == "awaiting_consent"
        assert migrated["original_filename"] == "legacy.txt"
        assert (settings.upload_dir / f"{legacy_id}.txt").is_file()

        # False consent does not index
        declined = client.post(f"/documents/{legacy_id}/consent", json={"granted": False})
        assert declined.status_code == 400
        assert db.is_document_indexed(legacy_id) is False

        # Even if an unindexed row somehow had status='ready' while running, it must not be treated as indexed
        db.update_document_status(legacy_id, "ready")
        assert db.is_document_indexed(legacy_id) is False

        # Explicit consent indexes the legacy document
        consented = client.post(f"/documents/{legacy_id}/consent", json={"granted": True})
        assert consented.status_code == 200
        assert consented.json()["status"] == "ready"
        assert (
            db.is_document_indexed(
                legacy_id,
                expected_provider="gemini",
                expected_embedding_identity=settings.embedding_identity,
            )
            is True
        )
        assert memory_qdrant.count("aristos_chunks_gemini_v2", exact=True).count == 1


def test_startup_recovers_interrupted_embedding_and_allows_retry(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    doc_id = "interrupted-doc"
    source_path = settings.upload_dir / f"{doc_id}.txt"
    source_path.write_text("Interrupted embedding content.", encoding="utf-8")

    db = SQLiteDatabase(settings.database_path)
    db.initialize()
    db.insert_document(
        document_id=doc_id,
        original_filename="interrupted.txt",
        storage_key=f"{doc_id}.txt",
        status="embedding",
    )
    db.upsert_consent(doc_id, True, provider="gemini")

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.api.routes.documents.embed_texts",
        lambda texts, *, settings=None, title=None: [[0.1, 0.2, 0.3, 0.4] for _ in texts],
    )

    app = create_app(settings)
    with TestClient(app) as client:
        # Startup transitioned interrupted embedding -> failed while preserving consent and source file
        assert db.get_document(doc_id)["status"] == "failed"
        assert db.get_consent(doc_id, provider="gemini") is True
        assert source_path.is_file()
        # Repeated recovery is idempotent
        assert db.recover_interrupted_embeddings() == 0

        # Eligible document can now retry via the existing consent endpoint
        retry = client.post(f"/documents/{doc_id}/consent", json={"granted": True})
        assert retry.status_code == 200
        assert retry.json()["status"] == "ready"
        assert (
            db.is_document_indexed(
                doc_id,
                expected_provider="gemini",
                expected_embedding_identity=settings.embedding_identity,
            )
            is True
        )


def test_retry_with_fewer_chunks_removes_stale_vectors_and_preserves_other_docs(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    small_chunk_settings = _make_settings(
        tmp_path,
        chunk_size_tokens=6,
        chunk_overlap_tokens=1,
    )
    monkeypatch.setattr(memory_qdrant, "close", lambda: None)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.api.routes.documents.embed_texts",
        lambda texts, *, settings=None, title=None: [[0.3, 0.3, 0.3, 0.3] for _ in texts],
    )

    content = " ".join([f"token{i}" for i in range(20)]).encode("utf-8")
    app1 = create_app(small_chunk_settings)
    with TestClient(app1) as client1:
        doc_a = client1.post(
            "/documents/",
            files={"file": ("doc_a.txt", content, "text/plain")},
        ).json()["id"]
        doc_b = client1.post(
            "/documents/",
            files={"file": ("doc_b.txt", b"Other document content", "text/plain")},
        ).json()["id"]

        assert client1.post(f"/documents/{doc_a}/consent", json={"granted": True}).status_code == 200
        assert client1.post(f"/documents/{doc_b}/consent", json={"granted": True}).status_code == 200

    db = SQLiteDatabase(small_chunk_settings.database_path)
    initial_a_chunks = len(db.get_chunks(doc_a))
    initial_b_chunks = len(db.get_chunks(doc_b))
    assert initial_a_chunks > 1
    assert (
        memory_qdrant.count("aristos_chunks_gemini_v2", exact=True).count
        == initial_a_chunks + initial_b_chunks
    )

    # Simulate retry eligibility with larger chunk size producing fewer chunks for doc_a
    db.update_document_status(doc_a, "failed")
    large_chunk_settings = _make_settings(
        tmp_path,
        chunk_size_tokens=100,
        chunk_overlap_tokens=10,
    )
    app2 = create_app(large_chunk_settings)
    with TestClient(app2) as client2:
        retry = client2.post(f"/documents/{doc_a}/consent", json={"granted": True})
        assert retry.status_code == 200
        assert retry.json()["status"] == "ready"

    new_a_chunks = db.get_chunks(doc_a)
    assert len(new_a_chunks) == 1
    assert memory_qdrant.count("aristos_chunks_gemini_v2", exact=True).count == 1 + initial_b_chunks

    # Stale points for doc_a (index >= 1) are gone, and doc_b's points remain intact
    stale_point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_a}_1"))
    assert memory_qdrant.retrieve("aristos_chunks_gemini_v2", ids=[stale_point_id]) == []
    other_point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_b}_0"))
    assert len(memory_qdrant.retrieve("aristos_chunks_gemini_v2", ids=[other_point_id])) == 1


def test_qdrant_cleanup_failure_retains_file_and_allows_retry(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    embed_calls = 0

    def fake_embed(texts, *, settings=None, title=None):
        nonlocal embed_calls
        embed_calls += 1
        return [[0.4, 0.4, 0.4, 0.4] for _ in texts]

    monkeypatch.setattr("app.api.routes.documents.embed_texts", fake_embed)

    original_delete = memory_qdrant.delete
    fail_delete = True

    def flaky_delete(*args, **kwargs):
        if fail_delete:
            raise RuntimeError("Qdrant delete failed")
        return original_delete(*args, **kwargs)

    monkeypatch.setattr(memory_qdrant, "delete", flaky_delete)

    app = create_app(settings)
    with TestClient(app) as client:
        doc_id = client.post(
            "/documents/",
            files={"file": ("cleanup_fail.txt", b"Hello cleanup test", "text/plain")},
        ).json()["id"]

        first = client.post(f"/documents/{doc_id}/consent", json={"granted": True})
        assert first.status_code == 502
        # Replacement embeddings were generated before cleanup ran
        assert embed_calls == 1

        db = SQLiteDatabase(settings.database_path)
        assert db.get_document(doc_id)["status"] == "failed"
        assert resolve_storage_path(f"{doc_id}.txt", settings=settings).is_file()

        fail_delete = False
        retry = client.post(f"/documents/{doc_id}/consent", json={"granted": True})
        assert retry.status_code == 200
        assert retry.json()["status"] == "ready"
        assert db.is_document_indexed(doc_id) is True
        assert memory_qdrant.count("aristos_chunks_gemini_v2", exact=True).count == 1


def test_successful_retry_after_partial_indexing_failure(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.api.routes.documents.embed_texts",
        lambda texts, *, settings=None, title=None: [[0.5, 0.6, 0.7, 0.8] for _ in texts],
    )

    original_upsert = memory_qdrant.upsert
    fail_upsert = False

    def flaky_upsert(*args, **kwargs):
        if fail_upsert:
            raise RuntimeError("Partial Qdrant upsert failure")
        return original_upsert(*args, **kwargs)

    monkeypatch.setattr(memory_qdrant, "upsert", flaky_upsert)

    app = create_app(settings)
    with TestClient(app) as client:
        doc_id = client.post(
            "/documents/",
            files={"file": ("partial.txt", b"Alpha beta gamma", "text/plain")},
        ).json()["id"]

        # Pre-seed an existing point simulating an earlier partial run
        memory_qdrant.create_collection(
            collection_name="aristos_chunks_gemini_v2",
            vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
        )
        old_point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}_0"))
        memory_qdrant.upsert(
            collection_name="aristos_chunks_gemini_v2",
            points=[
                models.PointStruct(
                    id=old_point_id,
                    vector=[0.1, 0.1, 0.1, 0.1],
                    payload={"document_id": doc_id, "text": "stale"},
                )
            ],
            wait=True,
        )

        # First attempt cleans old Qdrant points then fails during upsert
        fail_upsert = True
        first = client.post(f"/documents/{doc_id}/consent", json={"granted": True})
        assert first.status_code == 502
        db = SQLiteDatabase(settings.database_path)
        assert db.get_document(doc_id)["status"] == "failed"
        assert db.is_document_indexed(doc_id) is False
        assert memory_qdrant.count("aristos_chunks_gemini_v2", exact=True).count == 0

        # Retry succeeds and leaves consistent vectors and metadata
        fail_upsert = False
        retry = client.post(f"/documents/{doc_id}/consent", json={"granted": True})
        assert retry.status_code == 200
        assert retry.json()["status"] == "ready"
        assert db.is_document_indexed(doc_id) is True
        assert memory_qdrant.count("aristos_chunks_gemini_v2", exact=True).count == 1
        pts = memory_qdrant.retrieve(
            "aristos_chunks_gemini_v2",
            ids=[old_point_id],
            with_payload=True,
        )
        assert pts[0].payload["text"] == "Alpha beta gamma"


def test_legacy_openai_indexed_document_requires_gemini_reconsent_and_preserves_old_collection(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path, embedding_dim=4)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    doc_id = "legacy-openai-doc"
    (settings.upload_dir / f"{doc_id}.txt").write_text(
        "Legacy OpenAI content", encoding="utf-8"
    )

    # Seed legacy Day 3 SQLite DB (consents + chunks without embedding_identity) and old collection
    with sqlite3.connect(settings.database_path) as conn:
        conn.execute(
            """
            CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                original_filename TEXT NOT NULL,
                storage_key TEXT NOT NULL,
                status TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE consents (
                document_id TEXT PRIMARY KEY,
                granted BOOLEAN NOT NULL,
                granted_at TIMESTAMP NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id)
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_id TEXT NOT NULL,
                page_refs TEXT,
                FOREIGN KEY (document_id) REFERENCES documents(id)
            )
            """
        )
        conn.execute(
            "INSERT INTO documents VALUES (?, 'legacy_openai.txt', ?, 'ready')",
            (doc_id, f"{doc_id}.txt"),
        )
        conn.execute(
            "INSERT INTO consents VALUES (?, 1, '2026-11-06 10:00:00')",
            (doc_id,),
        )
        legacy_pid = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}_0"))
        conn.execute(
            "INSERT INTO chunks VALUES (?, ?, 0, ?, '[]')",
            (legacy_pid, doc_id, f"{doc_id}_c0"),
        )

    memory_qdrant.create_collection(
        collection_name="aristos_chunks",
        vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
    )
    memory_qdrant.upsert(
        collection_name="aristos_chunks",
        points=[
            models.PointStruct(
                id=legacy_pid,
                vector=[1.0, 0.0, 0.0, 0.0],
                payload={
                    "document_id": doc_id,
                    "chunk_id": f"{doc_id}_c0",
                    "chunk_index": 0,
                    "original_filename": "legacy_openai.txt",
                    "page_refs": [],
                    "text": "Legacy OpenAI content",
                },
            )
        ],
        wait=True,
    )

    monkeypatch.setattr(memory_qdrant, "close", lambda: None)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    embed_calls: list[list[str]] = []

    def fake_gemini_embed(texts, *, settings=None, title=None):
        embed_calls.append(list(texts))
        return [[0.0, 1.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr("app.api.routes.documents.embed_texts", fake_gemini_embed)

    app = create_app(settings)
    db = SQLiteDatabase(settings.database_path)
    with TestClient(app) as client:
        # Startup migrated legacy OpenAI doc to awaiting_consent without calling Gemini
        assert embed_calls == []
        assert db.get_document(doc_id)["status"] == "awaiting_consent"
        assert db.get_consent(doc_id) is True  # Historical OpenAI consent preserved
        assert db.get_consent(doc_id, provider="gemini") is None
        assert db.is_document_indexed(doc_id) is False
        assert memory_qdrant.count("aristos_chunks", exact=True).count == 1

        # Declining Gemini consent keeps historical OpenAI consent intact and does not call Gemini
        declined = client.post(f"/documents/{doc_id}/consent", json={"granted": False})
        assert declined.status_code == 400
        assert embed_calls == []
        assert db.get_consent(doc_id) is True
        assert db.get_consent(doc_id, provider="gemini") is False

        # Explicit Gemini consent indexes into aristos_chunks_gemini_v2 and preserves aristos_chunks
        granted = client.post(f"/documents/{doc_id}/consent", json={"granted": True})
        assert granted.status_code == 200
        assert granted.json()["status"] == "ready"
        assert len(embed_calls) == 1
        assert db.get_consent(doc_id, provider="gemini") is True
        assert (
            db.is_document_indexed(
                doc_id,
                expected_provider="gemini",
                expected_embedding_identity=settings.embedding_identity,
            )
            is True
        )
        assert memory_qdrant.count("aristos_chunks", exact=True).count == 1
        assert memory_qdrant.count("aristos_chunks_gemini_v2", exact=True).count == 1
