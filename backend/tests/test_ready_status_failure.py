
import os
import sqlite3

import pytest
from fastapi.testclient import TestClient

from app.core.config import get_settings
from app.main import create_app
from app.storage.database import SQLiteDatabase
from app.storage.file_store import resolve_storage_path


class _StubQdrantClient:
    def close(self) -> None:
        pass


@pytest.fixture
def client(overridden_settings, monkeypatch):
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _settings: _StubQdrantClient())
    test_app = create_app(overridden_settings)

    with TestClient(test_app) as test_client:
        yield test_client


def test_ready_status_failure_cleanup(
    monkeypatch,
    client,
    tmp_path,
    overridden_settings,
):
    # Prepare a simple TXT file
    file_path = tmp_path / "doc.txt"
    file_path.write_bytes(b"content")

    captured = {}

    # Simulate failure when updating document status to "ready"
    original_update = SQLiteDatabase.update_document_status

    def failing_update(self, doc_id, status):
        if status == "ready":
            captured["id"] = doc_id
            raise RuntimeError("Simulated ready-status failure")

        return original_update(self, doc_id, status)

    monkeypatch.setattr(
        SQLiteDatabase,
        "update_document_status",
        failing_update,
    )

    # Mock Gemini embeddings
    monkeypatch.setattr(
        "app.api.routes.documents.embed_texts",
        lambda texts, *, settings=None, title=None: [
            [0.0] * overridden_settings.embedding_dim
            for _ in texts
        ],
    )

    # Mock Qdrant operations
    monkeypatch.setattr(
        "app.api.routes.documents.ensure_collection",
        lambda client, settings: None,
    )

    monkeypatch.setattr(
        "app.api.routes.documents.delete_document_points",
        lambda client, settings, doc_id: None,
    )

    monkeypatch.setattr(
        "app.api.routes.documents.upsert_points",
        lambda client, settings, points: None,
    )

    # Upload document; it should wait for user consent
    with open(file_path, "rb") as file:
        upload_response = client.post(
            "/documents/",
            files={"file": ("doc.txt", file, "text/plain")},
        )

    assert upload_response.status_code == 200

    upload_data = upload_response.json()
    doc_id = upload_data["id"]

    assert upload_data["status"] == "awaiting_consent"

    # Give consent; the ready-status update should fail
    consent_response = client.post(
        f"/documents/{doc_id}/consent",
        json={"granted": True},
    )

    assert consent_response.status_code == 500

    # Verify that the document status is now "failed"
    assert captured["id"] == doc_id

    settings = get_settings()

    with sqlite3.connect(settings.database_path) as conn:
        row = conn.execute(
            "SELECT status FROM documents WHERE id = ?",
            (doc_id,),
        ).fetchone()

    assert row is not None
    assert row[0] == "failed"
    assert SQLiteDatabase(settings.database_path).is_document_indexed(doc_id) is False

    # Verify that the original uploaded file still exists
    stored_path = resolve_storage_path(f"{doc_id}.txt")
    assert stored_path.is_file()


def test_symlink_escape_detection(
    monkeypatch,
    tmp_path,
    overridden_settings,
):
    settings = get_settings()
    upload_dir = settings.upload_dir
    upload_dir.mkdir(parents=True, exist_ok=True)

    # Create an outside directory
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    # Attempt to create a symlink inside the upload directory
    link_path = upload_dir / "link"

    try:
        os.symlink(
            outside_dir,
            link_path,
            target_is_directory=True,
        )
    except (OSError, NotImplementedError, PermissionError) as exc:
        pytest.skip(
            f"Symlink creation not permitted on this platform: {exc}"
        )

    # The storage resolver must reject paths escaping through symlinks
    with pytest.raises(ValueError):
        resolve_storage_path("link/any.txt")
