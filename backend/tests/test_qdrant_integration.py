import sys
from types import ModuleType
from unittest.mock import MagicMock

import httpx
import pytest
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from app.core.config import Settings
from app.integrations.qdrant import create_qdrant_client
from app.integrations.qdrant_ops import (
    QdrantIntegrationError,
    delete_document_points,
    ensure_collection,
    upsert_points,
)


def test_qdrant_client_uses_configured_url(monkeypatch) -> None:
    captured: dict[str, str] = {}

    class StubQdrantClient:
        def __init__(self, *, url: str) -> None:
            captured["url"] = url

    qdrant_module = ModuleType("qdrant_client")
    qdrant_module.QdrantClient = StubQdrantClient
    monkeypatch.setitem(sys.modules, "qdrant_client", qdrant_module)

    create_qdrant_client(Settings(qdrant_url="http://qdrant.internal:6333"))

    assert captured["url"] == "http://qdrant.internal:6333"


def test_ensure_collection_creates_with_cosine_and_configured_dim() -> None:
    client = QdrantClient(":memory:")
    settings = Settings(
        _env_file=None,
        qdrant_collection="aristos_chunks_gemini_v2",
        embedding_dim=1536,
    )

    ensure_collection(client, settings)

    info = client.get_collection("aristos_chunks_gemini_v2")
    assert info.config.params.vectors.size == 1536
    assert info.config.params.vectors.distance == models.Distance.COSINE

    # Calling a second time is a safe no-op
    ensure_collection(client, settings)
    client.close()


def test_ensure_collection_preserves_legacy_openai_collection() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name="aristos_chunks",
        vectors_config=models.VectorParams(size=1536, distance=models.Distance.COSINE),
    )
    client.upsert(
        collection_name="aristos_chunks",
        points=[
            models.PointStruct(
                id="11111111-1111-5111-8111-111111111111",
                vector=[0.1] * 1536,
                payload={"document_id": "legacy-doc", "text": "legacy"},
            )
        ],
        wait=True,
    )

    settings = Settings(_env_file=None)
    assert settings.qdrant_collection == "aristos_chunks_gemini_v2"
    ensure_collection(client, settings)

    assert client.collection_exists("aristos_chunks") is True
    assert client.count("aristos_chunks", exact=True).count == 1
    assert client.collection_exists("aristos_chunks_gemini_v2") is True
    client.close()


def test_ensure_collection_fails_on_incompatible_dimensions_without_deleting() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name="aristos_chunks",
        vectors_config=models.VectorParams(size=768, distance=models.Distance.COSINE),
    )
    settings = Settings(
        _env_file=None,
        qdrant_collection="aristos_chunks",
        embedding_dim=1536,
    )

    with pytest.raises(QdrantIntegrationError, match="incompatible dimensions or distance"):
        ensure_collection(client, settings)

    # Existing collection must never be deleted or recreated
    info = client.get_collection("aristos_chunks")
    assert info.config.params.vectors.size == 768
    client.close()


def test_ensure_collection_fails_on_incompatible_distance_without_deleting() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name="aristos_chunks",
        vectors_config=models.VectorParams(size=1536, distance=models.Distance.DOT),
    )
    settings = Settings(
        _env_file=None,
        qdrant_collection="aristos_chunks",
        embedding_dim=1536,
    )

    with pytest.raises(QdrantIntegrationError, match="incompatible dimensions or distance"):
        ensure_collection(client, settings)

    info = client.get_collection("aristos_chunks")
    assert info.config.params.vectors.distance == models.Distance.DOT
    client.close()


def test_ensure_collection_fails_on_named_vectors() -> None:
    client = QdrantClient(":memory:")
    client.create_collection(
        collection_name="aristos_chunks",
        vectors_config={
            "text": models.VectorParams(size=1536, distance=models.Distance.COSINE)
        },
    )
    settings = Settings(
        _env_file=None,
        qdrant_collection="aristos_chunks",
        embedding_dim=1536,
    )

    with pytest.raises(QdrantIntegrationError, match="incompatible vector configuration"):
        ensure_collection(client, settings)
    client.close()


def test_ensure_collection_handles_creation_race_409() -> None:
    real_client = QdrantClient(":memory:")
    settings = Settings(
        _env_file=None,
        qdrant_collection="aristos_chunks",
        embedding_dim=4,
    )
    real_client.create_collection(
        collection_name="aristos_chunks",
        vectors_config=models.VectorParams(size=4, distance=models.Distance.COSINE),
    )

    mock_client = MagicMock()
    mock_client.collection_exists.return_value = False
    mock_client.create_collection.side_effect = UnexpectedResponse(
        status_code=409,
        reason_phrase="Conflict",
        content=b"already exists",
        headers=httpx.Headers(),
    )
    mock_client.get_collection.return_value = real_client.get_collection("aristos_chunks")

    ensure_collection(mock_client, settings)
    mock_client.get_collection.assert_called_once_with("aristos_chunks")
    real_client.close()


def test_upsert_points_persists_payload_and_is_idempotent() -> None:
    client = QdrantClient(":memory:")
    settings = Settings(
        _env_file=None,
        qdrant_collection="aristos_chunks_gemini_v2",
        embedding_dim=4,
    )
    ensure_collection(client, settings)

    point_id = "11111111-1111-5111-8111-111111111111"
    payload = {
        "document_id": "doc-1",
        "chunk_id": "doc-1_c0",
        "chunk_index": 0,
        "original_filename": "spec.pdf",
        "page_refs": [1, 2],
        "text": "hello world",
        "embedding_identity": "gemini:gemini-embedding-2:4",
    }

    upsert_points(client, settings, [(point_id, [0.1, 0.2, 0.3, 0.4], payload)])
    upsert_points(client, settings, [(point_id, [0.1, 0.2, 0.3, 0.4], payload)])

    count = client.count("aristos_chunks_gemini_v2", exact=True).count
    assert count == 1
    records = client.retrieve("aristos_chunks_gemini_v2", ids=[point_id], with_payload=True)
    assert len(records) == 1
    assert records[0].payload == payload
    client.close()


def test_upsert_points_fails_when_status_not_completed() -> None:
    settings = Settings(
        _env_file=None,
        qdrant_collection="aristos_chunks",
        embedding_dim=4,
    )
    mock_client = MagicMock()
    mock_client.upsert.return_value = models.UpdateResult(
        operation_id=1,
        status=models.UpdateStatus.ACKNOWLEDGED,
    )

    with pytest.raises(QdrantIntegrationError, match="did not complete"):
        upsert_points(
            mock_client,
            settings,
            [("11111111-1111-5111-8111-111111111111", [0.1, 0.2, 0.3, 0.4], {"text": "x"})],
        )


def test_delete_document_points_scopes_deletion_to_target_document() -> None:
    client = QdrantClient(":memory:")
    settings = Settings(
        _env_file=None,
        qdrant_collection="aristos_chunks",
        embedding_dim=4,
    )
    ensure_collection(client, settings)

    doc1_p0 = "11111111-1111-5111-8111-111111111111"
    doc1_p1 = "11111111-1111-5111-8111-111111111112"
    doc2_p0 = "22222222-2222-5222-8222-222222222221"

    upsert_points(
        client,
        settings,
        [
            (doc1_p0, [0.1, 0.2, 0.3, 0.4], {"document_id": "doc-1", "text": "a"}),
            (doc1_p1, [0.2, 0.3, 0.4, 0.5], {"document_id": "doc-1", "text": "b"}),
            (doc2_p0, [0.3, 0.4, 0.5, 0.6], {"document_id": "doc-2", "text": "c"}),
        ],
    )

    delete_document_points(client, settings, "doc-1")

    assert client.count("aristos_chunks", exact=True).count == 1
    assert client.retrieve("aristos_chunks", ids=[doc1_p0, doc1_p1]) == []
    remaining = client.retrieve("aristos_chunks", ids=[doc2_p0], with_payload=True)
    assert len(remaining) == 1
    assert remaining[0].payload["document_id"] == "doc-2"
    client.close()


def test_delete_document_points_fails_when_status_not_completed() -> None:
    settings = Settings(
        _env_file=None,
        qdrant_collection="aristos_chunks",
        embedding_dim=4,
    )
    mock_client = MagicMock()
    mock_client.delete.return_value = models.UpdateResult(
        operation_id=1,
        status=models.UpdateStatus.ACKNOWLEDGED,
    )

    with pytest.raises(QdrantIntegrationError, match="cleanup did not complete"):
        delete_document_points(mock_client, settings, "doc-1")
