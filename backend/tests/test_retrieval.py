"""Day 4 automated tests for the semantic retrieval engine."""

import json
import logging
import sqlite3
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pymupdf
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.integrations.gemini import embed_query
from app.main import create_app
from app.retrieval.schemas import MAX_QUESTION_LENGTH
from app.storage.database import SQLiteDatabase


def _make_settings(tmp_path, **overrides) -> Settings:
    defaults = {
        "_env_file": None,
        "database_path": tmp_path / "aristos.db",
        "upload_dir": tmp_path / "uploads",
        "embedding_dim": 4,
        "chunk_size_tokens": 30,
        "chunk_overlap_tokens": 5,
    }
    defaults.update(overrides)
    return Settings(**defaults)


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


def _seed_indexed_document(
    *,
    db: SQLiteDatabase,
    qdrant: QdrantClient,
    collection_name: str = "aristos_chunks_gemini_v2",
    doc_id: str,
    filename: str,
    status: str = "ready",
    granted: bool | None = True,
    provider: str = "gemini",
    embedding_identity: str | None = None,
    chunks: list[tuple[str, list[float], list[int]]],
    dim: int = 4,
) -> list[str]:
    """Insert a document, optional consent, SQLite chunk rows, and Qdrant points."""
    resolved_identity = embedding_identity or f"{provider}:gemini-embedding-2:{dim}"
    db.insert_document(
        document_id=doc_id,
        original_filename=filename,
        storage_key=f"{doc_id}.txt",
        status=status,
    )
    if granted is not None:
        db.upsert_consent(doc_id, granted, provider=provider)

    if not qdrant.collection_exists(collection_name):
        qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=dim,
                distance=models.Distance.COSINE,
            ),
        )

    chunk_rows = []
    qdrant_points = []
    point_ids: list[str] = []
    for idx, (text, vec, page_refs) in enumerate(chunks):
        point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}_{idx}"))
        chunk_id = f"{doc_id}_c{idx}"
        point_ids.append(point_id)
        chunk_rows.append(
            {
                "id": point_id,
                "chunk_index": idx,
                "chunk_id": chunk_id,
                "page_refs": json.dumps(page_refs),
                "embedding_identity": resolved_identity,
            }
        )
        qdrant_points.append(
            models.PointStruct(
                id=point_id,
                vector=vec,
                payload={
                    "document_id": doc_id,
                    "chunk_id": chunk_id,
                    "chunk_index": idx,
                    "original_filename": filename,
                    "page_refs": page_refs,
                    "text": text,
                    "embedding_identity": resolved_identity,
                },
            )
        )

    db.replace_chunks(doc_id, chunk_rows, embedding_identity=resolved_identity)
    qdrant.upsert(collection_name=collection_name, points=qdrant_points, wait=True)
    return point_ids


# ---------------------------------------------------------------------------
# Request validation
# ---------------------------------------------------------------------------


def test_retrieval_valid_request_trims_whitespace_and_uses_default_top_k(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-1",
        filename="guide.txt",
        chunks=[("FastAPI async guide", [1.0, 0.0, 0.0, 0.0], [])],
    )

    captured_queries: list[str] = []

    def fake_embed_query(question: str, *, settings=None):
        captured_queries.append(question)
        return [1.0, 0.0, 0.0, 0.0]

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr("app.retrieval.service.embed_query", fake_embed_query)

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post(
            "/retrieval/search",
            json={"question": "  How does FastAPI work? \n\t "},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["question"] == "How does FastAPI work?"
    assert captured_queries == ["How does FastAPI work?"]
    assert body["total_results"] == 1
    assert len(body["results"]) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"question": ""},
        {"question": "   \t\n  "},
        {"question": "x" * (MAX_QUESTION_LENGTH + 1)},
        {"question": "valid", "top_k": 0},
        {"question": "valid", "top_k": -2},
        {"question": "valid", "top_k": 11},
        {"question": "valid", "top_k": True},
        {"question": "valid", "top_k": 2.5},
        {"question": "valid", "top_k": None},
        {"question": 12345},
    ],
)
def test_retrieval_rejects_invalid_requests_with_422(
    tmp_path,
    monkeypatch,
    memory_qdrant,
    payload,
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post("/retrieval/search", json=payload)

    assert resp.status_code == 422


def test_retrieval_preserves_unicode_question(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-unicode",
        filename="notes.md",
        chunks=[("Unicode content", [1.0, 0.0, 0.0, 0.0], [])],
    )

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        lambda q, *, settings=None: [1.0, 0.0, 0.0, 0.0],
    )

    unicode_q = "FastAPI में concurrency कैसे काम करती है? 🚀"
    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post(
            "/retrieval/search",
            json={"question": f"  {unicode_q}  ", "top_k": 5},
        )

    assert resp.status_code == 200
    assert resp.json()["question"] == unicode_q


# ---------------------------------------------------------------------------
# Query embedding
# ---------------------------------------------------------------------------


def test_retrieval_reuses_existing_gemini_embedding_integration_and_hides_secrets(
    tmp_path,
    monkeypatch,
    memory_qdrant,
    caplog,
) -> None:
    settings = _make_settings(tmp_path, embedding_dim=4)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-1",
        filename="spec.txt",
        chunks=[("Confidential document passage", [1.0, 0.0, 0.0, 0.0], [])],
        dim=4,
    )

    monkeypatch.setenv("GEMINI_API_KEY", "AIza-secret-key-value")
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    mock_client = MagicMock()
    mock_client.models.embed_content.return_value = SimpleNamespace(
        embeddings=[SimpleNamespace(values=[1.0, 0.0, 0.0, 0.0])]
    )

    app = create_app(settings)
    with (
        caplog.at_level(logging.DEBUG),
        patch("app.integrations.gemini.genai.Client", return_value=mock_client) as mock_ctor,
        TestClient(app) as client,
    ):
        resp = client.post(
            "/retrieval/search",
            json={"question": "Private user query text"},
        )

    assert resp.status_code == 200
    assert mock_ctor.call_args.kwargs["api_key"] == "AIza-secret-key-value"
    assert mock_ctor.call_args.kwargs["vertexai"] is False
    call_kwargs = mock_client.models.embed_content.call_args.kwargs
    assert call_kwargs["model"] == settings.embedding_model
    assert len(call_kwargs["contents"]) == 1
    assert isinstance(call_kwargs["contents"][0], genai_types.Content)
    assert (
        call_kwargs["contents"][0].parts[0].text
        == "task: question answering | query: Private user query text"
    )
    assert call_kwargs["config"].output_dimensionality == 4
    mock_client.close.assert_called_once()
    assert "AIza-secret-key-value" not in caplog.text
    assert "Private user query text" not in caplog.text
    assert "Confidential document passage" not in caplog.text


def test_retrieval_skips_embedding_when_no_eligible_documents_exist(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    embed_called = False

    def fail_if_called(*args, **kwargs):
        nonlocal embed_called
        embed_called = True
        raise AssertionError("Gemini must not be called when no eligible documents exist")

    monkeypatch.setattr("app.retrieval.service.embed_query", fail_if_called)

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post(
            "/retrieval/search",
            json={"question": "Anything indexed?"},
        )

    assert resp.status_code == 200
    assert resp.json() == {
        "question": "Anything indexed?",
        "results": [],
        "total_results": 0,
    }
    assert not embed_called


def test_retrieval_fails_when_api_key_missing_and_eligible_docs_exist(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-1",
        filename="guide.txt",
        chunks=[("Some text", [1.0, 0.0, 0.0, 0.0], [])],
    )

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post("/retrieval/search", json={"question": "Test?"})

    assert resp.status_code == 502
    assert "unavailable" in resp.json()["detail"].lower()


@pytest.mark.parametrize(
    ("side_effect", "expected_status"),
    [
        (
            httpx.ConnectError(
                "connect fail",
                request=httpx.Request("POST", "https://generativelanguage.googleapis.com/v1"),
            ),
            502,
        ),
        (
            httpx.ReadTimeout(
                "timeout",
                request=httpx.Request("POST", "https://generativelanguage.googleapis.com/v1"),
            ),
            504,
        ),
        (
            genai_errors.ClientError(
                429,
                {
                    "error": {
                        "code": 429,
                        "status": "RESOURCE_EXHAUSTED",
                        "message": "Quota exceeded per day",
                    }
                },
            ),
            429,
        ),
    ],
)
def test_retrieval_propagates_gemini_provider_errors_safely(
    tmp_path,
    monkeypatch,
    memory_qdrant,
    side_effect,
    expected_status,
) -> None:
    settings = _make_settings(tmp_path, gemini_max_retries=0)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-1",
        filename="guide.txt",
        chunks=[("Some text", [1.0, 0.0, 0.0, 0.0], [])],
    )

    monkeypatch.setenv("GEMINI_API_KEY", "AIza-secret-do-not-expose")
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    mock_client = MagicMock()
    mock_client.models.embed_content.side_effect = side_effect

    app = create_app(settings)
    with (
        patch("app.integrations.gemini.genai.Client", return_value=mock_client),
        TestClient(app) as client,
    ):
        resp = client.post("/retrieval/search", json={"question": "Test?"})

    assert resp.status_code == expected_status
    assert "AIza-secret-do-not-expose" not in resp.text


@pytest.mark.parametrize(
    "bad_embeddings",
    [
        [],
        [SimpleNamespace(values=[1.0] * 4), SimpleNamespace(values=[1.0] * 4)],
        [SimpleNamespace(values=[1.0, 2.0])],
        [SimpleNamespace(values=[float("nan"), 0.0, 0.0, 0.0])],
        [SimpleNamespace(values=["bad", 0.0, 0.0, 0.0])],
        [SimpleNamespace(values=[0.0, 0.0, 0.0, 0.0])],
    ],
)
def test_retrieval_rejects_invalid_query_embedding_responses(
    tmp_path,
    monkeypatch,
    memory_qdrant,
    bad_embeddings,
) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-1",
        filename="guide.txt",
        chunks=[("Some text", [1.0, 0.0, 0.0, 0.0], [])],
    )

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    mock_client = MagicMock()
    mock_client.models.embed_content.return_value = SimpleNamespace(embeddings=bad_embeddings)

    app = create_app(settings)
    with (
        patch("app.integrations.gemini.genai.Client", return_value=mock_client),
        TestClient(app) as client,
    ):
        resp = client.post("/retrieval/search", json={"question": "Test?"})

    assert resp.status_code == 502


# ---------------------------------------------------------------------------
# Retrieval correctness
# ---------------------------------------------------------------------------


def test_retrieval_ranking_top_k_multiple_documents_and_metadata(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()

    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-a",
        filename="alpha.txt",
        chunks=[
            ("Low match chunk", [0.0, 1.0, 0.0, 0.0], []),
            ("Best match chunk", [1.0, 0.0, 0.0, 0.0], []),
        ],
    )
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-b",
        filename="beta.md",
        chunks=[
            ("Second match chunk", [0.8, 0.6, 0.0, 0.0], []),
            ("Third match chunk", [0.6, 0.8, 0.0, 0.0], []),
        ],
    )

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        lambda q, *, settings=None: [1.0, 0.0, 0.0, 0.0],
    )

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post(
            "/retrieval/search",
            json={"question": "Which chunk matches best?", "top_k": 2},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["question"] == "Which chunk matches best?"
    assert body["total_results"] == 2
    results = body["results"]
    assert len(results) == 2

    assert results[0]["document_id"] == "doc-a"
    assert results[0]["chunk_id"] == "doc-a_c1"
    assert results[0]["chunk_index"] == 1
    assert results[0]["original_filename"] == "alpha.txt"
    assert results[0]["page_refs"] == []
    assert results[0]["text"] == "Best match chunk"
    assert results[0]["score"] == pytest.approx(1.0, abs=1e-5)

    assert results[1]["document_id"] == "doc-b"
    assert results[1]["chunk_id"] == "doc-b_c0"
    assert results[1]["chunk_index"] == 0
    assert results[1]["original_filename"] == "beta.md"
    assert results[1]["page_refs"] == []
    assert results[1]["text"] == "Second match chunk"
    assert results[1]["score"] == pytest.approx(0.8, abs=1e-5)
    assert results[0]["score"] > results[1]["score"]

    # Ensure no vectors or local storage paths are exposed
    for item in results:
        assert set(item.keys()) == {
            "document_id",
            "chunk_id",
            "chunk_index",
            "original_filename",
            "page_refs",
            "text",
            "score",
        }


def test_retrieval_preserves_pdf_page_refs_and_txt_empty_page_refs_end_to_end(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(
        tmp_path,
        chunk_size_tokens=20,
        chunk_overlap_tokens=5,
        embedding_dim=4,
    )
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    def fake_doc_embed(texts, *, settings=None, title=None):
        return [[1.0, 0.0, 0.0, 0.0] if i == 0 else [0.7, 0.7, 0.0, 0.0] for i, _ in enumerate(texts)]

    monkeypatch.setattr("app.api.routes.documents.embed_texts", fake_doc_embed)
    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        lambda q, *, settings=None: [1.0, 0.0, 0.0, 0.0],
    )

    pdf_path = tmp_path / "manual.pdf"
    _create_pdf(
        pdf_path,
        [
            " ".join([f"pageone_{i}" for i in range(15)]),
            " ".join([f"pagetwo_{i}" for i in range(15)]),
        ],
    )

    app = create_app(settings)
    with TestClient(app) as client:
        with open(pdf_path, "rb") as f:
            pdf_doc = client.post(
                "/documents/",
                files={"file": ("manual.pdf", f, "application/pdf")},
            ).json()
        assert (
            client.post(f"/documents/{pdf_doc['id']}/consent", json={"granted": True}).status_code
            == 200
        )

        txt_doc = client.post(
            "/documents/",
            files={"file": ("readme.md", b"# Guide\n\nConcise markdown note.", "text/markdown")},
        ).json()
        assert (
            client.post(f"/documents/{txt_doc['id']}/consent", json={"granted": True}).status_code
            == 200
        )

        resp = client.post(
            "/retrieval/search",
            json={"question": "Find manual and markdown content", "top_k": 5},
        )

    assert resp.status_code == 200
    results = resp.json()["results"]
    assert len(results) >= 2

    pdf_results = [r for r in results if r["document_id"] == pdf_doc["id"]]
    md_results = [r for r in results if r["document_id"] == txt_doc["id"]]

    assert pdf_results
    assert all(isinstance(r["page_refs"], list) and len(r["page_refs"]) >= 1 for r in pdf_results)
    assert all(all(p >= 1 for p in r["page_refs"]) for r in pdf_results)
    assert md_results
    assert all(r["page_refs"] == [] for r in md_results)


def test_retrieval_deduplicates_duplicate_chunks_returned_by_qdrant(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()
    point_ids = _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-dup",
        filename="dup.txt",
        chunks=[("Single chunk text", [1.0, 0.0, 0.0, 0.0], [])],
    )

    dup_point = SimpleNamespace(
        id=point_ids[0],
        score=0.95,
        payload={
            "document_id": "doc-dup",
            "chunk_id": "doc-dup_c0",
            "chunk_index": 0,
            "original_filename": "dup.txt",
            "page_refs": [],
            "text": "Single chunk text",
            "embedding_identity": settings.embedding_identity,
        },
    )

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        lambda q, *, settings=None: [1.0, 0.0, 0.0, 0.0],
    )
    monkeypatch.setattr(
        "app.retrieval.service.search_eligible_chunks",
        lambda *args, **kwargs: [dup_point, dup_point],
    )

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post("/retrieval/search", json={"question": "Test dedup"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["total_results"] == 1
    assert len(body["results"]) == 1


# ---------------------------------------------------------------------------
# Privacy and consistency
# ---------------------------------------------------------------------------


def test_retrieval_excludes_all_ineligible_states_and_filters_before_top_k(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()

    # Eligible documents with LOWER similarity scores (0.8 and 0.6)
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-ready-1",
        filename="ready1.txt",
        status="ready",
        granted=True,
        chunks=[("Ready chunk one", [0.8, 0.6, 0.0, 0.0], [])],
    )
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-ready-2",
        filename="ready2.txt",
        status="ready",
        granted=True,
        chunks=[("Ready chunk two", [0.6, 0.8, 0.0, 0.0], [])],
    )

    # Ineligible documents with PERFECT similarity score (1.0) that MUST NOT
    # be returned and MUST NOT displace ready documents from top_k=2.
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-no-consent",
        filename="noconsent.txt",
        status="ready",
        granted=None,
        chunks=[("No consent text", [1.0, 0.0, 0.0, 0.0], [])],
    )
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-declined",
        filename="declined.txt",
        status="ready",
        granted=False,
        chunks=[("Declined consent text", [1.0, 0.0, 0.0, 0.0], [])],
    )
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-processing",
        filename="processing.txt",
        status="processing",
        granted=True,
        chunks=[("Processing text", [1.0, 0.0, 0.0, 0.0], [])],
    )
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-awaiting",
        filename="awaiting.txt",
        status="awaiting_consent",
        granted=None,
        chunks=[("Awaiting consent text", [1.0, 0.0, 0.0, 0.0], [])],
    )
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-embedding",
        filename="embedding.txt",
        status="embedding",
        granted=True,
        chunks=[("Embedding text", [1.0, 0.0, 0.0, 0.0], [])],
    )
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-failed",
        filename="failed.txt",
        status="failed",
        granted=True,
        chunks=[("Failed text", [1.0, 0.0, 0.0, 0.0], [])],
    )

    # Legacy unindexed Day 2 'ready' document (no consent, no chunks in SQLite)
    db.insert_document(
        document_id="doc-legacy",
        original_filename="legacy.txt",
        storage_key="doc-legacy.txt",
        status="ready",
    )
    memory_qdrant.upsert(
        collection_name="aristos_chunks_gemini_v2",
        points=[
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, "doc-legacy_0")),
                vector=[1.0, 0.0, 0.0, 0.0],
                payload={
                    "document_id": "doc-legacy",
                    "chunk_id": "doc-legacy_c0",
                    "chunk_index": 0,
                    "original_filename": "legacy.txt",
                    "page_refs": [],
                    "text": "Legacy unindexed text",
                    "embedding_identity": settings.embedding_identity,
                },
            ),
            # Orphaned Qdrant point with no SQLite document row
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, "orphan-doc_0")),
                vector=[1.0, 0.0, 0.0, 0.0],
                payload={
                    "document_id": "orphan-doc",
                    "chunk_id": "orphan-doc_c0",
                    "chunk_index": 0,
                    "original_filename": "orphan.txt",
                    "page_refs": [],
                    "text": "Orphaned Qdrant text",
                    "embedding_identity": settings.embedding_identity,
                },
            ),
            # Stale Qdrant point belonging to doc-ready-1 with a non-indexed chunk ID
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, "doc-ready-1_99")),
                vector=[1.0, 0.0, 0.0, 0.0],
                payload={
                    "document_id": "doc-ready-1",
                    "chunk_id": "doc-ready-1_c99",
                    "chunk_index": 99,
                    "original_filename": "ready1.txt",
                    "page_refs": [],
                    "text": "Stale vector from prior chunking",
                    "embedding_identity": settings.embedding_identity,
                },
            ),
        ],
        wait=True,
    )

    # Note: Keep startup migration from changing doc-processing/doc-embedding/doc-legacy
    # status under our feet ONLY to verify retrieval itself excludes them even if present;
    # wait: lifespan runs recover_interrupted_embeddings() & migrate_legacy_unindexed_documents()!
    # Re-seed embedding/legacy states right before searching or inspect after startup.
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        lambda q, *, settings=None: [1.0, 0.0, 0.0, 0.0],
    )

    app = create_app(settings)
    with TestClient(app) as client:
        # Force raw SQLite states after startup recovery/migration to verify retrieval
        # excludes embedding & legacy unindexed ready even if mutated post-startup.
        db.update_document_status("doc-embedding", "embedding")
        db.update_document_status("doc-legacy", "ready")

        resp = client.post(
            "/retrieval/search",
            json={"question": "Find eligible chunks only", "top_k": 2},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["total_results"] == 2
    returned_ids = [item["document_id"] for item in body["results"]]
    assert returned_ids == ["doc-ready-1", "doc-ready-2"]


def test_retrieval_excludes_inconsistent_sqlite_and_qdrant_chunk_metadata(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()

    # Valid document
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-valid",
        filename="valid.txt",
        chunks=[("Valid text", [0.8, 0.6, 0.0, 0.0], [])],
    )

    # Document whose SQLite chunks row has corrupted page_refs JSON
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-bad-sqlite",
        filename="bad_sqlite.pdf",
        chunks=[("Bad sqlite chunk", [1.0, 0.0, 0.0, 0.0], [1])],
    )
    with sqlite3.connect(settings.database_path) as conn:
        conn.execute(
            "UPDATE chunks SET page_refs = 'not-json' WHERE document_id = ?",
            ("doc-bad-sqlite",),
        )

    # Document whose Qdrant payload disagrees with SQLite page_refs
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-mismatch",
        filename="mismatch.pdf",
        chunks=[("Mismatched page refs", [1.0, 0.0, 0.0, 0.0], [1])],
    )
    mismatch_pid = str(uuid.uuid5(uuid.NAMESPACE_DNS, "doc-mismatch_0"))
    memory_qdrant.set_payload(
        collection_name="aristos_chunks_gemini_v2",
        payload={"page_refs": [999]},
        points=[mismatch_pid],
    )

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        lambda q, *, settings=None: [1.0, 0.0, 0.0, 0.0],
    )

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post(
            "/retrieval/search",
            json={"question": "Consistent metadata only", "top_k": 5},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["total_results"] == 1
    assert body["results"][0]["document_id"] == "doc-valid"


def test_retrieval_handles_status_change_during_embedding_and_during_search(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()

    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-flip-embed",
        filename="flip_embed.txt",
        chunks=[("Flipped during embed", [1.0, 0.0, 0.0, 0.0], [])],
    )
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-flip-search",
        filename="flip_search.txt",
        chunks=[("Flipped during search", [0.9, 0.1, 0.0, 0.0], [])],
    )
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-stable",
        filename="stable.txt",
        chunks=[("Stable eligible chunk", [0.7, 0.7, 0.0, 0.0], [])],
    )

    def embed_that_flips_doc_status(q: str, *, settings=None):
        # Simulate concurrent transition during OpenAI embedding call
        db.update_document_status("doc-flip-embed", "failed")
        return [1.0, 0.0, 0.0, 0.0]

    original_query_points = memory_qdrant.query_points

    def query_points_that_flips_status(*args, **kwargs):
        res = original_query_points(*args, **kwargs)
        # Simulate concurrent transition while Qdrant search was executing
        db.update_document_status("doc-flip-search", "failed")
        return res

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        embed_that_flips_doc_status,
    )
    monkeypatch.setattr(memory_qdrant, "query_points", query_points_that_flips_status)

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post(
            "/retrieval/search",
            json={"question": "Check TOCTOU protection", "top_k": 5},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["total_results"] == 1
    assert body["results"][0]["document_id"] == "doc-stable"


# ---------------------------------------------------------------------------
# Infrastructure failures and read-only guarantees
# ---------------------------------------------------------------------------


def test_retrieval_qdrant_connection_failure_returns_502_and_skips_gemini(
    tmp_path,
    monkeypatch,
) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()
    db.insert_document(
        document_id="doc-1",
        original_filename="guide.txt",
        storage_key="doc-1.txt",
        status="ready",
    )
    db.upsert_consent("doc-1", True, provider="gemini")
    db.replace_chunks(
        "doc-1",
        [
            {
                "id": str(uuid.uuid5(uuid.NAMESPACE_DNS, "doc-1_0")),
                "chunk_index": 0,
                "chunk_id": "doc-1_c0",
                "page_refs": "[]",
                "embedding_identity": settings.embedding_identity,
            }
        ],
    )

    class FailingQdrant:
        def collection_exists(self, _name: str) -> bool:
            raise OSError("internal host 10.0.0.5 unreachable")

        def close(self) -> None:
            pass

    embed_called = False

    def fail_embed(*args, **kwargs):
        nonlocal embed_called
        embed_called = True
        raise AssertionError("Gemini must not be called when Qdrant is unavailable")

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: FailingQdrant())
    monkeypatch.setattr("app.retrieval.service.embed_query", fail_embed)

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post("/retrieval/search", json={"question": "Check outage"})

    assert resp.status_code == 502
    assert "unavailable" in resp.json()["detail"].lower()
    assert "10.0.0.5" not in resp.text
    assert not embed_called


def test_retrieval_missing_collection_with_indexed_metadata_fails_502_and_is_readonly(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()
    db.insert_document(
        document_id="doc-1",
        original_filename="guide.txt",
        storage_key="doc-1.txt",
        status="ready",
    )
    db.upsert_consent("doc-1", True, provider="gemini")
    db.replace_chunks(
        "doc-1",
        [
            {
                "id": str(uuid.uuid5(uuid.NAMESPACE_DNS, "doc-1_0")),
                "chunk_index": 0,
                "chunk_id": "doc-1_c0",
                "page_refs": "[]",
                "embedding_identity": settings.embedding_identity,
            }
        ],
    )

    embed_called = False

    def fail_embed(*args, **kwargs):
        nonlocal embed_called
        embed_called = True
        raise AssertionError("Gemini must not be called when collection is missing")

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr("app.retrieval.service.embed_query", fail_embed)

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post("/retrieval/search", json={"question": "Missing collection"})
        assert resp.status_code == 502
        assert "missing" in resp.json()["detail"].lower()
        assert not embed_called
        # Must remain read-only: collection was not silently created
        assert memory_qdrant.collection_exists("aristos_chunks_gemini_v2") is False
        assert db.get_document("doc-1")["status"] == "ready"


def test_retrieval_incompatible_collection_fails_502_without_modifying_collection(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path, embedding_dim=4)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-1",
        filename="guide.txt",
        embedding_identity=settings.embedding_identity,
        chunks=[("Text", [1.0] * 8, [])],
        dim=8,  # Incompatible dimension vs settings.embedding_dim=4
    )

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Gemini must not be called for incompatible collection")
        ),
    )

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post("/retrieval/search", json={"question": "Incompatible?"})
        assert resp.status_code == 502
        assert "incompatible" in resp.json()["detail"].lower()
        info = memory_qdrant.get_collection("aristos_chunks_gemini_v2")
        assert info.config.params.vectors.size == 8


def test_retrieval_safely_excludes_malformed_qdrant_point_payloads(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()

    bad_pids = _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-bad-payload",
        filename="bad.txt",
        chunks=[("Placeholder", [1.0, 0.0, 0.0, 0.0], [])],
    )
    # Overwrite payload in Qdrant with missing/empty text
    memory_qdrant.overwrite_payload(
        collection_name="aristos_chunks_gemini_v2",
        payload={"document_id": "doc-bad-payload", "chunk_id": "doc-bad-payload_c0"},
        points=bad_pids,
    )

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        lambda q, *, settings=None: [1.0, 0.0, 0.0, 0.0],
    )

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post("/retrieval/search", json={"question": "Malformed payload?"})

    assert resp.status_code == 200
    assert resp.json() == {
        "question": "Malformed payload?",
        "results": [],
        "total_results": 0,
    }


def test_retrieval_malformed_qdrant_response_object_returns_502(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-1",
        filename="guide.txt",
        chunks=[("Hello", [1.0, 0.0, 0.0, 0.0], [])],
    )

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        lambda q, *, settings=None: [1.0, 0.0, 0.0, 0.0],
    )
    monkeypatch.setattr(
        memory_qdrant,
        "query_points",
        lambda **kwargs: SimpleNamespace(points="not-a-sequence"),
    )

    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post("/retrieval/search", json={"question": "Malformed response?"})

    assert resp.status_code == 502
    assert "malformed" in resp.json()["detail"].lower()


def test_retrieval_incompatible_distance_metric_fails_502(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path, embedding_dim=4)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()
    db.insert_document(
        document_id="doc-1",
        original_filename="guide.txt",
        storage_key="doc-1.txt",
        status="ready",
    )
    db.upsert_consent("doc-1", True, provider="gemini")
    pid = str(uuid.uuid5(uuid.NAMESPACE_DNS, "doc-1_0"))
    db.replace_chunks(
        "doc-1",
        [
            {
                "id": pid,
                "chunk_index": 0,
                "chunk_id": "doc-1_c0",
                "page_refs": "[]",
                "embedding_identity": settings.embedding_identity,
            }
        ],
    )
    memory_qdrant.create_collection(
        collection_name="aristos_chunks_gemini_v2",
        vectors_config=models.VectorParams(size=4, distance=models.Distance.DOT),
    )

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    app = create_app(settings)
    with TestClient(app) as client:
        resp = client.post("/retrieval/search", json={"question": "Dot distance?"})

    assert resp.status_code == 502
    assert "incompatible" in resp.json()["detail"].lower()


def test_retrieval_does_not_mutate_qdrant_points_or_sqlite_state(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-ro",
        filename="readonly.txt",
        chunks=[("Immutable chunk", [1.0, 0.0, 0.0, 0.0], [])],
    )

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        lambda q, *, settings=None: [1.0, 0.0, 0.0, 0.0],
    )

    app = create_app(settings)
    with TestClient(app) as client:
        before_count = memory_qdrant.count("aristos_chunks_gemini_v2", exact=True).count
        before_doc = db.get_document("doc-ro")
        before_chunks = db.get_chunks("doc-ro")

        resp = client.post("/retrieval/search", json={"question": "Read-only check"})
        assert resp.status_code == 200
        assert resp.json()["total_results"] == 1

        assert memory_qdrant.count("aristos_chunks_gemini_v2", exact=True).count == before_count
        assert db.get_document("doc-ro") == before_doc
        assert db.get_chunks("doc-ro") == before_chunks


def test_embed_query_rejects_empty_string_and_validates_settings_bounds() -> None:
    with pytest.raises(ValueError, match="empty"):
        embed_query("   ")

    with pytest.raises(ValueError, match="retrieval_min_top_k"):
        Settings(_env_file=None, retrieval_min_top_k=6, retrieval_max_top_k=5)

    with pytest.raises(ValueError, match="retrieval_default_top_k"):
        Settings(
            _env_file=None,
            retrieval_min_top_k=2,
            retrieval_default_top_k=1,
            retrieval_max_top_k=10,
        )


def test_retrieval_excludes_unknown_and_legacy_identities_even_with_matching_dimensions(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path, embedding_dim=1536)
    db = SQLiteDatabase(settings.database_path)
    db.initialize()

    query_vec = [1.0] + [0.0] * 1535
    lower_valid_vec = [0.7, 0.7141428] + [0.0] * 1534

    # Eligible Gemini document with lower score
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-gemini",
        filename="gemini.txt",
        provider="gemini",
        embedding_identity="gemini:gemini-embedding-2:1536",
        chunks=[("Valid Gemini passage", lower_valid_vec, [])],
        dim=1536,
    )

    # Incompatible OpenAI identity with matching 1536 dims and higher score (1.0)
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-openai-same-dim",
        filename="openai.txt",
        provider="openai",
        embedding_identity="openai:text-embedding-3-small:1536",
        chunks=[("Incompatible OpenAI passage", query_vec, [])],
        dim=1536,
    )

    # Unknown / synthetic identity granted under gemini provider with matching 1536 dims
    _seed_indexed_document(
        db=db,
        qdrant=memory_qdrant,
        doc_id="doc-synthetic-id",
        filename="synthetic.txt",
        provider="gemini",
        embedding_identity="synthetic:legacy:1536",
        chunks=[("Synthetic unknown identity passage", query_vec, [])],
        dim=1536,
    )

    # Also seed legacy aristos_chunks collection and ensure it is never queried
    memory_qdrant.create_collection(
        collection_name="aristos_chunks",
        vectors_config=models.VectorParams(size=1536, distance=models.Distance.COSINE),
    )

    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        lambda q, *, settings=None: query_vec,
    )

    app = create_app(settings)
    with TestClient(app) as client:
        # Force incompatible docs to stay 'ready' post-startup to verify retrieval filtering directly
        db.update_document_status("doc-openai-same-dim", "ready")
        db.update_document_status("doc-synthetic-id", "ready")

        resp = client.post(
            "/retrieval/search",
            json={"question": "Find compatible Gemini chunks", "top_k": 5},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["total_results"] == 1
    assert [r["document_id"] for r in body["results"]] == ["doc-gemini"]


def test_retrieval_returns_migrated_document_only_after_gemini_reconsent_and_reindexing(
    tmp_path,
    monkeypatch,
    memory_qdrant,
) -> None:
    settings = _make_settings(tmp_path, embedding_dim=4)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    doc_id = "migrated-doc"
    (settings.upload_dir / f"{doc_id}.txt").write_text(
        "Migrated engineering specification", encoding="utf-8"
    )

    # Pre-seed legacy Day 3 SQLite metadata and legacy aristos_chunks collection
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
            "INSERT INTO documents VALUES (?, 'spec.txt', ?, 'ready')",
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

    monkeypatch.setattr(memory_qdrant, "close", lambda: None)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    query_calls = 0

    def fake_embed_query(q: str, *, settings=None):
        nonlocal query_calls
        query_calls += 1
        return [0.0, 1.0, 0.0, 0.0]

    monkeypatch.setattr("app.retrieval.service.embed_query", fake_embed_query)
    monkeypatch.setattr(
        "app.api.routes.documents.embed_texts",
        lambda texts, *, settings=None, title=None: [[0.0, 1.0, 0.0, 0.0] for _ in texts],
    )

    app = create_app(settings)
    with TestClient(app) as client:
        # Before Gemini re-consent: retrieval returns empty without calling Gemini
        before_resp = client.post(
            "/retrieval/search",
            json={"question": "What is in spec?"},
        )
        assert before_resp.status_code == 200
        assert before_resp.json()["total_results"] == 0
        assert query_calls == 0

        # Explicit Gemini re-consent re-indexes into aristos_chunks_gemini_v2
        consent_resp = client.post(
            f"/documents/{doc_id}/consent",
            json={"granted": True},
        )
        assert consent_resp.status_code == 200
        assert consent_resp.json()["status"] == "ready"

        after_resp = client.post(
            "/retrieval/search",
            json={"question": "What is in spec?"},
        )
        assert after_resp.status_code == 200
        body = after_resp.json()
        assert body["total_results"] == 1
        assert body["results"][0]["document_id"] == doc_id
        assert body["results"][0]["text"] == "Migrated engineering specification"
        assert query_calls == 1
        assert memory_qdrant.collection_exists("aristos_chunks") is True
