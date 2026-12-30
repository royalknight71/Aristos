"""Comprehensive offline security, auth, approval, and RAG scope tests for Phase 3B."""

from __future__ import annotations

import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient, models

from app.core.auth import ADMIN_TOKEN_ENV_VAR, AGENT_TOKEN_ENV_VAR
from app.core.config import Settings, get_settings
from app.generation.schemas import INSUFFICIENT_EVIDENCE_ANSWER
from app.main import create_app
from app.policy.egress import DENIED_EGRESS_MESSAGE
from app.storage.database import (
    CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
    SQLiteDatabase,
)

ADMIN_TOKEN = "human-admin-token-0123456789abcdef"
AGENT_TOKEN = "restricted-agent-token-fedcba9876543210"


def _make_settings(tmp_path, **overrides) -> Settings:
    defaults = {
        "_env_file": None,
        "database_path": tmp_path / "aristos.db",
        "upload_dir": tmp_path / "uploads",
        "embedding_dim": 4,
        "chunk_size_tokens": 30,
        "chunk_overlap_tokens": 5,
        "agent_mode": True,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _mock_generation_response(payload: dict) -> SimpleNamespace:
    return SimpleNamespace(
        candidates=[
            SimpleNamespace(
                finish_reason="STOP",
                content=SimpleNamespace(
                    parts=[SimpleNamespace(text=json.dumps(payload), thought=False)]
                ),
            )
        ],
        prompt_feedback=None,
    )


def _seed_ready_doc(
    *,
    db: SQLiteDatabase,
    qdrant: QdrantClient,
    collection_name: str,
    doc_id: str,
    filename: str,
    text: str,
    vector: list[float],
) -> None:
    if not qdrant.collection_exists(collection_name):
        qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=models.VectorParams(
                size=len(vector),
                distance=models.Distance.COSINE,
            ),
        )
    db.insert_document(
        document_id=doc_id,
        original_filename=filename,
        storage_key=f"{doc_id}.txt",
        status="ready",
    )
    db.upsert_consent(
        doc_id,
        True,
        provider="gemini",
        consent_scope=CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
    )
    point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{doc_id}_0"))
    chunk_id = f"{doc_id}_c0"
    identity = f"gemini:gemini-embedding-2:{len(vector)}"
    db.replace_chunks(
        doc_id,
        [
            {
                "id": point_id,
                "chunk_index": 0,
                "chunk_id": chunk_id,
                "page_refs": "[]",
                "embedding_identity": identity,
            }
        ],
        embedding_identity=identity,
    )
    qdrant.upsert(
        collection_name=collection_name,
        points=[
            models.PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "document_id": doc_id,
                    "chunk_id": chunk_id,
                    "chunk_index": 0,
                    "original_filename": filename,
                    "page_refs": [],
                    "text": text,
                    "embedding_identity": identity,
                },
            )
        ],
        wait=True,
    )


@pytest.fixture
def memory_qdrant() -> QdrantClient:
    client = QdrantClient(":memory:")
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def agent_env(monkeypatch):
    monkeypatch.setenv(ADMIN_TOKEN_ENV_VAR, ADMIN_TOKEN)
    monkeypatch.setenv(AGENT_TOKEN_ENV_VAR, AGENT_TOKEN)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _admin_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {ADMIN_TOKEN}"}


def _agent_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {AGENT_TOKEN}"}


# --- Authentication & Agent Mode tests ---


def test_agent_mode_disabled_preserves_standalone_and_blocks_agent_routes(
    tmp_path, monkeypatch, memory_qdrant
) -> None:
    monkeypatch.delenv(ADMIN_TOKEN_ENV_VAR, raising=False)
    monkeypatch.delenv(AGENT_TOKEN_ENV_VAR, raising=False)
    settings = _make_settings(tmp_path, agent_mode=False)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/documents/").status_code == 200
        assert (
            client.post(
                "/agent/ask",
                json={"approval_id": "ap-1", "question": "Port?"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/admin/approvals",
                json={
                    "question": "Port?",
                    "allowed_document_ids": ["doc-1"],
                },
            ).status_code
            == 403
        )


@pytest.mark.parametrize(
    "admin_val,agent_val",
    [
        ("", AGENT_TOKEN),
        (ADMIN_TOKEN, ""),
        ("short", AGENT_TOKEN),
        (ADMIN_TOKEN, "short"),
        (ADMIN_TOKEN, ADMIN_TOKEN),
    ],
)
def test_agent_mode_misconfigured_credentials_fail_closed_with_503(
    tmp_path, monkeypatch, memory_qdrant, admin_val, agent_val
) -> None:
    monkeypatch.setenv(ADMIN_TOKEN_ENV_VAR, admin_val)
    monkeypatch.setenv(AGENT_TOKEN_ENV_VAR, agent_val)
    settings = _make_settings(tmp_path, agent_mode=True)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    app = create_app(settings)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/documents/", headers=_admin_headers()).status_code == 503
        assert (
            client.post(
                "/agent/ask",
                headers=_agent_headers(),
                json={"approval_id": "ap-1", "question": "Port?"},
            ).status_code
            == 503
        )
        assert (
            client.get("/admin/approvals", headers=_admin_headers()).status_code == 503
        )


def test_missing_invalid_and_cross_role_credentials_and_proxy_bypass_blocked(
    tmp_path, monkeypatch, memory_qdrant, agent_env
) -> None:
    settings = _make_settings(tmp_path, agent_mode=True)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    app = create_app(settings)
    with TestClient(app) as client:
        # Unauthenticated health remains ok
        assert client.get("/health").status_code == 200

        # Unauthenticated sensitive legacy endpoints fail 401
        assert client.get("/documents/").status_code == 401
        assert (
            client.post("/retrieval/search", json={"question": "Port?"}).status_code
            == 401
        )
        assert client.post("/chat/ask", json={"question": "Port?"}).status_code == 401
        assert client.delete("/documents/doc-1").status_code == 401
        assert (
            client.post(
                "/agent/ask", json={"approval_id": "ap-1", "question": "Port?"}
            ).status_code
            == 401
        )

        # Invalid tokens fail 401
        bad_headers = {"Authorization": "Bearer wrong-token-value-123456"}
        assert client.get("/documents/", headers=bad_headers).status_code == 401
        assert (
            client.post(
                "/agent/ask",
                headers=bad_headers,
                json={"approval_id": "ap-1", "question": "Port?"},
            ).status_code
            == 401
        )

        # Restricted agent cannot access human-only routes (403)
        assert client.get("/documents/", headers=_agent_headers()).status_code == 403
        assert (
            client.post(
                "/documents/",
                headers=_agent_headers(),
                files={"file": ("a.txt", b"hello", "text/plain")},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/documents/doc-1/consent",
                headers=_agent_headers(),
                json={"granted": True},
            ).status_code
            == 403
        )
        assert (
            client.delete("/documents/doc-1", headers=_agent_headers()).status_code
            == 403
        )
        assert (
            client.post(
                "/retrieval/search",
                headers=_agent_headers(),
                json={"question": "Port?"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/chat/ask",
                headers=_agent_headers(),
                json={"question": "Port?"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/admin/approvals",
                headers=_agent_headers(),
                json={"question": "Port?", "allowed_document_ids": ["doc-1"]},
            ).status_code
            == 403
        )

        # Admin token rejected on agent-only route
        assert (
            client.post(
                "/agent/ask",
                headers=_admin_headers(),
                json={"approval_id": "ap-1", "question": "Port?"},
            ).status_code
            == 403
        )

        # Browser Origin / Vite proxy header bypass attempts fail 403
        for header_name, header_val in (
            ("Origin", "http://127.0.0.1:5173"),
            ("Referer", "http://127.0.0.1:5173/"),
            ("Sec-Fetch-Site", "same-origin"),
            ("X-Forwarded-Host", "127.0.0.1:5173"),
            ("X-Real-IP", "127.0.0.1"),
            ("Via", "1.1 localhost-proxy"),
        ):
            headers = {**_agent_headers(), header_name: header_val}
            assert (
                client.post(
                    "/agent/ask",
                    headers=headers,
                    json={"approval_id": "ap-1", "question": "Port?"},
                ).status_code
                == 403
            )
            admin_proxy = {**_admin_headers(), header_name: header_val}
            assert client.get("/admin/approvals", headers=admin_proxy).status_code == 403

        # Validation failures on /agent/* and /admin/* must not reflect sensitive input
        r_val_agent = client.post(
            "/agent/ask",
            headers=_agent_headers(),
            json={
                "approval_id": "ap-1",
                "question": "SECRET_QUESTION_SHOULD_NOT_ECHO",
                "extra_secret": "SECRET_EXTRA_INPUT_LEAK",
            },
        )
        assert r_val_agent.status_code == 422
        assert "SECRET_EXTRA_INPUT_LEAK" not in r_val_agent.text
        assert "SECRET_QUESTION_SHOULD_NOT_ECHO" not in r_val_agent.text
        assert all("input" not in err for err in r_val_agent.json()["detail"])

        r_val_admin = client.post(
            "/admin/approvals",
            headers=_admin_headers(),
            json={
                "question": "SECRET_ADMIN_QUESTION",
                "allowed_document_ids": ["doc-1"],
                "unexpected": "SECRET_ADMIN_EXTRA",
            },
        )
        assert r_val_admin.status_code == 422
        assert "SECRET_ADMIN_EXTRA" not in r_val_admin.text
        assert "SECRET_ADMIN_QUESTION" not in r_val_admin.text
        assert all("input" not in err for err in r_val_admin.json()["detail"])


# --- Approval lifecycle, anti-replay, and concurrency tests ---


def test_approval_validation_missing_expired_revoked_replayed_wrong_q_and_scope(
    tmp_path, monkeypatch, memory_qdrant, agent_env
) -> None:
    settings = _make_settings(tmp_path, agent_mode=True)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    gemini_calls = 0

    def fail_gemini(*args, **kwargs):
        nonlocal gemini_calls
        gemini_calls += 1
        raise AssertionError("Gemini must not be called on denied approvals")

    monkeypatch.setattr("app.retrieval.service.embed_query", fail_gemini)
    monkeypatch.setattr("app.generation.service.generate_grounded_answer", fail_gemini)

    app = create_app(settings)
    with TestClient(app) as client:
        db: SQLiteDatabase = app.state.database
        _seed_ready_doc(
            db=db,
            qdrant=memory_qdrant,
            collection_name=settings.qdrant_collection,
            doc_id="doc-a",
            filename="gateway.md",
            text="Gateway port 8443.",
            vector=[1.0, 0.0, 0.0, 0.0],
        )
        _seed_ready_doc(
            db=db,
            qdrant=memory_qdrant,
            collection_name=settings.qdrant_collection,
            doc_id="doc-b",
            filename="ledger.txt",
            text="Ledger port 6432.",
            vector=[0.0, 1.0, 0.0, 0.0],
        )

        # 1. Missing approval
        r_missing = client.post(
            "/agent/ask",
            headers=_agent_headers(),
            json={"approval_id": "missing-id", "question": "What port?"},
        )
        assert r_missing.status_code == 403
        assert r_missing.json()["message"] == DENIED_EGRESS_MESSAGE

        # 2. Expired approval
        db.create_agent_approval(
            approval_id="ap-expired",
            operation="chat_ask",
            bound_question="What port?",
            allowed_document_ids=["doc-a"],
            share_generated_answer=True,
            share_source_metadata=False,
            share_source_excerpts=False,
            ttl_seconds=1,
            max_uses=1,
            now_epoch=time.time() - 100.0,
        )
        r_exp = client.post(
            "/agent/ask",
            headers=_agent_headers(),
            json={"approval_id": "ap-expired", "question": "What port?"},
        )
        assert r_exp.status_code == 403

        # 3. Revoked approval
        issue = client.post(
            "/admin/approvals",
            headers=_admin_headers(),
            json={
                "question": "What port?",
                "allowed_document_ids": ["doc-a"],
                "share_generated_answer": True,
            },
        )
        assert issue.status_code == 200
        ap_revoked_id = issue.json()["approval_id"]
        assert (
            client.post(
                f"/admin/approvals/{ap_revoked_id}/revoke",
                headers=_admin_headers(),
            ).status_code
            == 200
        )
        r_rev = client.post(
            "/agent/ask",
            headers=_agent_headers(),
            json={"approval_id": ap_revoked_id, "question": "What port?"},
        )
        assert r_rev.status_code == 403

        # 4. Different question and different document scope
        issue2 = client.post(
            "/admin/approvals",
            headers=_admin_headers(),
            json={
                "question": "What port?",
                "allowed_document_ids": ["doc-a"],
                "share_generated_answer": True,
            },
        )
        assert issue2.status_code == 200
        ap2 = issue2.json()["approval_id"]

        r_wrong_q = client.post(
            "/agent/ask",
            headers=_agent_headers(),
            json={"approval_id": ap2, "question": "Different question?"},
        )
        assert r_wrong_q.status_code == 403

        r_wrong_scope = client.post(
            "/agent/ask",
            headers=_agent_headers(),
            json={
                "approval_id": ap2,
                "question": "What port?",
                "document_ids": ["doc-b"],
            },
        )
        assert r_wrong_scope.status_code == 403

        # 5. Gemini consent alone without agent-sharing consent
        assert (
            client.post(
                "/admin/approvals",
                headers=_admin_headers(),
                json={
                    "question": "What port?",
                    "allowed_document_ids": ["doc-a"],
                    "share_generated_answer": False,
                },
            ).status_code
            == 422
        )
        db.create_agent_approval(
            approval_id="ap-no-share",
            operation="chat_ask",
            bound_question="What port?",
            allowed_document_ids=["doc-a"],
            share_generated_answer=False,
            share_source_metadata=False,
            share_source_excerpts=False,
            ttl_seconds=300,
            max_uses=1,
        )
        r_no_share = client.post(
            "/agent/ask",
            headers=_agent_headers(),
            json={"approval_id": "ap-no-share", "question": "What port?"},
        )
        assert r_no_share.status_code == 403

    assert gemini_calls == 0


def test_concurrent_one_time_approval_and_replay_protection(
    tmp_path, monkeypatch, memory_qdrant, agent_env
) -> None:
    settings = _make_settings(tmp_path, agent_mode=True)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    gen_calls = 0
    gen_lock = threading.Lock()
    barrier = threading.Barrier(2)

    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        lambda q, *, settings=None: [1.0, 0.0, 0.0, 0.0],
    )

    def mock_generate(**kwargs):
        nonlocal gen_calls
        with gen_lock:
            gen_calls += 1
        return json.dumps(
            {
                "status": "answered",
                "statements": [{"text": "Gateway uses 8443.", "source_ids": ["S1"]}],
            }
        )

    monkeypatch.setattr("app.generation.service.generate_grounded_answer", mock_generate)

    app = create_app(settings)
    with TestClient(app) as client:
        db: SQLiteDatabase = app.state.database
        _seed_ready_doc(
            db=db,
            qdrant=memory_qdrant,
            collection_name=settings.qdrant_collection,
            doc_id="doc-a",
            filename="gateway.md",
            text="Gateway port 8443.",
            vector=[1.0, 0.0, 0.0, 0.0],
        )

        ap = client.post(
            "/admin/approvals",
            headers=_admin_headers(),
            json={
                "question": "What port?",
                "allowed_document_ids": ["doc-a"],
                "share_generated_answer": True,
                "max_uses": 1,
            },
        ).json()
        approval_id = ap["approval_id"]

        def _invoke():
            barrier.wait(timeout=5.0)
            return client.post(
                "/agent/ask",
                headers=_agent_headers(),
                json={"approval_id": approval_id, "question": "What port?"},
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(_invoke)
            f2 = pool.submit(_invoke)
            statuses = sorted([f1.result().status_code, f2.result().status_code])

        assert statuses == [200, 403]
        assert gen_calls == 1

        # Subsequent replay also denied without calling Gemini
        replay = client.post(
            "/agent/ask",
            headers=_agent_headers(),
            json={"approval_id": approval_id, "question": "What port?"},
        )
        assert replay.status_code == 403
        assert gen_calls == 1


# --- Retrieval scope, egress levels, TOCTOU revocation, and error sanitization ---


def test_document_scope_and_egress_granularity_enforced(
    tmp_path, monkeypatch, memory_qdrant, agent_env
) -> None:
    settings = _make_settings(tmp_path, agent_mode=True)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)

    seen_prompts: list[str] = []
    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        lambda q, *, settings=None: [1.0, 1.0, 0.0, 0.0],
    )

    def mock_generate(*, system_instruction, user_prompt, response_json_schema, settings=None):
        del system_instruction, response_json_schema, settings
        seen_prompts.append(user_prompt)
        return json.dumps(
            {
                "status": "answered",
                "statements": [{"text": "Gateway port is 8443.", "source_ids": ["S1"]}],
            }
        )

    monkeypatch.setattr("app.generation.service.generate_grounded_answer", mock_generate)

    app = create_app(settings)
    with TestClient(app) as client:
        db: SQLiteDatabase = app.state.database
        _seed_ready_doc(
            db=db,
            qdrant=memory_qdrant,
            collection_name=settings.qdrant_collection,
            doc_id="doc-a",
            filename="gateway.md",
            text="Gateway listens on port 8443.",
            vector=[1.0, 0.0, 0.0, 0.0],
        )
        _seed_ready_doc(
            db=db,
            qdrant=memory_qdrant,
            collection_name=settings.qdrant_collection,
            doc_id="doc-b",
            filename="secret_ledger.txt",
            text="CONFIDENTIAL_LEDGER_SECRET_TOKEN_999",
            vector=[0.0, 1.0, 0.0, 0.0],
        )

        # 1. Answer-only
        ap1 = client.post(
            "/admin/approvals",
            headers=_admin_headers(),
            json={
                "question": "What port?",
                "allowed_document_ids": ["doc-a"],
                "share_generated_answer": True,
                "share_source_metadata": False,
                "share_source_excerpts": False,
            },
        ).json()["approval_id"]

        r1 = client.post(
            "/agent/ask",
            headers=_agent_headers(),
            json={"approval_id": ap1, "question": "What port?"},
        )
        assert r1.status_code == 200
        body1 = r1.json()
        assert body1["decision"] == "answer_only"
        assert "citations" not in body1
        assert "gateway.md" not in json.dumps(body1)
        assert "CONFIDENTIAL_LEDGER_SECRET_TOKEN_999" not in seen_prompts[-1]

        # 2. Metadata-only (no excerpt)
        ap2 = client.post(
            "/admin/approvals",
            headers=_admin_headers(),
            json={
                "question": "What port?",
                "allowed_document_ids": ["doc-a"],
                "share_generated_answer": True,
                "share_source_metadata": True,
                "share_source_excerpts": False,
            },
        ).json()["approval_id"]

        r2 = client.post(
            "/agent/ask",
            headers=_agent_headers(),
            json={"approval_id": ap2, "question": "What port?"},
        )
        assert r2.status_code == 200
        body2 = r2.json()
        assert body2["decision"] == "answer_with_metadata"
        assert len(body2["citations"]) == 1
        assert body2["citations"][0]["document_id"] == "doc-a"
        assert body2["citations"][0]["original_filename"] == "gateway.md"
        assert "excerpt" not in body2["citations"][0]
        assert "Gateway listens on port 8443." not in json.dumps(body2)

        # 3. Excerpts explicitly approved
        ap3 = client.post(
            "/admin/approvals",
            headers=_admin_headers(),
            json={
                "question": "What port?",
                "allowed_document_ids": ["doc-a"],
                "share_generated_answer": True,
                "share_source_metadata": True,
                "share_source_excerpts": True,
            },
        ).json()["approval_id"]

        r3 = client.post(
            "/agent/ask",
            headers=_agent_headers(),
            json={"approval_id": ap3, "question": "What port?"},
        )
        assert r3.status_code == 200
        body3 = r3.json()
        assert body3["decision"] == "answer_with_excerpts"
        assert body3["citations"][0]["excerpt"] == "Gateway listens on port 8443."


def test_revocation_during_generation_and_scope_violation_fail_closed(
    tmp_path, monkeypatch, memory_qdrant, agent_env
) -> None:
    settings = _make_settings(tmp_path, agent_mode=True)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        lambda q, *, settings=None: [1.0, 0.0, 0.0, 0.0],
    )

    app = create_app(settings)
    with TestClient(app) as client:
        db: SQLiteDatabase = app.state.database
        _seed_ready_doc(
            db=db,
            qdrant=memory_qdrant,
            collection_name=settings.qdrant_collection,
            doc_id="doc-a",
            filename="gateway.md",
            text="Gateway listens on port 8443.",
            vector=[1.0, 0.0, 0.0, 0.0],
        )

        ap_id = client.post(
            "/admin/approvals",
            headers=_admin_headers(),
            json={
                "question": "What port?",
                "allowed_document_ids": ["doc-a"],
                "share_generated_answer": True,
                "share_source_metadata": True,
                "share_source_excerpts": True,
            },
        ).json()["approval_id"]

        def revoke_mid_generation(**kwargs):
            db.revoke_agent_approval(ap_id)
            return json.dumps(
                {
                    "status": "answered",
                    "statements": [{"text": "Port 8443.", "source_ids": ["S1"]}],
                }
            )

        monkeypatch.setattr(
            "app.generation.service.generate_grounded_answer",
            revoke_mid_generation,
        )

        r = client.post(
            "/agent/ask",
            headers=_agent_headers(),
            json={"approval_id": ap_id, "question": "What port?"},
        )
        assert r.status_code == 403
        assert "8443" not in r.text
        assert r.json()["message"] == DENIED_EGRESS_MESSAGE

        # Mocked out-of-scope response from answer_question also fails closed
        ap2 = client.post(
            "/admin/approvals",
            headers=_admin_headers(),
            json={
                "question": "What port?",
                "allowed_document_ids": ["doc-a"],
                "share_generated_answer": True,
                "share_source_metadata": True,
            },
        ).json()["approval_id"]

        from app.generation.schemas import ChatAskResponse, Citation

        monkeypatch.setattr(
            "app.api.routes.agent.answer_question",
            lambda *args, **kwargs: ChatAskResponse(
                question="What port?",
                status="answered",
                answer="Unauthorized [S1].",
                citations=[
                    Citation(
                        source_id="S1",
                        document_id="doc-unauthorized",
                        chunk_id="doc-unauthorized_c0",
                        chunk_index=0,
                        original_filename="secret.txt",
                        page_refs=[],
                        excerpt="SECRET",
                    )
                ],
            ),
        )
        r_scope = client.post(
            "/agent/ask",
            headers=_agent_headers(),
            json={"approval_id": ap2, "question": "What port?"},
        )
        assert r_scope.status_code == 403
        assert "SECRET" not in r_scope.text
        assert "doc-unauthorized" not in r_scope.text


def test_insufficient_evidence_and_sanitized_provider_errors(
    tmp_path, monkeypatch, memory_qdrant, agent_env
) -> None:
    settings = _make_settings(tmp_path, agent_mode=True)
    monkeypatch.setattr("app.main.create_qdrant_client", lambda _s: memory_qdrant)
    monkeypatch.setattr(
        "app.retrieval.service.embed_query",
        lambda q, *, settings=None: [1.0, 0.0, 0.0, 0.0],
    )
    monkeypatch.setattr(
        "app.generation.service.generate_grounded_answer",
        lambda **kwargs: json.dumps({"status": "insufficient_evidence", "statements": []}),
    )

    app = create_app(settings)
    with TestClient(app) as client:
        db: SQLiteDatabase = app.state.database
        _seed_ready_doc(
            db=db,
            qdrant=memory_qdrant,
            collection_name=settings.qdrant_collection,
            doc_id="doc-a",
            filename="gateway.md",
            text="Gateway listens on port 8443.",
            vector=[1.0, 0.0, 0.0, 0.0],
        )

        ap1 = client.post(
            "/admin/approvals",
            headers=_admin_headers(),
            json={
                "question": "Redis quorum?",
                "allowed_document_ids": ["doc-a"],
                "share_generated_answer": True,
            },
        ).json()["approval_id"]

        r_insuff = client.post(
            "/agent/ask",
            headers=_agent_headers(),
            json={"approval_id": ap1, "question": "Redis quorum?"},
        )
        assert r_insuff.status_code == 200
        assert r_insuff.json()["status"] == "insufficient_evidence"
        assert r_insuff.json()["answer"] == INSUFFICIENT_EVIDENCE_ANSWER

        # Provider error must not leak secrets or internals
        ap2 = client.post(
            "/admin/approvals",
            headers=_admin_headers(),
            json={
                "question": "What port?",
                "allowed_document_ids": ["doc-a"],
                "share_generated_answer": True,
            },
        ).json()["approval_id"]

        def explode(*args, **kwargs):
            raise RuntimeError("SECRET_GEMINI_KEY_LEAK /uploads/doc-a.txt")

        monkeypatch.setattr("app.api.routes.agent.answer_question", explode)
        r_err = client.post(
            "/agent/ask",
            headers=_agent_headers(),
            json={"approval_id": ap2, "question": "What port?"},
        )
        assert r_err.status_code == 500
        assert "SECRET_GEMINI_KEY_LEAK" not in r_err.text
        assert "doc-a.txt" not in r_err.text
