"""Tests for Google Gemini Developer API embeddings integration.

All tests mock the google-genai SDK so no live API requests or quota are used.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException, status
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app.core.config import Settings
from app.integrations.gemini import (
    embed_query,
    embed_texts,
    format_document_chunk_for_embedding,
    format_query_for_embedding,
    sanitize_document_title,
    validate_embedding_vector,
)


def _mock_embedding_response(vectors: list[list[float]], *, truncated: bool | None = None):
    return SimpleNamespace(
        embeddings=[SimpleNamespace(values=vec) for vec in vectors],
        truncated=truncated,
    )


def _unit_vec(dim: int, hot_index: int = 0) -> list[float]:
    vec = [0.0] * dim
    vec[hot_index % dim] = 1.0
    return vec


# ---------------------------------------------------------------------------
# Formatting & vector validation
# ---------------------------------------------------------------------------


def test_sanitize_document_title_strips_paths_and_handles_missing() -> None:
    assert sanitize_document_title(None) == "none"
    assert sanitize_document_title("") == "none"
    assert sanitize_document_title("   ") == "none"
    assert sanitize_document_title("..") == "none"
    assert sanitize_document_title("C:\\Users\\alice\\docs\\guide.pdf") == "guide.pdf"
    assert sanitize_document_title("/home/alice/notes/spec.md") == "spec.md"
    assert sanitize_document_title("  FastAPI\n  Guide.pdf  ") == "FastAPI Guide.pdf"


def test_format_document_chunk_and_query_use_gemini_embedding_2_syntax() -> None:
    formatted_doc = format_document_chunk_for_embedding(
        "Chunk body text",
        title="/tmp/secret_dir/architecture.md",
    )
    assert formatted_doc == "title: architecture.md | text: Chunk body text"

    formatted_untitled = format_document_chunk_for_embedding("Body", title=None)
    assert formatted_untitled == "title: none | text: Body"

    formatted_query = format_query_for_embedding("  How does retrieval work? 🚀  ")
    assert formatted_query == "task: question answering | query: How does retrieval work? 🚀"

    with pytest.raises(ValueError, match="empty"):
        format_document_chunk_for_embedding("   ")
    with pytest.raises(ValueError, match="empty"):
        format_query_for_embedding("   ")


@pytest.mark.parametrize(
    ("bad_vec", "expected_fragment"),
    [
        ("not-a-vector", "malformed"),
        ([1.0, 2.0], "dimension mismatch"),
        ([True, 0.0, 0.0, 0.0], "non-numeric"),
        (["bad", 0.0, 0.0, 0.0], "non-numeric"),
        ([float("nan"), 0.0, 0.0, 0.0], "non-finite"),
        ([float("inf"), 0.0, 0.0, 0.0], "non-finite"),
        ([0.0, 0.0, 0.0, 0.0], "zero-norm"),
    ],
)
def test_validate_embedding_vector_rejects_invalid_and_zero_norm_vectors(
    bad_vec,
    expected_fragment,
) -> None:
    with pytest.raises(HTTPException) as exc:
        validate_embedding_vector(bad_vec, 4)
    assert exc.value.status_code == status.HTTP_502_BAD_GATEWAY
    assert expected_fragment in exc.value.detail.lower()


# ---------------------------------------------------------------------------
# SDK contract, separate Content objects, and query embedding
# ---------------------------------------------------------------------------


def test_embed_texts_sends_separate_content_objects_and_closes_client(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    mock_client = MagicMock()
    dim = 1536
    vec0 = _unit_vec(dim, 0)
    vec1 = _unit_vec(dim, 1)
    mock_client.models.embed_content.return_value = _mock_embedding_response([vec0, vec1])

    with patch("app.integrations.gemini.genai.Client", return_value=mock_client) as mock_ctor:
        result = embed_texts(
            ["chunk zero", "chunk one"],
            title="/local/path/guide.pdf",
        )

    assert result == [vec0, vec1]
    assert result[0] != result[1]

    ctor_kwargs = mock_ctor.call_args.kwargs
    assert ctor_kwargs["api_key"] == "test-gemini-key"
    assert ctor_kwargs["vertexai"] is False
    assert ctor_kwargs["http_options"].retry_options.attempts == 1

    call_kwargs = mock_client.models.embed_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-embedding-2"
    contents = call_kwargs["contents"]
    assert isinstance(contents, list) and len(contents) == 2
    assert all(isinstance(item, genai_types.Content) for item in contents)
    assert contents[0].parts[0].text == "title: guide.pdf | text: chunk zero"
    assert contents[1].parts[0].text == "title: guide.pdf | text: chunk one"

    config = call_kwargs["config"]
    assert isinstance(config, genai_types.EmbedContentConfig)
    assert config.output_dimensionality == 1536
    assert config.task_type is None
    assert config.http_options.retry_options.attempts == 1
    assert config.http_options.timeout == 30000
    mock_client.close.assert_called_once()


def test_embed_query_reuses_gemini_integration_and_formats_question(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    mock_client = MagicMock()
    expected = _unit_vec(1536, 3)
    mock_client.models.embed_content.return_value = _mock_embedding_response([expected])

    with patch("app.integrations.gemini.genai.Client", return_value=mock_client):
        vec = embed_query("  What is RAG?  ")

    assert vec == expected
    call_kwargs = mock_client.models.embed_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-embedding-2"
    contents = call_kwargs["contents"]
    assert len(contents) == 1
    assert contents[0].parts[0].text == "task: question answering | query: What is RAG?"
    assert call_kwargs["config"].output_dimensionality == 1536
    assert call_kwargs["config"].task_type is None
    mock_client.close.assert_called_once()


def test_embed_missing_api_key(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(HTTPException) as exc:
        embed_texts(["test"])
    assert exc.value.status_code == status.HTTP_502_BAD_GATEWAY
    assert "Embedding provider unavailable" in exc.value.detail


def test_embed_rejects_aggregated_single_vector_for_multiple_chunks(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    mock_client = MagicMock()
    # Provider erroneously returned 1 aggregated vector for 2 inputs; must fail, never duplicate.
    mock_client.models.embed_content.return_value = _mock_embedding_response(
        [_unit_vec(1536, 0)]
    )

    with (
        patch("app.integrations.gemini.genai.Client", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["chunk a", "chunk b"])

    assert exc.value.status_code == status.HTTP_502_BAD_GATEWAY
    assert "unexpected number of vectors" in exc.value.detail
    mock_client.close.assert_called_once()


def test_embed_dimension_mismatch(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    mock_client = MagicMock()
    mock_client.models.embed_content.return_value = _mock_embedding_response([[1.0] * 10])

    with (
        patch("app.integrations.gemini.genai.Client", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["test"])

    assert exc.value.status_code == status.HTTP_502_BAD_GATEWAY
    assert "dimension mismatch" in exc.value.detail


def test_embed_rejects_truncated_response(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    mock_client = MagicMock()
    mock_client.models.embed_content.return_value = _mock_embedding_response(
        [_unit_vec(1536, 0)],
        truncated=True,
    )

    with (
        patch("app.integrations.gemini.genai.Client", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["test"])

    assert exc.value.status_code == status.HTTP_502_BAD_GATEWAY
    assert "truncated" in exc.value.detail.lower()


# ---------------------------------------------------------------------------
# Timeout, retry, quota, and error handling
# ---------------------------------------------------------------------------


def test_embed_invalid_api_key_fails_without_retrying_and_hides_key(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-secret-do-not-leak")
    settings = Settings(_env_file=None, embedding_dim=4, gemini_max_retries=2)
    mock_client = MagicMock()
    mock_client.models.embed_content.side_effect = genai_errors.ClientError(
        400,
        {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "API key not valid"}},
    )

    with (
        patch("app.integrations.gemini.genai.Client", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["hello"], settings=settings)

    assert exc.value.status_code == status.HTTP_502_BAD_GATEWAY
    assert "authentication failed" in exc.value.detail.lower()
    assert "AIza-secret-do-not-leak" not in exc.value.detail
    assert mock_client.models.embed_content.call_count == 1
    mock_client.close.assert_called_once()


def test_embed_transient_rate_limit_retries_and_succeeds(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    settings = Settings(_env_file=None, embedding_dim=4, gemini_max_retries=2)
    sleeps: list[float] = []
    monkeypatch.setattr("app.integrations.gemini.time.sleep", lambda s: sleeps.append(s))

    mock_client = MagicMock()
    mock_client.models.embed_content.side_effect = [
        genai_errors.ClientError(
            429,
            {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Rate limit exceeded"}},
        ),
        _mock_embedding_response([_unit_vec(4, 2)]),
    ]

    with patch("app.integrations.gemini.genai.Client", return_value=mock_client):
        result = embed_texts(["hello"], settings=settings)

    assert result == [_unit_vec(4, 2)]
    assert mock_client.models.embed_content.call_count == 2
    assert sleeps == [0.25]


def test_embed_transient_rate_limit_exhausted_returns_429(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    settings = Settings(_env_file=None, embedding_dim=4, gemini_max_retries=1)
    monkeypatch.setattr("app.integrations.gemini.time.sleep", lambda _s: None)

    mock_client = MagicMock()
    mock_client.models.embed_content.side_effect = genai_errors.ClientError(
        429,
        {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "RPM limit hit"}},
    )

    with (
        patch("app.integrations.gemini.genai.Client", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["hello"], settings=settings)

    assert exc.value.status_code == status.HTTP_429_TOO_MANY_REQUESTS
    assert mock_client.models.embed_content.call_count == 2


def test_embed_daily_quota_exhausted_does_not_retry(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    settings = Settings(_env_file=None, embedding_dim=4, gemini_max_retries=2)
    mock_client = MagicMock()
    mock_client.models.embed_content.side_effect = genai_errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "message": "Quota exceeded for metric: EmbedContentRequestsPerDayPerProject",
            }
        },
    )

    with (
        patch("app.integrations.gemini.genai.Client", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["hello"], settings=settings)

    assert exc.value.status_code == status.HTTP_429_TOO_MANY_REQUESTS
    assert "quota exhausted" in exc.value.detail.lower()
    assert mock_client.models.embed_content.call_count == 1


def test_embed_timeout_error_returns_504_and_hides_secret(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-secret-do-not-leak")
    settings = Settings(_env_file=None, embedding_dim=4, gemini_max_retries=0)
    mock_client = MagicMock()
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1/models/gemini-embedding-2")
    mock_client.models.embed_content.side_effect = httpx.ReadTimeout("timeout", request=req)

    with (
        patch("app.integrations.gemini.genai.Client", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["test"], settings=settings)

    assert exc.value.status_code == status.HTTP_504_GATEWAY_TIMEOUT
    assert "AIza-secret-do-not-leak" not in exc.value.detail


def test_embed_network_error_returns_502_safely(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-secret-do-not-leak")
    settings = Settings(_env_file=None, embedding_dim=4, gemini_max_retries=0)
    mock_client = MagicMock()
    req = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1/models/gemini-embedding-2")
    mock_client.models.embed_content.side_effect = httpx.ConnectError("dns fail", request=req)

    with (
        patch("app.integrations.gemini.genai.Client", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["test"], settings=settings)

    assert exc.value.status_code == status.HTTP_502_BAD_GATEWAY
    assert "AIza-secret-do-not-leak" not in exc.value.detail


def test_embed_batching_and_millisecond_timeout_config(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    settings = Settings(
        _env_file=None,
        embedding_dim=4,
        gemini_embedding_batch_size=2,
        gemini_timeout_seconds=12.5,
        gemini_max_retries=1,
    )
    mock_client = MagicMock()
    mock_client.models.embed_content.side_effect = [
        _mock_embedding_response([_unit_vec(4, 0), _unit_vec(4, 1)]),
        _mock_embedding_response([_unit_vec(4, 2)]),
    ]

    with patch("app.integrations.gemini.genai.Client", return_value=mock_client):
        result = embed_texts(["a", "b", "c"], settings=settings)

    assert mock_client.models.embed_content.call_count == 2
    first_config = mock_client.models.embed_content.call_args_list[0].kwargs["config"]
    assert first_config.http_options.timeout == 12500
    assert first_config.http_options.retry_options.attempts == 1
    assert result == [_unit_vec(4, 0), _unit_vec(4, 1), _unit_vec(4, 2)]


def test_embed_empty_texts_returns_empty(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert embed_texts([]) == []


def test_embed_budget_exceeded_between_batches_returns_504(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    settings = Settings(
        _env_file=None,
        embedding_dim=4,
        gemini_embedding_batch_size=1,
        gemini_timeout_seconds=30.0,
        gemini_max_retries=2,
        embedding_budget_seconds=10.0,
    )
    observed_timeouts: list[int] = []

    mock_client = MagicMock()

    def fake_embed_content(*, model, contents, config):
        observed_timeouts.append(config.http_options.timeout)
        return _mock_embedding_response([_unit_vec(4, 0)])

    mock_client.models.embed_content.side_effect = fake_embed_content
    times = iter([0.0, 0.0, 8.0, 11.0])
    monkeypatch.setattr("app.integrations.gemini.time.monotonic", lambda: next(times))

    with (
        patch("app.integrations.gemini.genai.Client", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["first", "second"], settings=settings)

    assert exc.value.status_code == status.HTTP_504_GATEWAY_TIMEOUT
    assert "budget exceeded" in exc.value.detail.lower()
    assert observed_timeouts == [10000]


def test_embed_retries_near_deadline_respect_budget(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    settings = Settings(
        _env_file=None,
        embedding_dim=4,
        gemini_embedding_batch_size=2,
        gemini_timeout_seconds=30.0,
        gemini_max_retries=2,
        embedding_budget_seconds=10.0,
    )

    observed_timeouts: list[int] = []
    sleeps: list[float] = []
    calls = 0

    mock_client = MagicMock()

    def flaky_embed_content(*, model, contents, config):
        nonlocal calls
        calls += 1
        observed_timeouts.append(config.http_options.timeout)
        if calls == 1:
            raise genai_errors.ServerError(503, {"error": {"code": 503, "message": "Unavailable"}})
        return _mock_embedding_response([_unit_vec(4, 1)])

    mock_client.models.embed_content.side_effect = flaky_embed_content
    times = iter([0.0, 0.0, 3.0, 3.0, 4.0, 5.0])
    monkeypatch.setattr("app.integrations.gemini.time.monotonic", lambda: next(times))
    monkeypatch.setattr("app.integrations.gemini.time.sleep", lambda s: sleeps.append(s))

    with patch("app.integrations.gemini.genai.Client", return_value=mock_client):
        result = embed_texts(["hello"], settings=settings)

    assert result == [_unit_vec(4, 1)]
    assert observed_timeouts == [10000, 6000]
    assert sleeps == [0.25]

    # When remaining budget after error <= backoff (0.1s <= 0.25s), fail fast with 504
    observed_timeouts.clear()
    times_exhausted = iter([0.0, 0.0, 9.9, 9.9])
    monkeypatch.setattr("app.integrations.gemini.time.monotonic", lambda: next(times_exhausted))

    def always_fail_embed_content(*, model, contents, config):
        observed_timeouts.append(config.http_options.timeout)
        raise genai_errors.ServerError(503, {"error": {"code": 503, "message": "Unavailable"}})

    mock_client.models.embed_content.side_effect = always_fail_embed_content

    with (
        patch("app.integrations.gemini.genai.Client", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["hello"], settings=settings)

    assert exc.value.status_code == status.HTTP_504_GATEWAY_TIMEOUT
    assert len(observed_timeouts) == 1


def test_embed_final_response_arriving_after_deadline_returns_504(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    settings = Settings(
        _env_file=None,
        embedding_dim=4,
        embedding_budget_seconds=10.0,
    )
    mock_client = MagicMock()
    mock_client.models.embed_content.return_value = _mock_embedding_response([_unit_vec(4, 0)])
    times = iter([0.0, 0.0, 12.0])
    monkeypatch.setattr("app.integrations.gemini.time.monotonic", lambda: next(times))

    with (
        patch("app.integrations.gemini.genai.Client", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["hello"], settings=settings)

    assert exc.value.status_code == status.HTTP_504_GATEWAY_TIMEOUT
    assert "budget exceeded" in exc.value.detail.lower()


@pytest.mark.parametrize(
    "bad_response",
    [
        SimpleNamespace(),
        SimpleNamespace(embeddings=None),
        SimpleNamespace(embeddings="not-a-list"),
        SimpleNamespace(embeddings=[SimpleNamespace(values="not-a-vector")]),
        SimpleNamespace(embeddings=[SimpleNamespace()]),
    ],
)
def test_embed_rejects_malformed_response_data(monkeypatch, bad_response) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    settings = Settings(_env_file=None, embedding_dim=4)
    mock_client = MagicMock()
    mock_client.models.embed_content.return_value = bad_response

    with (
        patch("app.integrations.gemini.genai.Client", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["test"], settings=settings)

    assert exc.value.status_code == status.HTTP_502_BAD_GATEWAY
