"""Tests for OpenAI embeddings integration.

We mock the OpenAI SDK to avoid real network calls.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import openai
import pytest
from fastapi import HTTPException, status

from app.core.config import Settings
from app.integrations.openai import embed_texts


# Helper to create a mock response object
class MockEmbeddingItem:
    def __init__(self, embedding):
        self.embedding = embedding


class MockResponse:
    def __init__(self, data):
        self.data = data


def test_embed_texts_success(monkeypatch):
    # Prepare environment
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    # Mock OpenAI client
    mock_client = MagicMock()
    # Expected vectors
    texts = ["hello", "world"]
    dim = 1536
    vectors = [[float(i) for i in range(dim)], [float(i) for i in range(dim)]]
    mock_response = MockResponse([MockEmbeddingItem(v) for v in vectors])
    mock_client.embeddings.create.return_value = mock_response
    # Patch the SDK class to return our mock client
    with patch("openai.OpenAI", return_value=mock_client):
        result = embed_texts(texts)
    assert result == vectors
    mock_client.embeddings.create.assert_called_once_with(
        model="text-embedding-3-small",
        input=texts,
    )


def test_embed_missing_api_key(monkeypatch):
    # Ensure no key
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(HTTPException) as exc:
        embed_texts(["test"])
    assert exc.value.status_code == status.HTTP_502_BAD_GATEWAY
    assert "Embedding provider unavailable" in exc.value.detail


def test_embed_vector_count_mismatch(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    mock_client = MagicMock()
    # Return only one vector for two inputs
    vectors = [[0.0] * 1536]
    mock_response = MockResponse([MockEmbeddingItem(v) for v in vectors])
    mock_client.embeddings.create.return_value = mock_response
    with (
        patch("openai.OpenAI", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["a", "b"])
    assert exc.value.status_code == status.HTTP_502_BAD_GATEWAY
    assert "unexpected number of vectors" in exc.value.detail


def test_embed_dimension_mismatch(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    mock_client = MagicMock()
    # Return a vector with wrong dimension
    vectors = [[0.0] * 10]
    mock_response = MockResponse([MockEmbeddingItem(v) for v in vectors])
    mock_client.embeddings.create.return_value = mock_response
    with (
        patch("openai.OpenAI", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["test"])
    assert exc.value.status_code == status.HTTP_502_BAD_GATEWAY
    assert "dimension mismatch" in exc.value.detail


def test_embed_reorders_out_of_order_indices(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    mock_client = MagicMock()
    vec_0 = [1.0] * 1536
    vec_1 = [2.0] * 1536
    mock_response = MockResponse(
        [
            SimpleNamespace(index=1, embedding=vec_1),
            SimpleNamespace(index=0, embedding=vec_0),
        ]
    )
    mock_client.embeddings.create.return_value = mock_response
    with patch("openai.OpenAI", return_value=mock_client):
        result = embed_texts(["first", "second"])
    assert result == [vec_0, vec_1]


def test_embed_rejects_duplicate_indices(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    mock_client = MagicMock()
    vec = [1.0] * 1536
    mock_response = MockResponse(
        [
            SimpleNamespace(index=0, embedding=vec),
            SimpleNamespace(index=0, embedding=vec),
        ]
    )
    mock_client.embeddings.create.return_value = mock_response
    with (
        patch("openai.OpenAI", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["first", "second"])
    assert exc.value.status_code == status.HTTP_502_BAD_GATEWAY


def test_embed_rejects_non_finite_values(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    mock_client = MagicMock()
    bad_vec = [float("nan")] + [0.0] * 1535
    mock_response = MockResponse([SimpleNamespace(index=0, embedding=bad_vec)])
    mock_client.embeddings.create.return_value = mock_response
    with (
        patch("openai.OpenAI", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["test"])
    assert exc.value.status_code == status.HTTP_502_BAD_GATEWAY


def test_embed_timeout_error_returns_504(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    mock_client = MagicMock()
    req = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    mock_client.embeddings.create.side_effect = openai.APITimeoutError(request=req)
    with (
        patch("openai.OpenAI", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["test"])
    assert exc.value.status_code == status.HTTP_504_GATEWAY_TIMEOUT
    assert "sk-secret-do-not-leak" not in exc.value.detail


def test_embed_provider_api_error_returns_502_safely(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    mock_client = MagicMock()
    req = httpx.Request("POST", "https://api.openai.com/v1/embeddings")
    mock_client.embeddings.create.side_effect = openai.APIConnectionError(request=req)
    with (
        patch("openai.OpenAI", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["test"])
    assert exc.value.status_code == status.HTTP_502_BAD_GATEWAY
    assert "sk-secret-do-not-leak" not in exc.value.detail


def test_embed_batching_and_client_timeout_config(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    settings = Settings(
        _env_file=None,
        embedding_dim=4,
        openai_embedding_batch_size=2,
        openai_timeout_seconds=12.5,
        openai_max_retries=1,
    )
    mock_client = MagicMock()
    mock_client.embeddings.create.side_effect = [
        MockResponse(
            [
                SimpleNamespace(index=0, embedding=[1.0] * 4),
                SimpleNamespace(index=1, embedding=[2.0] * 4),
            ]
        ),
        MockResponse([SimpleNamespace(index=0, embedding=[3.0] * 4)]),
    ]
    with patch("openai.OpenAI", return_value=mock_client) as mock_ctor:
        result = embed_texts(["a", "b", "c"], settings=settings)

    mock_ctor.assert_called_once_with(
        api_key="test-key",
        timeout=12.5,
        max_retries=1,
    )
    assert mock_client.embeddings.create.call_count == 2
    assert result == [[1.0] * 4, [2.0] * 4, [3.0] * 4]


def test_embed_empty_texts_returns_empty(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert embed_texts([]) == []


def test_embed_budget_exceeded_between_batches_returns_504(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    settings = Settings(
        _env_file=None,
        embedding_dim=4,
        openai_embedding_batch_size=1,
        openai_timeout_seconds=30.0,
        openai_max_retries=2,
        embedding_budget_seconds=10.0,
    )

    observed_options: list[tuple[float, int]] = []

    class StubClient:
        def __init__(self) -> None:
            self.embeddings = self

        def with_options(self, *, timeout: float, max_retries: int):
            observed_options.append((timeout, max_retries))
            return self

        def create(self, *, model: str, input: list[str]):
            return MockResponse([SimpleNamespace(index=0, embedding=[1.0] * 4)])

    # Batch 1 runs within budget; by batch 2, monotonic clock is past deadline (10.0s).
    times = iter([0.0, 0.0, 8.0, 11.0])
    monkeypatch.setattr("app.integrations.openai.time.monotonic", lambda: next(times))

    with (
        patch("openai.OpenAI", return_value=StubClient()),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["first", "second"], settings=settings)

    assert exc.value.status_code == status.HTTP_504_GATEWAY_TIMEOUT
    assert "budget exceeded" in exc.value.detail.lower()
    assert observed_options == [(10.0, 0)]


def test_embed_retries_near_deadline_respect_budget_and_disable_sdk_retries(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    settings = Settings(
        _env_file=None,
        embedding_dim=4,
        openai_embedding_batch_size=2,
        openai_timeout_seconds=30.0,
        openai_max_retries=2,
        embedding_budget_seconds=10.0,
    )

    observed_options: list[tuple[float, int]] = []
    sleeps: list[float] = []
    req = httpx.Request("POST", "https://api.openai.com/v1/embeddings")

    class FlakyStubClient:
        def __init__(self) -> None:
            self.calls = 0
            self.embeddings = self

        def with_options(self, *, timeout: float, max_retries: int):
            observed_options.append((timeout, max_retries))
            return self

        def create(self, *, model: str, input: list[str]):
            self.calls += 1
            if self.calls == 1:
                raise openai.APIConnectionError(request=req)
            return MockResponse([SimpleNamespace(index=0, embedding=[2.0] * 4)])

    # Succeeds on retry when remaining budget is 6.0s (timeout capped to 6.0, max_retries=0)
    times = iter([0.0, 0.0, 3.0, 3.0, 4.0, 5.0])
    monkeypatch.setattr("app.integrations.openai.time.monotonic", lambda: next(times))
    monkeypatch.setattr("app.integrations.openai.time.sleep", lambda s: sleeps.append(s))

    with patch("openai.OpenAI", return_value=FlakyStubClient()):
        result = embed_texts(["hello"], settings=settings)

    assert result == [[2.0] * 4]
    assert observed_options == [(10.0, 0), (6.0, 0)]
    assert sleeps == [0.25]

    # When remaining budget after error is <= backoff (0.1s <= 0.25s), fail fast with 504
    observed_options.clear()
    times_exhausted = iter([0.0, 0.0, 9.9, 9.9])
    monkeypatch.setattr(
        "app.integrations.openai.time.monotonic",
        lambda: next(times_exhausted),
    )

    class AlwaysFailClient:
        def __init__(self) -> None:
            self.embeddings = self

        def with_options(self, *, timeout: float, max_retries: int):
            observed_options.append((timeout, max_retries))
            return self

        def create(self, *, model: str, input: list[str]):
            raise openai.APIConnectionError(request=req)

    with (
        patch("openai.OpenAI", return_value=AlwaysFailClient()),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["hello"], settings=settings)

    assert exc.value.status_code == status.HTTP_504_GATEWAY_TIMEOUT
    assert observed_options == [(10.0, 0)]


def test_embed_final_response_arriving_after_deadline_returns_504(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    settings = Settings(
        _env_file=None,
        embedding_dim=4,
        embedding_budget_seconds=10.0,
    )

    class SlowStubClient:
        def __init__(self) -> None:
            self.embeddings = self

        def with_options(self, *, timeout: float, max_retries: int):
            return self

        def create(self, *, model: str, input: list[str]):
            return MockResponse([SimpleNamespace(index=0, embedding=[1.0] * 4)])

    # Start at t=0, response finishes at t=12.0 > 10.0 deadline
    times = iter([0.0, 0.0, 12.0])
    monkeypatch.setattr("app.integrations.openai.time.monotonic", lambda: next(times))

    with (
        patch("openai.OpenAI", return_value=SlowStubClient()),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["hello"], settings=settings)

    assert exc.value.status_code == status.HTTP_504_GATEWAY_TIMEOUT
    assert "budget exceeded" in exc.value.detail.lower()


@pytest.mark.parametrize(
    "bad_response",
    [
        SimpleNamespace(),
        MockResponse(None),
        MockResponse("not-a-list"),
        MockResponse([MockEmbeddingItem("not-a-vector")]),
        MockResponse([SimpleNamespace(index=0, embedding=[1.0] * 4), MockEmbeddingItem([1.0] * 4)]),
    ],
)
def test_embed_rejects_malformed_response_data(monkeypatch, bad_response):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    settings = Settings(_env_file=None, embedding_dim=4)
    mock_client = MagicMock()
    mock_client.embeddings.create.return_value = bad_response

    with (
        patch("openai.OpenAI", return_value=mock_client),
        pytest.raises(HTTPException) as exc,
    ):
        embed_texts(["test"] if isinstance(bad_response, MockResponse) and isinstance(bad_response.data, list) and len(bad_response.data) == 1 else ["a", "b"] if isinstance(bad_response, MockResponse) and isinstance(bad_response.data, list) and len(bad_response.data) == 2 else ["test"], settings=settings)

    assert exc.value.status_code == status.HTTP_502_BAD_GATEWAY
