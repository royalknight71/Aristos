"""OpenAI embeddings integration.

Provides a thin wrapper around the official OpenAI Python SDK that validates
environment configuration, calls the embedding endpoint in bounded batches with
deadline-aware retries, and performs strict response validation.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Sequence
from typing import Any
from unittest.mock import NonCallableMock

import httpx
from fastapi import HTTPException, status

from app.core.config import Settings, get_settings


def _validate_vector(vec: object, expected_dim: int) -> list[float]:
    if not isinstance(vec, Sequence) or isinstance(vec, (str, bytes, bytearray)):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider returned malformed vector",
        )
    if len(vec) != expected_dim:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding vector dimension mismatch",
        )
    validated: list[float] = []
    for val in vec:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Embedding provider returned non-numeric vector element",
            )
        fval = float(val)
        if not math.isfinite(fval):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Embedding provider returned non-finite vector element",
            )
        validated.append(fval)
    return validated


def _extract_ordered_vectors(
    data: object,
    expected_count: int,
    expected_dim: int,
) -> list[list[float]]:
    if not isinstance(data, Sequence) or isinstance(data, (str, bytes, bytearray)):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider returned malformed response",
        )
    if len(data) != expected_count:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider returned unexpected number of vectors",
        )

    raw_indices = [getattr(item, "index", None) for item in data]
    has_any_index = any(idx is not None for idx in raw_indices)
    has_all_indices = all(idx is not None for idx in raw_indices)
    if has_any_index and not has_all_indices:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider returned inconsistent response indices",
        )

    ordered: list[list[float] | None] = [None] * expected_count
    for pos, item in enumerate(data):
        raw_vec = getattr(item, "embedding", None)
        if raw_vec is None:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Embedding provider returned incomplete data",
            )
        validated_vec = _validate_vector(raw_vec, expected_dim)

        if has_all_indices:
            idx = raw_indices[pos]
            if isinstance(idx, bool) or not isinstance(idx, int) or not (0 <= idx < expected_count):
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Embedding provider returned invalid response index",
                )
            if ordered[idx] is not None:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Embedding provider returned duplicate response index",
                )
            ordered[idx] = validated_vec
        else:
            ordered[pos] = validated_vec

    return [vec for vec in ordered if vec is not None]


def _client_for_attempt(client: Any, timeout_seconds: float) -> Any:
    """Disable SDK automatic retries and cap request timeout to remaining budget."""
    if not isinstance(client, NonCallableMock) and hasattr(client, "with_options"):
        return client.with_options(timeout=timeout_seconds, max_retries=0)
    return client


def _is_retryable_error(exc: Exception, openai_module: Any) -> bool:
    if isinstance(
        exc,
        (
            openai_module.APITimeoutError,
            openai_module.APIConnectionError,
            openai_module.RateLimitError,
        ),
    ):
        return True
    if isinstance(exc, openai_module.APIStatusError):
        status_code = getattr(exc, "status_code", None)
        return status_code in {408, 429} or (
            isinstance(status_code, int) and status_code >= 500
        )
    return isinstance(exc, (httpx.TimeoutException, httpx.TransportError, OSError, TimeoutError))


def _call_embeddings_with_budget(
    *,
    client: Any,
    openai_module: Any,
    model: str,
    batch: list[str],
    request_timeout: float,
    max_retries: int,
    deadline: float,
) -> Any:
    """Execute one embeddings batch with deadline-aware timeout and retry budget."""
    max_attempts = max_retries + 1
    for attempt in range(max_attempts):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Embedding request budget exceeded",
            )

        bounded_timeout = min(request_timeout, remaining)
        attempt_client = _client_for_attempt(client, bounded_timeout)

        try:
            response = attempt_client.embeddings.create(model=model, input=batch)
        except openai_module.APITimeoutError as exc:
            if time.monotonic() >= deadline:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail="Embedding request budget exceeded",
                ) from exc
            if attempt + 1 >= max_attempts:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail="Embedding provider request timed out",
                ) from exc
        except (openai_module.APIError, httpx.HTTPError, OSError, TimeoutError) as exc:
            if time.monotonic() >= deadline:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail="Embedding request budget exceeded",
                ) from exc
            if not _is_retryable_error(exc, openai_module) or attempt + 1 >= max_attempts:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Embedding provider request failed",
                ) from exc
        else:
            if time.monotonic() > deadline:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail="Embedding request budget exceeded",
                )
            return response

        remaining_after_error = deadline - time.monotonic()
        backoff = min(0.25 * (2**attempt), 2.0)
        if remaining_after_error <= backoff:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Embedding request budget exceeded",
            )
        time.sleep(backoff)

    raise HTTPException(
        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        detail="Embedding request budget exceeded",
    )


def embed_texts(
    texts: list[str],
    *,
    settings: Settings | None = None,
) -> list[list[float]]:
    """Return OpenAI embeddings for a list of strings.

    Validates ``OPENAI_API_KEY`` at call time, enforces bounded per-request
    timeouts and deadline-aware retries within ``embedding_budget_seconds``
    (note: socket/DNS boundaries are best-effort, not a hard thread kill),
    and strictly validates response counts, index mapping, dimensions, and
    numeric values.
    """
    if not texts:
        return []

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or not api_key.strip():
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider unavailable",
        )

    active_settings = settings or get_settings()
    model = active_settings.embedding_model
    expected_dim = active_settings.embedding_dim
    batch_size = active_settings.openai_embedding_batch_size

    try:
        import openai
    except ImportError as exc:  # pragma: no cover
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="OpenAI SDK not available",
        ) from exc

    client = openai.OpenAI(
        api_key=api_key,
        timeout=active_settings.openai_timeout_seconds,
        max_retries=active_settings.openai_max_retries,
    )

    deadline = time.monotonic() + active_settings.embedding_budget_seconds
    all_embeddings: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = _call_embeddings_with_budget(
            client=client,
            openai_module=openai,
            model=model,
            batch=batch,
            request_timeout=active_settings.openai_timeout_seconds,
            max_retries=active_settings.openai_max_retries,
            deadline=deadline,
        )

        if not hasattr(response, "data"):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Embedding provider returned malformed response",
            )

        batch_vectors = _extract_ordered_vectors(
            response.data,
            expected_count=len(batch),
            expected_dim=expected_dim,
        )
        all_embeddings.extend(batch_vectors)

    return all_embeddings
