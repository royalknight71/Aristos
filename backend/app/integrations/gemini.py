"""Google Gemini Developer API embeddings integration.

Provides a focused wrapper around the official ``google-genai`` SDK for
synchronous document and query embeddings using ``gemini-embedding-2``.
Enforces runtime ``GEMINI_API_KEY`` lookup, separate ``Content`` objects per
input to avoid embedding aggregation, model-specific asymmetric task
formatting, bounded request timeouts and deadline-aware retries, strict vector
validation, and sanitized error reporting.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Sequence
from pathlib import PurePosixPath, PureWindowsPath
from typing import Any

import httpx
from fastapi import HTTPException, status
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from app.core.config import Settings, get_settings

_MAX_TITLE_CHARS = 120


def sanitize_document_title(title: str | None) -> str:
    """Return a clean non-sensitive document title or ``'none'``.

    Strips POSIX and Windows path prefixes so local filesystem directories are
    never transmitted to the external embedding provider.
    """
    if not isinstance(title, str):
        return "none"
    basename = PureWindowsPath(title).name
    basename = PurePosixPath(basename).name
    cleaned = " ".join(basename.split()).strip()
    if not cleaned or cleaned in {".", ".."}:
        return "none"
    if len(cleaned) > _MAX_TITLE_CHARS:
        cleaned = cleaned[:_MAX_TITLE_CHARS].rstrip()
    return cleaned or "none"


def format_document_chunk_for_embedding(
    chunk_text: str,
    *,
    title: str | None = None,
) -> str:
    """Format a document chunk for ``gemini-embedding-2`` asymmetric retrieval."""
    if not isinstance(chunk_text, str) or not chunk_text.strip():
        raise ValueError("Chunk text must not be empty")
    safe_title = sanitize_document_title(title)
    return f"title: {safe_title} | text: {chunk_text}"


def format_query_for_embedding(question: str) -> str:
    """Format a user question for ``gemini-embedding-2`` question answering."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty")
    return f"task: question answering | query: {question.strip()}"


def validate_embedding_vector(vec: object, expected_dim: int) -> list[float]:
    """Validate dimension, finite numeric types, and non-zero norm for a vector."""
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
    norm_sq = 0.0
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
        norm_sq += fval * fval
        validated.append(fval)

    if not math.isfinite(norm_sq) or norm_sq <= 0.0:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider returned zero-norm vector",
        )
    return validated


def _extract_embedding_vectors(
    response: object,
    *,
    expected_count: int,
    expected_dim: int,
) -> list[list[float]]:
    if getattr(response, "truncated", None) is True:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider truncated input",
        )

    embeddings = getattr(response, "embeddings", None)
    if not isinstance(embeddings, Sequence) or isinstance(
        embeddings, (str, bytes, bytearray)
    ):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider returned malformed response",
        )
    if len(embeddings) != expected_count:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider returned unexpected number of vectors",
        )

    vectors: list[list[float]] = []
    for item in embeddings:
        raw_values = getattr(item, "values", None)
        if raw_values is None:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Embedding provider returned incomplete data",
            )
        vectors.append(validate_embedding_vector(raw_values, expected_dim))
    return vectors


def _error_text_lower(exc: genai_errors.APIError) -> str:
    message = getattr(exc, "message", "") or ""
    details = getattr(exc, "details", "") or ""
    status_name = getattr(exc, "status", "") or ""
    return f"{status_name} {message} {details}".lower()


def _is_auth_error(exc: genai_errors.APIError) -> bool:
    code = getattr(exc, "code", None)
    status_name = str(getattr(exc, "status", "") or "").upper()
    text = _error_text_lower(exc)
    return (
        code in {401, 403}
        or status_name in {"UNAUTHENTICATED", "PERMISSION_DENIED"}
        or "api key not valid" in text
        or "api_key_invalid" in text
    )


def _is_rate_limit_error(exc: genai_errors.APIError) -> bool:
    code = getattr(exc, "code", None)
    status_name = str(getattr(exc, "status", "") or "").upper()
    return code == 429 or status_name == "RESOURCE_EXHAUSTED"


def _is_daily_or_hard_quota_exhausted(exc: genai_errors.APIError) -> bool:
    text = _error_text_lower(exc)
    daily_markers = (
        "perday",
        "per_day",
        "per day",
        "daily",
        "requestsperday",
        "limit: 0",
        "free_tier_requests",
    )
    if any(marker in text for marker in daily_markers):
        return True
    return "quota" in text and "day" in text


def _classify_api_error(exc: genai_errors.APIError) -> tuple[bool, HTTPException]:
    """Return ``(is_retryable, sanitized_http_exception)`` for a Gemini API error."""
    if _is_auth_error(exc):
        return (
            False,
            HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Embedding provider authentication failed",
            ),
        )

    if _is_rate_limit_error(exc):
        if _is_daily_or_hard_quota_exhausted(exc):
            return (
                False,
                HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Embedding provider quota exhausted; please try again later",
                ),
            )
        return (
            True,
            HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Embedding provider rate limit exceeded; please retry shortly",
            ),
        )

    code = getattr(exc, "code", None)
    status_name = str(getattr(exc, "status", "") or "").upper()
    if code in {408, 504} or status_name == "DEADLINE_EXCEEDED":
        return (
            True,
            HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Embedding provider request timed out",
            ),
        )

    if (isinstance(code, int) and code >= 500) or isinstance(
        exc, genai_errors.ServerError
    ):
        return (
            True,
            HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Embedding provider request failed",
            ),
        )

    if isinstance(code, int) and 400 <= code < 500:
        return (
            False,
            HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Embedding provider rejected request",
            ),
        )

    return (
        False,
        HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider request failed",
        ),
    )


def _build_content_items(formatted_texts: list[str]) -> list[genai_types.Content]:
    """Wrap each formatted text in its own ``Content`` so Gemini returns separate vectors."""
    return [
        genai_types.Content(
            parts=[genai_types.Part.from_text(text=item)],
        )
        for item in formatted_texts
    ]


def _call_embed_content_with_budget(
    *,
    client: Any,
    model: str,
    contents: list[genai_types.Content],
    expected_dim: int,
    request_timeout: float,
    max_retries: int,
    deadline: float,
) -> Any:
    """Execute one synchronous ``embed_content`` batch within the request deadline."""
    max_attempts = max_retries + 1
    for attempt in range(max_attempts):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail="Embedding request budget exceeded",
            )

        bounded_timeout = min(request_timeout, remaining)
        timeout_ms = max(1, math.ceil(bounded_timeout * 1000))
        config = genai_types.EmbedContentConfig(
            output_dimensionality=expected_dim,
            http_options=genai_types.HttpOptions(
                timeout=timeout_ms,
                retry_options=genai_types.HttpRetryOptions(attempts=1),
            ),
        )

        try:
            response = client.models.embed_content(
                model=model,
                contents=contents,
                config=config,
            )
        except genai_errors.APIError as exc:
            if time.monotonic() >= deadline:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail="Embedding request budget exceeded",
                ) from exc
            retryable, mapped_exc = _classify_api_error(exc)
            if not retryable or attempt + 1 >= max_attempts:
                raise mapped_exc from exc
        except (httpx.TimeoutException, TimeoutError) as exc:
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
        except (httpx.TransportError, OSError) as exc:
            if time.monotonic() >= deadline:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail="Embedding request budget exceeded",
                ) from exc
            if attempt + 1 >= max_attempts:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Embedding provider network request failed",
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


def _embed_formatted_inputs(
    formatted_texts: list[str],
    *,
    settings: Settings | None = None,
) -> list[list[float]]:
    if not formatted_texts:
        return []

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider unavailable",
        )

    active_settings = settings or get_settings()
    model = active_settings.embedding_model
    expected_dim = active_settings.embedding_dim
    batch_size = active_settings.gemini_embedding_batch_size

    client = genai.Client(
        api_key=api_key,
        vertexai=False,
        http_options=genai_types.HttpOptions(
            retry_options=genai_types.HttpRetryOptions(attempts=1),
        ),
    )

    deadline = time.monotonic() + active_settings.embedding_budget_seconds
    all_embeddings: list[list[float]] = []

    try:
        for start in range(0, len(formatted_texts), batch_size):
            batch_texts = formatted_texts[start : start + batch_size]
            batch_contents = _build_content_items(batch_texts)
            response = _call_embed_content_with_budget(
                client=client,
                model=model,
                contents=batch_contents,
                expected_dim=expected_dim,
                request_timeout=active_settings.gemini_timeout_seconds,
                max_retries=active_settings.gemini_max_retries,
                deadline=deadline,
            )
            batch_vectors = _extract_embedding_vectors(
                response,
                expected_count=len(batch_texts),
                expected_dim=expected_dim,
            )
            all_embeddings.extend(batch_vectors)
    finally:
        if hasattr(client, "close"):
            client.close()

    return all_embeddings


def embed_texts(
    texts: list[str],
    *,
    settings: Settings | None = None,
    title: str | None = None,
) -> list[list[float]]:
    """Return separate Gemini embeddings for a list of document chunk strings."""
    if not texts:
        return []

    formatted = [
        format_document_chunk_for_embedding(chunk_text, title=title)
        for chunk_text in texts
    ]
    return _embed_formatted_inputs(formatted, settings=settings)


def embed_query(
    question: str,
    *,
    settings: Settings | None = None,
) -> list[float]:
    """Embed a single validated user question via the shared Gemini integration.

    Never logs question contents, embedding vectors, or credentials.
    """
    formatted_query = format_query_for_embedding(question)
    active_settings = settings or get_settings()
    vectors = _embed_formatted_inputs([formatted_query], settings=active_settings)
    if not isinstance(vectors, list) or len(vectors) != 1:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Embedding provider returned unexpected number of query vectors",
        )
    return validate_embedding_vector(vectors[0], active_settings.embedding_dim)
