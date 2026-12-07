"""Google Gemini Developer API integration for embeddings and grounded generation.

Provides focused wrappers around the official ``google-genai`` SDK for
synchronous document/query embeddings (``gemini-embedding-2``) and structured
grounded answer generation (``gemini-3.5-flash-lite``). Enforces runtime
``GEMINI_API_KEY`` lookup, Developer API configuration (``vertexai=False``),
bounded request timeouts and deadline-aware retries, strict response validation,
client resource cleanup, and sanitized error reporting.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Sequence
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


def _classify_api_error(
    exc: genai_errors.APIError,
    *,
    provider_label: str = "Embedding provider",
) -> tuple[bool, HTTPException]:
    """Return ``(is_retryable, sanitized_http_exception)`` for a Gemini API error."""
    if _is_auth_error(exc):
        return (
            False,
            HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"{provider_label} authentication failed",
            ),
        )

    if _is_rate_limit_error(exc):
        if _is_daily_or_hard_quota_exhausted(exc):
            return (
                False,
                HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"{provider_label} quota exhausted; please try again later",
                ),
            )
        return (
            True,
            HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"{provider_label} rate limit exceeded; please retry shortly",
            ),
        )

    code = getattr(exc, "code", None)
    status_name = str(getattr(exc, "status", "") or "").upper()
    if code in {408, 504} or status_name == "DEADLINE_EXCEEDED":
        return (
            True,
            HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=f"{provider_label} request timed out",
            ),
        )

    if code == 404 or status_name == "NOT_FOUND":
        return (
            False,
            HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"{provider_label} model unavailable",
            ),
        )

    if (isinstance(code, int) and code >= 500) or isinstance(
        exc, genai_errors.ServerError
    ):
        return (
            True,
            HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"{provider_label} request failed",
            ),
        )

    if isinstance(code, int) and 400 <= code < 500:
        return (
            False,
            HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"{provider_label} rejected request",
            ),
        )

    return (
        False,
        HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"{provider_label} request failed",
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


def _execute_with_budget(
    *,
    operation: Callable[[int], Any],
    request_timeout: float,
    max_retries: int,
    deadline: float,
    provider_label: str,
    budget_label: str,
) -> Any:
    """Execute one synchronous Gemini SDK call with deadline-aware retries."""
    max_attempts = max_retries + 1
    for attempt in range(max_attempts):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=f"{budget_label} request budget exceeded",
            )

        bounded_timeout = min(request_timeout, remaining)
        timeout_ms = max(1, math.ceil(bounded_timeout * 1000))

        try:
            response = operation(timeout_ms)
        except genai_errors.APIError as exc:
            if time.monotonic() >= deadline:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail=f"{budget_label} request budget exceeded",
                ) from exc
            retryable, mapped_exc = _classify_api_error(
                exc, provider_label=provider_label
            )
            if not retryable or attempt + 1 >= max_attempts:
                raise mapped_exc from exc
        except (httpx.TimeoutException, TimeoutError) as exc:
            if time.monotonic() >= deadline:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail=f"{budget_label} request budget exceeded",
                ) from exc
            if attempt + 1 >= max_attempts:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail=f"{provider_label} request timed out",
                ) from exc
        except (httpx.TransportError, OSError) as exc:
            if time.monotonic() >= deadline:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail=f"{budget_label} request budget exceeded",
                ) from exc
            if attempt + 1 >= max_attempts:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail=f"{provider_label} network request failed",
                ) from exc
        else:
            if time.monotonic() > deadline:
                raise HTTPException(
                    status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                    detail=f"{budget_label} request budget exceeded",
                )
            return response

        remaining_after_error = deadline - time.monotonic()
        backoff = min(0.25 * (2**attempt), 2.0)
        if remaining_after_error <= backoff:
            raise HTTPException(
                status_code=status.HTTP_504_GATEWAY_TIMEOUT,
                detail=f"{budget_label} request budget exceeded",
            )
        time.sleep(backoff)

    raise HTTPException(
        status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        detail=f"{budget_label} request budget exceeded",
    )


def _create_developer_client(provider_label: str) -> Any:
    """Create a Gemini Developer API client using ``GEMINI_API_KEY`` at call time."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or not api_key.strip():
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"{provider_label} unavailable",
        )

    return genai.Client(
        api_key=api_key,
        vertexai=False,
        http_options=genai_types.HttpOptions(
            retry_options=genai_types.HttpRetryOptions(attempts=1),
        ),
    )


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

    def _invoke(timeout_ms: int) -> Any:
        config = genai_types.EmbedContentConfig(
            output_dimensionality=expected_dim,
            http_options=genai_types.HttpOptions(
                timeout=timeout_ms,
                retry_options=genai_types.HttpRetryOptions(attempts=1),
            ),
        )
        return client.models.embed_content(
            model=model,
            contents=contents,
            config=config,
        )

    return _execute_with_budget(
        operation=_invoke,
        request_timeout=request_timeout,
        max_retries=max_retries,
        deadline=deadline,
        provider_label="Embedding provider",
        budget_label="Embedding",
    )


def _embed_formatted_inputs(
    formatted_texts: list[str],
    *,
    settings: Settings | None = None,
) -> list[list[float]]:
    if not formatted_texts:
        return []

    client = _create_developer_client("Embedding provider")

    active_settings = settings or get_settings()
    model = active_settings.embedding_model
    expected_dim = active_settings.embedding_dim
    batch_size = active_settings.gemini_embedding_batch_size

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


_BLOCKED_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "MODEL_ARMOR",
        "IMAGE_SAFETY",
        "IMAGE_PROHIBITED_CONTENT",
    }
)


def _normalize_enum_name(value: object) -> str | None:
    if value is None:
        return None
    name = getattr(value, "name", None)
    if isinstance(name, str) and name:
        return name.upper()
    raw_value = getattr(value, "value", None)
    if isinstance(raw_value, str) and raw_value:
        return raw_value.upper()
    text = str(value).strip()
    if not text:
        return None
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text.upper()


def _resolve_thinking_level(level_name: str) -> genai_types.ThinkingLevel:
    mapping = {
        "minimal": genai_types.ThinkingLevel.MINIMAL,
        "low": genai_types.ThinkingLevel.LOW,
        "medium": genai_types.ThinkingLevel.MEDIUM,
        "high": genai_types.ThinkingLevel.HIGH,
    }
    normalized = level_name.strip().lower()
    if normalized not in mapping:
        raise ValueError(f"Unsupported generation_thinking_level: {level_name}")
    return mapping[normalized]


def _extract_generated_json_text(
    response: object,
    *,
    max_output_chars: int,
) -> str:
    """Validate candidate finish status and extract non-thought JSON text."""
    if response is None:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Generation provider returned empty response",
        )

    prompt_feedback = getattr(response, "prompt_feedback", None)
    if prompt_feedback is not None:
        block_reason = _normalize_enum_name(getattr(prompt_feedback, "block_reason", None))
        if block_reason and block_reason != "BLOCK_REASON_UNSPECIFIED":
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Generation provider blocked the request",
            )

    candidates = getattr(response, "candidates", None)
    if (
        not isinstance(candidates, Sequence)
        or isinstance(candidates, (str, bytes, bytearray))
        or len(candidates) == 0
    ):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Generation provider returned no candidates",
        )

    primary = candidates[0]
    finish_reason = _normalize_enum_name(getattr(primary, "finish_reason", None))
    if finish_reason == "MAX_TOKENS":
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Generation provider response was truncated",
        )
    if finish_reason in _BLOCKED_FINISH_REASONS:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Generation provider blocked the response",
        )
    if finish_reason not in {None, "STOP", "FINISH_REASON_UNSPECIFIED"}:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Generation provider returned incomplete response",
        )

    content = getattr(primary, "content", None)
    raw_text: str | None = None
    if content is not None:
        parts = getattr(content, "parts", None)
        if not isinstance(parts, Sequence) or isinstance(parts, (str, bytes, bytearray)):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Generation provider returned malformed content",
            )
        text_chunks: list[str] = []
        for part in parts:
            if getattr(part, "thought", None) is True:
                continue
            part_text = getattr(part, "text", None)
            if isinstance(part_text, str):
                text_chunks.append(part_text)
        raw_text = "".join(text_chunks)
    else:
        fallback_text = getattr(response, "text", None)
        if isinstance(fallback_text, str):
            raw_text = fallback_text

    if raw_text is None or not raw_text.strip():
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Generation provider returned empty output",
        )

    if len(raw_text) > max_output_chars:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Generation provider response exceeded size limit",
        )

    return raw_text


def generate_grounded_answer(
    *,
    system_instruction: str,
    user_prompt: str,
    response_json_schema: dict[str, Any],
    settings: Settings | None = None,
) -> str:
    """Call Gemini Developer API synchronously for schema-constrained JSON output.

    Reads ``GEMINI_API_KEY`` at operation time, disables external tools/search,
    enforces bounded per-request timeouts and budget-aware retries, validates
    candidate completion/blocking state, and never logs prompts, answers, or keys.
    """
    if not system_instruction.strip():
        raise ValueError("system_instruction must not be empty")
    if not user_prompt.strip():
        raise ValueError("user_prompt must not be empty")

    active_settings = settings or get_settings()
    client = _create_developer_client("Generation provider")
    deadline = time.monotonic() + active_settings.generation_budget_seconds
    thinking_level = _resolve_thinking_level(active_settings.generation_thinking_level)
    contents = [
        genai_types.Content(
            role="user",
            parts=[genai_types.Part.from_text(text=user_prompt)],
        )
    ]

    try:

        def _invoke(timeout_ms: int) -> Any:
            config = genai_types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=active_settings.generation_temperature,
                max_output_tokens=active_settings.generation_max_output_tokens,
                response_mime_type="application/json",
                response_json_schema=response_json_schema,
                thinking_config=genai_types.ThinkingConfig(
                    thinking_level=thinking_level,
                ),
                http_options=genai_types.HttpOptions(
                    timeout=timeout_ms,
                    retry_options=genai_types.HttpRetryOptions(attempts=1),
                ),
            )
            return client.models.generate_content(
                model=active_settings.generation_model,
                contents=contents,
                config=config,
            )

        response = _execute_with_budget(
            operation=_invoke,
            request_timeout=active_settings.generation_timeout_seconds,
            max_retries=active_settings.generation_max_retries,
            deadline=deadline,
            provider_label="Generation provider",
            budget_label="Generation",
        )
    finally:
        if hasattr(client, "close"):
            client.close()

    max_output_chars = max(active_settings.generation_max_output_tokens * 16, 32768)
    return _extract_generated_json_text(response, max_output_chars=max_output_chars)
