from collections.abc import Sequence
from functools import lru_cache

import tiktoken

from app.core.config import get_settings
from app.ingestion.extractor import ExtractedPage


@lru_cache(maxsize=4)
def _get_encoder(encoding_name: str = "cl100k_base") -> tiktoken.Encoding:
    return tiktoken.get_encoding(encoding_name)


def _resolve_encoding(encoding_name: str | None) -> str:
    return encoding_name or get_settings().tokenizer_encoding


def validate_chunk_params(max_tokens: int, overlap: int) -> None:
    """Validate chunk size and overlap configuration."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if overlap < 0:
        raise ValueError("overlap cannot be negative")
    if overlap >= max_tokens:
        raise ValueError("overlap must be smaller than max_tokens")


def count_tokens(text: str, *, encoding_name: str | None = None) -> int:
    """Count tokens using the configured tiktoken encoding without failing on special-token text."""
    if not text:
        return 0
    enc = _get_encoder(_resolve_encoding(encoding_name))
    return len(enc.encode(text, disallowed_special=()))


def _normalize_segments(
    source: str | Sequence[ExtractedPage | tuple[int | None, str]],
) -> list[tuple[int | None, str]]:
    if isinstance(source, str):
        return [(None, source)]
    segments: list[tuple[int | None, str]] = []
    for item in source:
        if isinstance(item, ExtractedPage):
            segments.append((item.page_number, item.text))
        else:
            page_num, page_text = item
            segments.append((page_num, page_text))
    return segments


def _encode_segments(
    source: str | Sequence[ExtractedPage | tuple[int | None, str]],
    enc: tiktoken.Encoding,
) -> tuple[list[int], list[int]]:
    segments = _normalize_segments(source)
    all_tokens: list[int] = []
    token_pages: list[int] = []
    prev_ended_with_space = True

    for page_num, page_text in segments:
        if not page_text:
            continue
        if (
            all_tokens
            and not prev_ended_with_space
            and not page_text[0].isspace()
        ):
            sep_tokens = enc.encode("\n", disallowed_special=())
            all_tokens.extend(sep_tokens)
            token_pages.extend([-1] * len(sep_tokens))

        page_tokens = enc.encode(page_text, disallowed_special=())
        all_tokens.extend(page_tokens)
        page_marker = page_num if page_num is not None else -1
        token_pages.extend([page_marker] * len(page_tokens))
        prev_ended_with_space = page_text[-1].isspace()

    return all_tokens, token_pages


def validate_token_limit(
    source: str | Sequence[ExtractedPage | tuple[int | None, str]],
    *,
    max_tokens: int | None = None,
    encoding_name: str | None = None,
) -> int:
    """Count total tokens across structured segments and reject documents exceeding max_tokens."""
    settings = get_settings()
    limit = settings.max_normalized_text_tokens if max_tokens is None else max_tokens
    if limit <= 0:
        raise ValueError("max_tokens limit must be positive")
    enc = _get_encoder(_resolve_encoding(encoding_name))
    all_tokens, _ = _encode_segments(source, enc)
    total = len(all_tokens)
    if total > limit:
        raise ValueError(
            f"Extracted text exceeds maximum allowed token limit of {limit}"
        )
    return total


def _is_utf8_continuation_start(enc: tiktoken.Encoding, token: int) -> bool:
    token_bytes = enc.decode_single_token_bytes(token)
    return bool(token_bytes) and (token_bytes[0] & 0xC0) == 0x80


def _find_valid_chunk_end(
    enc: tiktoken.Encoding,
    all_tokens: list[int],
    start: int,
    max_end: int,
    max_tokens: int,
) -> tuple[int, str]:
    total = len(all_tokens)
    candidate_end = max_end
    while candidate_end > start:
        if candidate_end < total and _is_utf8_continuation_start(enc, all_tokens[candidate_end]):
            candidate_end -= 1
            continue
        raw_bytes = enc.decode_bytes(all_tokens[start:candidate_end])
        try:
            chunk_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            candidate_end -= 1
            continue
        if len(enc.encode(chunk_text, disallowed_special=())) <= max_tokens:
            return candidate_end, chunk_text
        candidate_end -= 1

    raise ValueError(
        "max_tokens is too small to decode a complete UTF-8 character without corruption"
    )


def _find_next_start(
    enc: tiktoken.Encoding,
    all_tokens: list[int],
    prev_start: int,
    chunk_end: int,
    overlap: int,
) -> int:
    target = max(prev_start + 1, chunk_end - overlap)
    # Prefer stepping backward from target to avoid dropping overlap tokens, while guaranteeing > prev_start.
    candidate = target
    while candidate > prev_start + 1 and _is_utf8_continuation_start(enc, all_tokens[candidate]):
        candidate -= 1
    if not _is_utf8_continuation_start(enc, all_tokens[candidate]):
        return candidate

    # If backing up hit prev_start + 1 on a continuation byte, advance forward up to chunk_end.
    candidate = target
    while candidate < chunk_end and _is_utf8_continuation_start(enc, all_tokens[candidate]):
        candidate += 1
    return candidate


def _chunk_segments(
    source: str | Sequence[ExtractedPage | tuple[int | None, str]],
    max_tokens: int,
    overlap: int,
    encoding_name: str | None = None,
) -> tuple[list[str], list[list[int]]]:
    validate_chunk_params(max_tokens, overlap)
    enc = _get_encoder(_resolve_encoding(encoding_name))
    all_tokens, token_pages = _encode_segments(source, enc)
    total = len(all_tokens)
    if total == 0:
        return [], []

    chunks: list[str] = []
    chunk_page_refs: list[list[int]] = []
    start = 0

    while start < total:
        max_end = min(start + max_tokens, total)
        end, chunk_text = _find_valid_chunk_end(enc, all_tokens, start, max_end, max_tokens)
        if chunk_text.strip():
            refs = sorted({p for p in token_pages[start:end] if p >= 0})
            chunks.append(chunk_text)
            chunk_page_refs.append(refs)
        if end >= total:
            break
        start = _find_next_start(enc, all_tokens, start, end, overlap)

    return chunks, chunk_page_refs


def split_into_chunks(
    text: str,
    max_tokens: int = 700,
    overlap: int = 100,
    *,
    encoding_name: str | None = None,
) -> list[str]:
    """Return a list of UTF-8-safe chunk strings respecting token limits and overlap."""
    chunks, _ = _chunk_segments(text, max_tokens, overlap, encoding_name)
    return chunks


def split_with_page_refs(
    source: str | Sequence[ExtractedPage | tuple[int | None, str]],
    max_tokens: int = 700,
    overlap: int = 100,
    *,
    encoding_name: str | None = None,
) -> tuple[list[str], list[list[int]]]:
    """Return ``(chunks, page_refs_per_chunk)`` using structured page metadata.

    ``page_refs_per_chunk`` contains sorted unique 1-based page numbers per chunk for PDFs
    and an empty list ``[]`` per chunk for plain text / Markdown.
    """
    return _chunk_segments(source, max_tokens, overlap, encoding_name)
