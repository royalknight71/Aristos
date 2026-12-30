"""Grounded answer generation and backend citation validation service."""

from __future__ import annotations

import logging
import re
import sqlite3
import uuid
from collections.abc import Sequence

from fastapi import HTTPException, status
from pydantic import ValidationError
from qdrant_client import QdrantClient

from app.core.config import Settings, get_settings
from app.generation.prompts import build_grounded_prompt
from app.generation.schemas import (
    GENERATED_ANSWER_JSON_SCHEMA,
    INSUFFICIENT_EVIDENCE_ANSWER,
    ChatAskRequest,
    ChatAskResponse,
    Citation,
    GeneratedAnswerPayload,
)
from app.integrations.gemini import generate_grounded_answer
from app.retrieval.schemas import RetrievedChunk
from app.retrieval.service import retrieve_relevant_chunks
from app.storage.database import (
    CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
    IndexedChunkMetadata,
    SQLiteDatabase,
)

logger = logging.getLogger(__name__)

_SOURCE_ID_PATTERN = re.compile(r"^S[1-9]\d*$")
_INLINE_BRACKET_PATTERN = re.compile(r"\[([^\[\]]+)\]")
_SOURCE_LIST_CANDIDATE_PATTERN = re.compile(r"^\s*S\d+(?:[\s,;/&]+S\d+)*\s*$")
_SOURCE_LIST_TOKEN_PATTERN = re.compile(r"^\s*S\d+(?:\s*,\s*S\d+)*\s*$")
_TRAILING_CITATIONS_PATTERN = re.compile(
    r"(?:\s*\[\s*S\d+(?:\s*,\s*S\d+)*\s*\])+\s*([.!?])?\s*$"
)


def _point_id_for_chunk(chunk: RetrievedChunk) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{chunk.document_id}_{chunk.chunk_index}"))


def _chunk_matches_metadata(
    chunk: RetrievedChunk,
    meta: IndexedChunkMetadata,
) -> bool:
    return (
        chunk.document_id == meta.document_id
        and chunk.chunk_id == meta.chunk_id
        and chunk.chunk_index == meta.chunk_index
        and chunk.original_filename == meta.original_filename
        and tuple(chunk.page_refs) == meta.page_refs
    )


def _revalidate_chunks_against_sqlite(
    database: SQLiteDatabase,
    chunks: list[RetrievedChunk],
    settings: Settings,
    *,
    allowed_document_ids: Sequence[str] | None = None,
) -> dict[str, IndexedChunkMetadata]:
    if not chunks:
        return {}
    point_ids = [_point_id_for_chunk(chunk) for chunk in chunks]
    try:
        eligible = database.get_eligible_chunks_by_ids(
            point_ids,
            expected_provider=settings.embedding_provider,
            expected_embedding_identity=settings.embedding_identity,
            required_consent_scope=CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
            allowed_document_ids=allowed_document_ids,
        )
    except sqlite3.Error as exc:
        logger.exception("Database error while revalidating evidence eligibility")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error",
        ) from exc

    verified: dict[str, IndexedChunkMetadata] = {}
    for chunk, pid in zip(chunks, point_ids, strict=True):
        meta = eligible.get(pid)
        if meta is not None and _chunk_matches_metadata(chunk, meta):
            verified[chunk.chunk_id] = meta
    return verified


def _insufficient_response(question: str) -> ChatAskResponse:
    return ChatAskResponse(
        question=question,
        status="insufficient_evidence",
        answer=INSUFFICIENT_EVIDENCE_ANSWER,
        citations=[],
    )


def _validate_and_normalize_statement_text(
    raw_text: str,
    *,
    allowed_source_ids: set[str],
    statement_source_ids: set[str],
) -> str:
    cleaned = " ".join(raw_text.split()).strip()
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Generation provider returned an empty answer statement",
        )

    for match in _INLINE_BRACKET_PATTERN.finditer(cleaned):
        inner = match.group(1)
        if _SOURCE_LIST_CANDIDATE_PATTERN.fullmatch(inner):
            if not _SOURCE_LIST_TOKEN_PATTERN.fullmatch(inner):
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Generation provider returned malformed inline citation reference",
                )
            inline_ids = [item.strip() for item in inner.split(",")]
            for inline_id in inline_ids:
                if inline_id not in allowed_source_ids or inline_id not in statement_source_ids:
                    raise HTTPException(
                        status_code=status.HTTP_502_BAD_GATEWAY,
                        detail="Generation provider returned invalid inline citation reference",
                    )

    # Strip trailing model-inserted citation brackets so the backend formats citations consistently.
    trailing_match = _TRAILING_CITATIONS_PATTERN.search(cleaned)
    if trailing_match:
        prefix = cleaned[: trailing_match.start()].rstrip()
        trailing_punct = trailing_match.group(1) or ""
        if prefix:
            if trailing_punct and not prefix.endswith((".", "!", "?")):
                cleaned = f"{prefix}{trailing_punct}"
            else:
                cleaned = prefix

    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Generation provider returned an empty answer statement",
        )
    return cleaned


def _parse_and_validate_payload(
    raw_json: str,
    *,
    source_map: dict[str, RetrievedChunk],
) -> tuple[str, list[str], list[str]]:
    """Validate structured model output and construct grounded answer text + cited source IDs."""
    try:
        parsed = GeneratedAnswerPayload.model_validate_json(raw_json)
    except (ValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Generation provider returned invalid structured output",
        ) from exc

    if parsed.status == "insufficient_evidence":
        if parsed.statements:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Generation provider returned statements for insufficient evidence",
            )
        return ("insufficient_evidence", [], [])

    if not parsed.statements:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Generation provider returned empty answered response",
        )

    allowed_source_ids = set(source_map.keys())
    formatted_statements: list[str] = []
    cited_source_ids_ordered: list[str] = []
    seen_cited_ids: set[str] = set()

    for stmt in parsed.statements:
        if not stmt.source_ids:
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Generation provider returned uncited answer statement",
            )

        deduped_stmt_ids: list[str] = []
        seen_stmt_ids: set[str] = set()
        for raw_sid in stmt.source_ids:
            if not isinstance(raw_sid, str):
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Generation provider returned malformed citation reference",
                )
            sid = raw_sid.strip()
            if not _SOURCE_ID_PATTERN.fullmatch(sid) or sid not in allowed_source_ids:
                raise HTTPException(
                    status_code=status.HTTP_502_BAD_GATEWAY,
                    detail="Generation provider cited unknown source identifier",
                )
            if sid not in seen_stmt_ids:
                seen_stmt_ids.add(sid)
                deduped_stmt_ids.append(sid)
            if sid not in seen_cited_ids:
                seen_cited_ids.add(sid)
                cited_source_ids_ordered.append(sid)

        stmt_text = _validate_and_normalize_statement_text(
            stmt.text,
            allowed_source_ids=allowed_source_ids,
            statement_source_ids=seen_stmt_ids,
        )
        citation_tags = " ".join(f"[{sid}]" for sid in deduped_stmt_ids)
        formatted_statements.append(f"{stmt_text} {citation_tags}")

    return ("answered", formatted_statements, cited_source_ids_ordered)


def answer_question(
    request_payload: ChatAskRequest,
    *,
    settings: Settings | None = None,
    database: SQLiteDatabase,
    qdrant_client: QdrantClient,
    allowed_document_ids: Sequence[str] | None = None,
) -> ChatAskResponse:
    """Execute retrieval-grounded answer generation with strict citation validation."""
    active_settings = settings or get_settings()

    allowed_doc_set: frozenset[str] | None = None
    if allowed_document_ids is not None:
        allowed_doc_set = frozenset(
            did for did in allowed_document_ids if isinstance(did, str) and did
        )
        if not allowed_doc_set:
            return _insufficient_response(request_payload.question.strip())

    # 1. Reuse Day 4 semantic retrieval directly, requiring generation-inclusive consent.
    retrieval_response = retrieve_relevant_chunks(
        request_payload,
        settings=active_settings,
        database=database,
        qdrant_client=qdrant_client,
        required_consent_scope=CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
        allowed_document_ids=allowed_document_ids,
    )
    question = retrieval_response.question
    if not retrieval_response.results:
        return _insufficient_response(question)

    # 2. Build bounded evidence bundle within generation_max_context_tokens.
    prompt_bundle = build_grounded_prompt(
        question=question,
        retrieved_chunks=retrieval_response.results,
        max_context_tokens=active_settings.generation_max_context_tokens,
        encoding_name=active_settings.tokenizer_encoding,
    )
    if not prompt_bundle.selected_evidence:
        return _insufficient_response(question)

    # 3. Revalidate selected evidence in SQLite immediately before calling Gemini.
    selected_chunks = [item.chunk for item in prompt_bundle.selected_evidence]
    pre_verified = _revalidate_chunks_against_sqlite(
        database,
        selected_chunks,
        active_settings,
        allowed_document_ids=allowed_document_ids,
    )
    valid_chunks = [c for c in selected_chunks if c.chunk_id in pre_verified]
    if not valid_chunks:
        return _insufficient_response(question)

    if len(valid_chunks) != len(selected_chunks):
        prompt_bundle = build_grounded_prompt(
            question=question,
            retrieved_chunks=valid_chunks,
            max_context_tokens=active_settings.generation_max_context_tokens,
            encoding_name=active_settings.tokenizer_encoding,
        )
        if not prompt_bundle.selected_evidence:
            return _insufficient_response(question)

    # 4. Invoke synchronous Gemini Developer API structured generation (no DB tx open).
    raw_json = generate_grounded_answer(
        system_instruction=prompt_bundle.system_instruction,
        user_prompt=prompt_bundle.user_prompt,
        response_json_schema=GENERATED_ANSWER_JSON_SCHEMA,
        settings=active_settings,
    )

    # 5. Validate structured payload and backend-owned citation references.
    gen_status, formatted_statements, cited_source_ids = _parse_and_validate_payload(
        raw_json,
        source_map=prompt_bundle.source_map,
    )
    if gen_status == "insufficient_evidence":
        return _insufficient_response(question)

    # 6. Post-generation authoritative revalidation: fail closed if ANY supplied source changed.
    supplied_chunks = [item.chunk for item in prompt_bundle.selected_evidence]
    post_verified = _revalidate_chunks_against_sqlite(
        database,
        supplied_chunks,
        active_settings,
        allowed_document_ids=allowed_document_ids,
    )
    missing_supplied = [
        chunk for chunk in supplied_chunks if chunk.chunk_id not in post_verified
    ]
    if missing_supplied or len(post_verified) != len(supplied_chunks):
        logger.warning(
            "Discarding generated answer because %d supplied chunk(s) became ineligible during generation",
            len(missing_supplied)
            if missing_supplied
            else len(supplied_chunks) - len(post_verified),
        )
        return _insufficient_response(question)

    citations: list[Citation] = []
    for sid in cited_source_ids:
        chunk = prompt_bundle.source_map[sid]
        meta = post_verified[chunk.chunk_id]
        if allowed_doc_set is not None and meta.document_id not in allowed_doc_set:
            return _insufficient_response(question)
        citations.append(
            Citation(
                source_id=sid,
                document_id=meta.document_id,
                chunk_id=meta.chunk_id,
                chunk_index=meta.chunk_index,
                original_filename=meta.original_filename,
                page_refs=list(meta.page_refs),
                excerpt=chunk.text.strip(),
            )
        )

    return ChatAskResponse(
        question=question,
        status="answered",
        answer=" ".join(formatted_statements),
        citations=citations,
    )
