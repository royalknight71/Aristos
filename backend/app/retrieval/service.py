"""Semantic retrieval orchestration service.

Coordinates input bounds validation, authoritative SQLite eligibility filtering,
read-only Qdrant collection checks, Gemini query embedding, filtered vector
search, and final payload/eligibility verification before returning results.
"""

from __future__ import annotations

import logging
import math
import sqlite3
from collections.abc import Mapping, Sequence

from fastapi import HTTPException, status
from qdrant_client import QdrantClient

from app.core.config import Settings, get_settings
from app.integrations.gemini import embed_query, validate_embedding_vector
from app.integrations.qdrant_ops import (
    QdrantIntegrationError,
    search_eligible_chunks,
    validate_collection_for_retrieval,
)
from app.retrieval.schemas import (
    RetrievalSearchRequest,
    RetrievalSearchResponse,
    RetrievedChunk,
)
from app.storage.database import IndexedChunkMetadata, SQLiteDatabase

logger = logging.getLogger(__name__)


def _validate_and_build_chunk(
    point: object,
    eligible_chunks: dict[str, IndexedChunkMetadata],
    seen_point_ids: set[str],
    seen_chunk_ids: set[str],
) -> RetrievedChunk | None:
    """Validate a Qdrant point against authoritative SQLite chunk metadata."""
    raw_id = getattr(point, "id", None)
    if raw_id is None:
        return None
    point_id = str(raw_id)
    if not point_id or point_id in seen_point_ids:
        return None

    record = eligible_chunks.get(point_id)
    if record is None or record.chunk_id in seen_chunk_ids:
        return None

    raw_score = getattr(point, "score", None)
    if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)):
        logger.warning(
            "Excluding retrieved chunk %s for document %s due to non-numeric score",
            record.chunk_id,
            record.document_id,
        )
        return None
    score = float(raw_score)
    if not math.isfinite(score):
        logger.warning(
            "Excluding retrieved chunk %s for document %s due to non-finite score",
            record.chunk_id,
            record.document_id,
        )
        return None

    payload = getattr(point, "payload", None)
    if not isinstance(payload, Mapping):
        logger.warning(
            "Excluding retrieved chunk %s for document %s due to malformed payload",
            record.chunk_id,
            record.document_id,
        )
        return None

    payload_doc_id = payload.get("document_id")
    payload_chunk_id = payload.get("chunk_id")
    payload_chunk_index = payload.get("chunk_index")
    payload_filename = payload.get("original_filename")
    payload_page_refs = payload.get("page_refs")
    payload_text = payload.get("text")
    payload_identity = payload.get("embedding_identity")

    if (
        payload_doc_id != record.document_id
        or payload_chunk_id != record.chunk_id
        or payload_identity != record.embedding_identity
        or isinstance(payload_chunk_index, bool)
        or not isinstance(payload_chunk_index, int)
        or payload_chunk_index != record.chunk_index
        or not isinstance(payload_filename, str)
        or payload_filename != record.original_filename
        or not isinstance(payload_page_refs, list)
        or any(
            isinstance(page, bool) or not isinstance(page, int) or page < 1
            for page in payload_page_refs
        )
        or tuple(payload_page_refs) != record.page_refs
        or not isinstance(payload_text, str)
        or not payload_text.strip()
    ):
        logger.warning(
            "Excluding retrieved chunk %s for document %s due to inconsistent or malformed payload",
            record.chunk_id,
            record.document_id,
        )
        return None

    seen_point_ids.add(point_id)
    seen_chunk_ids.add(record.chunk_id)
    return RetrievedChunk(
        document_id=record.document_id,
        chunk_id=record.chunk_id,
        chunk_index=record.chunk_index,
        original_filename=record.original_filename,
        page_refs=list(record.page_refs),
        text=payload_text,
        score=score,
    )


def retrieve_relevant_chunks(
    request_payload: RetrievalSearchRequest,
    *,
    settings: Settings | None = None,
    database: SQLiteDatabase,
    qdrant_client: QdrantClient,
    required_consent_scope: str | None = None,
    allowed_document_ids: Sequence[str] | None = None,
) -> RetrievalSearchResponse:
    """Execute read-only semantic retrieval across eligible indexed documents."""
    active_settings = settings or get_settings()

    question = request_payload.question.strip()
    if not question:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Question must not be empty or whitespace-only",
        )
    if len(question) > active_settings.retrieval_max_question_length:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Question must not exceed "
                f"{active_settings.retrieval_max_question_length} characters"
            ),
        )

    if "top_k" in request_payload.model_fields_set:
        top_k = request_payload.top_k
    else:
        top_k = active_settings.retrieval_default_top_k

    if not (
        active_settings.retrieval_min_top_k
        <= top_k
        <= active_settings.retrieval_max_top_k
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"top_k must be between {active_settings.retrieval_min_top_k} "
                f"and {active_settings.retrieval_max_top_k}"
            ),
        )

    allowed_doc_set: frozenset[str] | None = None
    if allowed_document_ids is not None:
        allowed_doc_set = frozenset(
            did for did in allowed_document_ids if isinstance(did, str) and did
        )
        if not allowed_doc_set:
            return RetrievalSearchResponse(question=question, results=[], total_results=0)

    expected_provider = active_settings.embedding_provider
    expected_identity = active_settings.embedding_identity

    # 1. Check authoritative SQLite eligibility before calling Qdrant or Gemini.
    try:
        eligible_chunks = database.get_eligible_indexed_chunks(
            expected_provider=expected_provider,
            expected_embedding_identity=expected_identity,
            required_consent_scope=required_consent_scope,
            allowed_document_ids=allowed_document_ids,
        )
    except sqlite3.Error as exc:
        logger.exception("Database error while reading eligible chunks")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error",
        ) from exc

    if not eligible_chunks:
        return RetrievalSearchResponse(question=question, results=[], total_results=0)

    # 2. Verify Qdrant collection availability and schema before calling Gemini.
    try:
        validate_collection_for_retrieval(qdrant_client, active_settings)
    except QdrantIntegrationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    # 3. Embed only the user question via the shared Gemini integration.
    raw_query_vector = embed_query(question, settings=active_settings)
    query_vector = validate_embedding_vector(
        raw_query_vector, active_settings.embedding_dim
    )

    # 4. Refresh SQLite eligibility right before Qdrant search to exclude any
    #    documents whose status/consent changed while embedding ran.
    try:
        eligible_chunks = database.get_eligible_indexed_chunks(
            expected_provider=expected_provider,
            expected_embedding_identity=expected_identity,
            required_consent_scope=required_consent_scope,
            allowed_document_ids=allowed_document_ids,
        )
    except sqlite3.Error as exc:
        logger.exception("Database error while refreshing eligible chunks")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error",
        ) from exc

    if not eligible_chunks:
        return RetrievalSearchResponse(question=question, results=[], total_results=0)

    eligible_doc_ids = sorted({chunk.document_id for chunk in eligible_chunks.values()})
    eligible_point_ids = list(eligible_chunks.keys())

    # 5. Execute filtered Qdrant search using Cosine similarity.
    try:
        raw_points = search_eligible_chunks(
            qdrant_client,
            active_settings,
            query_vector=query_vector,
            eligible_document_ids=eligible_doc_ids,
            eligible_point_ids=eligible_point_ids,
            limit=top_k,
        )
    except QdrantIntegrationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    if not raw_points:
        return RetrievalSearchResponse(question=question, results=[], total_results=0)

    # 6. Final authoritative SQLite eligibility check before returning results.
    matched_point_ids = [
        str(getattr(point, "id", ""))
        for point in raw_points
        if getattr(point, "id", None) is not None
    ]
    try:
        final_eligible_chunks = database.get_eligible_chunks_by_ids(
            matched_point_ids,
            expected_provider=expected_provider,
            expected_embedding_identity=expected_identity,
            required_consent_scope=required_consent_scope,
            allowed_document_ids=allowed_document_ids,
        )
    except sqlite3.Error as exc:
        logger.exception("Database error during final retrieval eligibility check")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error",
        ) from exc

    results: list[RetrievedChunk] = []
    seen_point_ids: set[str] = set()
    seen_chunk_ids: set[str] = set()
    for point in raw_points:
        chunk = _validate_and_build_chunk(
            point,
            final_eligible_chunks,
            seen_point_ids,
            seen_chunk_ids,
        )
        if chunk is not None:
            if allowed_doc_set is not None and chunk.document_id not in allowed_doc_set:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Retrieved chunk violated approved document scope",
                )
            results.append(chunk)

    results.sort(key=lambda item: item.score, reverse=True)
    results = results[:top_k]

    return RetrievalSearchResponse(
        question=question,
        results=results,
        total_results=len(results),
    )
