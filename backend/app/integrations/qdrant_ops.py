"""Qdrant integration helpers.

Provides collection schema validation, race-safe lazy collection creation, and
confirmed point upserts used by the ingestion consent endpoint.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    HasIdCondition,
    MatchAny,
    MatchValue,
    PointStruct,
    UpdateStatus,
    VectorParams,
)

from app.core.config import Settings


class QdrantIntegrationError(RuntimeError):
    """Safe domain error for Qdrant availability, schema, or upsert failures."""


def _is_cosine_distance(distance: object) -> bool:
    if distance == Distance.COSINE:
        return True
    if isinstance(distance, str):
        return distance.lower() == "cosine"
    return False


def _validate_collection_schema(client: QdrantClient, settings: Settings) -> None:
    try:
        info = client.get_collection(settings.qdrant_collection)
    except (
        UnexpectedResponse,
        ResponseHandlingException,
        httpx.HTTPError,
        OSError,
        RuntimeError,
        TimeoutError,
        ValueError,
    ) as exc:
        raise QdrantIntegrationError("Failed to inspect vector store collection") from exc

    config = getattr(info, "config", None)
    params = getattr(config, "params", None)
    vectors = getattr(params, "vectors", None)

    if vectors is None or isinstance(vectors, Mapping):
        raise QdrantIntegrationError(
            f"Qdrant collection '{settings.qdrant_collection}' has an incompatible vector configuration"
        )

    size = getattr(vectors, "size", None)
    distance = getattr(vectors, "distance", None)
    if size != settings.embedding_dim or not _is_cosine_distance(distance):
        raise QdrantIntegrationError(
            f"Qdrant collection '{settings.qdrant_collection}' has incompatible dimensions or distance metric"
        )


def ensure_collection(client: QdrantClient, settings: Settings) -> None:
    """Ensure the configured Qdrant collection exists with matching dimensions and Cosine distance.

    Never deletes or recreates an existing collection. Fails safely if the existing
    collection configuration is incompatible.
    """
    collection_name = settings.qdrant_collection
    try:
        exists = client.collection_exists(collection_name)
    except (
        UnexpectedResponse,
        ResponseHandlingException,
        httpx.HTTPError,
        OSError,
        RuntimeError,
        TimeoutError,
        ValueError,
    ) as exc:
        raise QdrantIntegrationError("Vector store is unavailable") from exc

    if exists:
        _validate_collection_schema(client, settings)
        return

    try:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=settings.embedding_dim,
                distance=Distance.COSINE,
            ),
        )
    except UnexpectedResponse as exc:
        if exc.status_code != 409:
            raise QdrantIntegrationError("Failed to create vector store collection") from exc
        _validate_collection_schema(client, settings)
    except ValueError as exc:
        if "already exists" not in str(exc).lower():
            raise QdrantIntegrationError("Failed to create vector store collection") from exc
        _validate_collection_schema(client, settings)
    except (
        ResponseHandlingException,
        httpx.HTTPError,
        OSError,
        RuntimeError,
        TimeoutError,
    ) as exc:
        raise QdrantIntegrationError("Failed to create vector store collection") from exc


def delete_document_points(
    client: QdrantClient,
    settings: Settings,
    document_id: str,
    *,
    collection_name: str | None = None,
) -> None:
    """Delete all Qdrant points matching ``document_id`` and wait for completion."""
    if not document_id:
        raise ValueError("document_id must not be empty")

    target_collection = collection_name or settings.qdrant_collection
    selector = FilterSelector(
        filter=Filter(
            must=[
                FieldCondition(
                    key="document_id",
                    match=MatchValue(value=document_id),
                )
            ]
        )
    )
    try:
        result = client.delete(
            collection_name=target_collection,
            points_selector=selector,
            wait=True,
        )
    except (
        UnexpectedResponse,
        ResponseHandlingException,
        httpx.HTTPError,
        OSError,
        RuntimeError,
        TimeoutError,
        ValueError,
    ) as exc:
        raise QdrantIntegrationError("Vector store cleanup failed") from exc

    delete_status = getattr(result, "status", None)
    if isinstance(delete_status, UpdateStatus) and delete_status != UpdateStatus.COMPLETED:
        raise QdrantIntegrationError("Vector store cleanup did not complete")


def delete_document_points_if_collection_exists(
    client: QdrantClient,
    settings: Settings,
    document_id: str,
    *,
    collection_name: str | None = None,
) -> None:
    """Delete document-scoped points when the target collection exists without creating/dropping collections."""
    if not document_id:
        raise ValueError("document_id must not be empty")

    target_collection = collection_name or settings.qdrant_collection
    try:
        exists = client.collection_exists(target_collection)
    except (
        UnexpectedResponse,
        ResponseHandlingException,
        httpx.HTTPError,
        OSError,
        RuntimeError,
        TimeoutError,
        ValueError,
    ) as exc:
        raise QdrantIntegrationError("Vector store is unavailable") from exc

    if not exists:
        return

    delete_document_points(
        client,
        settings,
        document_id,
        collection_name=target_collection,
    )


def upsert_points(
    client: QdrantClient,
    settings: Settings,
    points: list[tuple[str, list[float], dict[str, Any]]],
) -> None:
    """Upsert points into Qdrant with ``wait=True`` and verify completion."""
    if not points:
        return

    point_structs = [
        PointStruct(id=pid, vector=vec, payload=payload)
        for pid, vec, payload in points
    ]
    try:
        result = client.upsert(
            collection_name=settings.qdrant_collection,
            points=point_structs,
            wait=True,
        )
    except (
        UnexpectedResponse,
        ResponseHandlingException,
        httpx.HTTPError,
        OSError,
        RuntimeError,
        TimeoutError,
        ValueError,
    ) as exc:
        raise QdrantIntegrationError("Vector store upsert failed") from exc

    update_status = getattr(result, "status", None)
    if isinstance(update_status, UpdateStatus) and update_status != UpdateStatus.COMPLETED:
        raise QdrantIntegrationError("Vector store upsert did not complete")


def validate_collection_for_retrieval(client: QdrantClient, settings: Settings) -> None:
    """Verify read-only that the expected Qdrant collection exists and matches schema."""
    collection_name = settings.qdrant_collection
    try:
        exists = client.collection_exists(collection_name)
    except (
        UnexpectedResponse,
        ResponseHandlingException,
        httpx.HTTPError,
        OSError,
        RuntimeError,
        TimeoutError,
        ValueError,
    ) as exc:
        raise QdrantIntegrationError("Vector store is unavailable") from exc

    if not exists:
        raise QdrantIntegrationError(
            f"Qdrant collection '{collection_name}' is missing"
        )

    _validate_collection_schema(client, settings)


def search_eligible_chunks(
    client: QdrantClient,
    settings: Settings,
    *,
    query_vector: list[float],
    eligible_document_ids: Sequence[str],
    eligible_point_ids: Sequence[str],
    limit: int,
) -> list[Any]:
    """Run read-only filtered Cosine vector search using ``query_points``."""
    if limit <= 0 or not eligible_document_ids or not eligible_point_ids:
        return []

    query_filter = Filter(
        must=[
            FieldCondition(
                key="document_id",
                match=MatchAny(any=list(eligible_document_ids)),
            ),
            FieldCondition(
                key="embedding_identity",
                match=MatchValue(value=settings.embedding_identity),
            ),
            HasIdCondition(has_id=list(eligible_point_ids)),
        ]
    )

    try:
        response = client.query_points(
            collection_name=settings.qdrant_collection,
            query=query_vector,
            query_filter=query_filter,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
    except (
        UnexpectedResponse,
        ResponseHandlingException,
        httpx.HTTPError,
        OSError,
        RuntimeError,
        TimeoutError,
        ValueError,
    ) as exc:
        raise QdrantIntegrationError("Vector store search failed") from exc

    points = getattr(response, "points", None)
    if not isinstance(points, Sequence) or isinstance(points, (str, bytes, bytearray)):
        raise QdrantIntegrationError("Vector store search returned malformed response")

    return list(points)
