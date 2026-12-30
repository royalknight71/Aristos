import json
import logging
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, status
from pydantic import BaseModel

from app.core.auth import require_human_or_standalone
from app.core.config import get_settings
from app.ingestion.extractor import extract_document
from app.ingestion.service import ingest_document
from app.ingestion.tokenizer import split_with_page_refs, validate_token_limit
from app.integrations.gemini import embed_texts
from app.integrations.qdrant_ops import (
    QdrantIntegrationError,
    delete_document_points,
    delete_document_points_if_collection_exists,
    ensure_collection,
    upsert_points,
)
from app.storage.database import (
    CONSENT_SCOPE_EMBEDDING_AND_GENERATION,
    SQLiteDatabase,
)
from app.storage.file_store import delete_file, resolve_storage_path

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/documents",
    tags=["documents"],
    dependencies=[Depends(require_human_or_standalone)],
)

LEGACY_QDRANT_COLLECTION = "aristos_chunks"


class DocumentResponse(BaseModel):
    id: str
    original_filename: str
    status: str


class DocumentListItem(BaseModel):
    id: str
    original_filename: str
    file_type: str
    status: str
    created_at: str | None = None
    consent_granted_at: str | None = None
    consent_scope: str | None = None
    requires_generation_consent: bool
    chunk_count: int
    deletion_pending: bool = False


class DocumentListResponse(BaseModel):
    documents: list[DocumentListItem]


class DeleteDocumentResponse(BaseModel):
    id: str
    deleted: bool


def _extract_file_type(filename: str) -> str:
    ext = Path(filename).suffix.lstrip(".").lower()
    return ext if ext in {"pdf", "txt", "md"} else "file"


@router.get("/", response_model=DocumentListResponse)
def list_documents(request: Request) -> DocumentListResponse:
    """Return persisted documents without filesystem paths, raw vectors, or external calls."""
    settings = getattr(request.app.state, "settings", None) or get_settings()
    db: SQLiteDatabase = request.app.state.database
    rows = db.list_documents(expected_provider=settings.embedding_provider)
    items = [
        DocumentListItem(
            id=row["id"],
            original_filename=row["original_filename"],
            file_type=_extract_file_type(row["original_filename"]),
            status=row["status"],
            created_at=row["created_at"],
            consent_granted_at=row["consent_granted_at"],
            consent_scope=row["consent_scope"],
            requires_generation_consent=row["requires_generation_consent"],
            chunk_count=row["chunk_count"],
            deletion_pending=row["deletion_pending"],
        )
        for row in rows
    ]
    return DocumentListResponse(documents=items)


@router.post("/", response_model=DocumentResponse)
def upload_document(file: UploadFile, request: Request):
    """Upload a document and run synchronous extraction up to ``awaiting_consent``."""
    settings = getattr(request.app.state, "settings", None)
    database = getattr(request.app.state, "database", None)
    return ingest_document(file, settings=settings, database=database)


class ConsentRequest(BaseModel):
    granted: bool


def _mark_failed_safely(db: SQLiteDatabase, document_id: str) -> None:
    try:
        db.update_document_status(document_id, "failed")
    except (sqlite3.Error, ValueError):
        logger.exception("Failed to transition document %s to failed", document_id)


@router.post("/{document_id}/consent", response_model=DocumentResponse)
def give_consent(document_id: str, consent: ConsentRequest, request: Request):
    """Record explicit Gemini consent and synchronously embed and index the document.

    Granting consent (``granted=True``) authorizes Aristos to send extracted
    document content to the Google Gemini Developer API for both vector
    embedding/indexing and grounded answer generation. Under Google Gemini's
    free tier, submitted inputs may be used by Google to improve products; do
    not upload confidential, sensitive, personal, or proprietary documents.
    """
    settings = getattr(request.app.state, "settings", None) or get_settings()
    db: SQLiteDatabase = request.app.state.database

    doc = db.get_document(document_id)
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )

    if db.is_deletion_pending(document_id):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document deletion is in progress",
        )

    current_status = doc["status"]
    provider = settings.embedding_provider
    embedding_identity = settings.embedding_identity
    required_scope = CONSENT_SCOPE_EMBEDDING_AND_GENERATION
    existing_consent = db.get_consent(document_id, provider=provider)
    existing_scope = db.get_consent_scope(document_id, provider=provider)
    is_indexed = current_status == "ready" and db.is_document_indexed(
        document_id,
        expected_provider=provider,
        expected_embedding_identity=embedding_identity,
    )

    if not consent.granted:
        if existing_consent is True or is_indexed or current_status == "embedding":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Consent revocation is not supported",
            )
        db.upsert_consent(document_id, False, provider=provider)
        if current_status == "ready" and not is_indexed:
            db.atomic_status_transition(document_id, "ready", "awaiting_consent")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Consent not granted",
        )

    if is_indexed:
        if existing_scope != required_scope:
            db.upsert_consent(
                document_id,
                True,
                provider=provider,
                consent_scope=required_scope,
            )
        return {
            "id": document_id,
            "original_filename": doc["original_filename"],
            "status": "ready",
        }

    if current_status == "embedding":
        return {
            "id": document_id,
            "original_filename": doc["original_filename"],
            "status": "embedding",
        }

    if current_status == "processing":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document is still processing",
        )

    if current_status not in {"awaiting_consent", "failed", "ready"}:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document is not eligible for embedding",
        )

    try:
        file_path = resolve_storage_path(doc["storage_key"], settings=settings)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document storage location is invalid",
        ) from exc

    if not file_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document source file is unavailable; embedding cannot proceed",
        )

    claimed = db.claim_for_embedding(
        document_id,
        current_status,
        provider=provider,
        consent_scope=required_scope,
    )
    if not claimed:
        refreshed = db.get_document(document_id)
        if not refreshed:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Document not found",
            )
        if db.is_deletion_pending(document_id):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Document deletion is in progress",
            )
        return {
            "id": document_id,
            "original_filename": refreshed["original_filename"],
            "status": refreshed["status"],
        }

    try:
        extracted = extract_document(file_path, settings=settings)
        validate_token_limit(
            extracted.pages,
            max_tokens=settings.max_normalized_text_tokens,
            encoding_name=settings.tokenizer_encoding,
        )
        chunks, page_refs_list = split_with_page_refs(
            extracted.pages,
            max_tokens=settings.chunk_size_tokens,
            overlap=settings.chunk_overlap_tokens,
            encoding_name=settings.tokenizer_encoding,
        )
        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="No content to embed",
            )

        qdrant_client = request.app.state.qdrant_client
        ensure_collection(qdrant_client, settings)

        embeddings = embed_texts(
            chunks,
            settings=settings,
            title=doc["original_filename"],
        )
        if len(embeddings) != len(chunks):
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Embedding provider returned unexpected number of vectors",
            )

        points: list[tuple[str, list[float], dict[str, Any]]] = []
        chunk_records: list[dict[str, Any]] = []
        for idx, (vec, text, page_refs) in enumerate(
            zip(embeddings, chunks, page_refs_list, strict=True)
        ):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{document_id}_{idx}"))
            chunk_id = f"{document_id}_c{idx}"
            payload = {
                "document_id": document_id,
                "chunk_id": chunk_id,
                "chunk_index": idx,
                "original_filename": doc["original_filename"],
                "page_refs": page_refs,
                "text": text,
                "embedding_identity": embedding_identity,
            }
            points.append((point_id, vec, payload))
            chunk_records.append(
                {
                    "id": point_id,
                    "chunk_index": idx,
                    "chunk_id": chunk_id,
                    "page_refs": json.dumps(page_refs),
                    "embedding_identity": embedding_identity,
                }
            )

        # Remove any prior points for this document only after replacement embeddings succeed.
        delete_document_points(qdrant_client, settings, document_id)
        upsert_points(qdrant_client, settings, points)
        db.replace_chunks(
            document_id,
            chunk_records,
            embedding_identity=embedding_identity,
        )
        db.update_document_status(document_id, "ready")
    except ValueError as exc:
        _mark_failed_safely(db, document_id)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except QdrantIntegrationError as exc:
        _mark_failed_safely(db, document_id)
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc
    except HTTPException:
        _mark_failed_safely(db, document_id)
        raise
    except Exception as exc:
        logger.exception("Embedding pipeline failed for document %s", document_id)
        _mark_failed_safely(db, document_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Embedding pipeline failed",
        ) from exc

    return {
        "id": document_id,
        "original_filename": doc["original_filename"],
        "status": "ready",
    }


@router.delete("/{document_id}", response_model=DeleteDocumentResponse)
def delete_document(document_id: str, request: Request) -> DeleteDocumentResponse:
    """Safely delete one document across SQLite, Qdrant, and local file storage.

    Marks the document ineligible in SQLite before external cleanup begins so
    partial failures cannot leave deleted evidence searchable or re-indexable,
    while preserving metadata for idempotent cleanup retries.
    """
    settings = getattr(request.app.state, "settings", None) or get_settings()
    db: SQLiteDatabase = request.app.state.database
    qdrant_client = request.app.state.qdrant_client

    outcome, doc = db.claim_for_deletion(document_id)
    if outcome == "not_found" or doc is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found",
        )
    if outcome == "conflict_active":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document cannot be deleted while processing or embedding",
        )

    try:
        resolve_storage_path(doc["storage_key"], settings=settings)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document storage location is invalid",
        ) from exc

    try:
        delete_document_points_if_collection_exists(qdrant_client, settings, document_id)
        if settings.qdrant_collection != LEGACY_QDRANT_COLLECTION:
            delete_document_points_if_collection_exists(
                qdrant_client,
                settings,
                document_id,
                collection_name=LEGACY_QDRANT_COLLECTION,
            )
    except QdrantIntegrationError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"{exc}; retry document deletion",
        ) from exc

    try:
        delete_file(doc["storage_key"], settings=settings)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Document storage location is invalid",
        ) from exc
    except OSError as exc:
        logger.exception("Failed to delete local file for document %s", document_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Stored file cleanup failed; retry document deletion",
        ) from exc

    db.delete_document_records(document_id)
    return DeleteDocumentResponse(id=document_id, deleted=True)
