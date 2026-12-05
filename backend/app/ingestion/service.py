import logging
import sqlite3
import uuid
from pathlib import Path

from fastapi import HTTPException, UploadFile, status

from app.core.config import Settings, get_settings
from app.ingestion.extractor import extract_document
from app.ingestion.tokenizer import validate_token_limit
from app.storage.database import SQLiteDatabase
from app.storage.file_store import delete_file, resolve_storage_path, store_file

logger = logging.getLogger(__name__)


def _validate_extension(filename: str | None) -> str:
    """Return the lower-cased extension after ensuring it is allowed.

    Allowed extensions are .pdf, .txt, .md. Raises ``HTTPException`` with 400 if not.
    """
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Filename is required.",
        )
    ext = Path(filename).suffix.lower()
    if ext not in {".pdf", ".txt", ".md"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file type. Only PDF, TXT, and MD are allowed.",
        )
    return ext


def ingest_document(
    upload_file: UploadFile,
    *,
    settings: Settings | None = None,
    database: SQLiteDatabase | None = None,
) -> dict[str, str]:
    """Run synchronous upload ingestion up to extraction and awaiting_consent.

    Returns a dict with ``id``, ``original_filename``, and ``status``.
    Embedding is deferred until explicit consent is granted.
    """
    active_settings = settings or get_settings()

    # 1. Validate extension early (before any storage).
    _ = _validate_extension(upload_file.filename)

    # 2. Generate a UUID for the document.
    document_id = str(uuid.uuid4())
    original_filename = upload_file.filename or f"{document_id}"
    try:
        # 3. Store the file.
        storage_key = store_file(
            upload_file,
            document_id=document_id,
            settings=active_settings,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except OSError as exc:  # pragma: no cover
        logger.exception("Unexpected error during file storage")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="File storage failed",
        ) from exc

    # 4. Insert metadata with initial processing status.
    active_db = database or SQLiteDatabase(active_settings.database_path)
    try:
        active_db.initialize()
        active_db.insert_document(
            document_id=document_id,
            original_filename=original_filename,
            storage_key=storage_key,
            status="processing",
        )
    except (sqlite3.Error, RuntimeError, ValueError, OSError) as exc:  # pragma: no cover
        logger.exception("Database insert failed after storing file")
        try:
            delete_file(storage_key, settings=active_settings)
        except OSError:
            logger.exception("Failed to remove stored file after DB insert error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database error",
        ) from exc

    # 5. Extract and validate text & token limit.
    try:
        file_path = resolve_storage_path(storage_key, settings=active_settings)
        extracted = extract_document(file_path, settings=active_settings)
        validate_token_limit(
            extracted.pages,
            max_tokens=active_settings.max_normalized_text_tokens,
            encoding_name=active_settings.tokenizer_encoding,
        )
    except ValueError as exc:
        try:
            active_db.update_document_status(document_id, "failed")
        finally:
            try:
                delete_file(storage_key, settings=active_settings)
            except OSError:
                logger.exception("Cleanup of source file failed after extraction error")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except Exception as exc:  # pragma: no cover
        logger.exception("Unexpected extraction error")
        try:
            active_db.update_document_status(document_id, "failed")
        except (sqlite3.Error, ValueError):
            logger.exception("Failed to mark document as failed after extraction error")
        try:
            delete_file(storage_key, settings=active_settings)
        except OSError:
            logger.exception("Cleanup of source file failed after unexpected extraction error")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Extraction failed",
        ) from exc

    # 6. Update status to awaiting_consent.
    active_db.update_document_status(document_id, "awaiting_consent")

    return {
        "id": document_id,
        "original_filename": original_filename,
        "status": "awaiting_consent",
    }
