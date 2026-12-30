import json
import logging
import sqlite3
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Any

logger = logging.getLogger(__name__)

CONSENT_SCOPE_EMBEDDING_AND_GENERATION = "embedding_and_generation"

_CONSENTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS {table_name} (
    document_id TEXT PRIMARY KEY,
    granted BOOLEAN NOT NULL,
    granted_at TIMESTAMP NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id)
)
"""

_CHUNKS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS {table_name} (
    id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    chunk_id TEXT NOT NULL,
    page_refs TEXT,
    embedding_identity TEXT,
    FOREIGN KEY (document_id) REFERENCES documents(id)
)
"""

_PROVIDER_CONSENTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS {table_name} (
    document_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    granted BOOLEAN NOT NULL,
    granted_at TIMESTAMP NOT NULL,
    consent_scope TEXT,
    PRIMARY KEY (document_id, provider),
    FOREIGN KEY (document_id) REFERENCES documents(id)
)
"""

_DOCUMENT_LIFECYCLE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS {table_name} (
    document_id TEXT PRIMARY KEY,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    deletion_requested_at TIMESTAMP,
    FOREIGN KEY (document_id) REFERENCES documents(id)
)
"""

_AGENT_APPROVALS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS {table_name} (
    id TEXT PRIMARY KEY,
    operation TEXT NOT NULL,
    bound_question TEXT NOT NULL,
    allowed_document_ids TEXT NOT NULL,
    share_generated_answer INTEGER NOT NULL,
    share_source_metadata INTEGER NOT NULL,
    share_source_excerpts INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    expires_at_epoch REAL NOT NULL,
    revoked_at TEXT,
    max_uses INTEGER NOT NULL DEFAULT 1,
    use_count INTEGER NOT NULL DEFAULT 0,
    last_used_at TEXT
)
"""


@dataclass(frozen=True)
class AgentApprovalRecord:
    """Persisted human-issued approval record for restricted agent operations."""

    id: str
    operation: str
    bound_question: str
    allowed_document_ids: tuple[str, ...]
    share_generated_answer: bool
    share_source_metadata: bool
    share_source_excerpts: bool
    created_at: str
    expires_at: str
    expires_at_epoch: float
    revoked_at: str | None
    max_uses: int
    use_count: int
    last_used_at: str | None


@dataclass(frozen=True)
class IndexedChunkMetadata:
    """Authoritative SQLite metadata for an eligible indexed chunk."""

    point_id: str
    document_id: str
    chunk_index: int
    chunk_id: str
    original_filename: str
    page_refs: tuple[int, ...]
    embedding_identity: str


def _parse_page_refs(raw_value: object) -> tuple[int, ...] | None:
    if not isinstance(raw_value, str):
        return None
    try:
        parsed = json.loads(raw_value)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, list):
        return None
    validated: list[int] = []
    for item in parsed:
        if isinstance(item, bool) or not isinstance(item, int) or item < 1:
            return None
        validated.append(item)
    return tuple(validated)


def _validate_indexed_chunk_row(
    row: sqlite3.Row,
    *,
    expected_embedding_identity: str,
) -> IndexedChunkMetadata | None:
    point_id = row["point_id"]
    document_id = row["document_id"]
    chunk_index = row["chunk_index"]
    chunk_id = row["chunk_id"]
    original_filename = row["original_filename"]
    embedding_identity = row["embedding_identity"]

    if not isinstance(point_id, str) or not point_id:
        return None
    if not isinstance(document_id, str) or not document_id:
        return None
    if not isinstance(original_filename, str) or not original_filename:
        return None
    if isinstance(chunk_index, bool) or not isinstance(chunk_index, int) or chunk_index < 0:
        return None
    if not isinstance(chunk_id, str) or chunk_id != f"{document_id}_c{chunk_index}":
        return None
    if (
        not isinstance(embedding_identity, str)
        or not embedding_identity
        or embedding_identity != expected_embedding_identity
    ):
        return None

    page_refs = _parse_page_refs(row["page_refs"])
    if page_refs is None:
        return None

    return IndexedChunkMetadata(
        point_id=point_id,
        document_id=document_id,
        chunk_index=chunk_index,
        chunk_id=chunk_id,
        original_filename=original_filename,
        page_refs=page_refs,
        embedding_identity=embedding_identity,
    )


class SQLiteDatabase:
    """Small SQLite store for document metadata."""

    def __init__(self, database_path: Path) -> None:
        self.path = database_path

    def initialize(self) -> None:
        """Create the database directory and all required tables if absent."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    original_filename TEXT NOT NULL,
                    storage_key TEXT NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )
            connection.execute(_CONSENTS_TABLE_SQL.format(table_name="consents"))
            connection.execute(_CHUNKS_TABLE_SQL.format(table_name="chunks"))
            connection.execute(
                _PROVIDER_CONSENTS_TABLE_SQL.format(table_name="provider_consents")
            )
            connection.execute(
                _DOCUMENT_LIFECYCLE_TABLE_SQL.format(table_name="document_lifecycle")
            )
            connection.execute(
                _AGENT_APPROVALS_TABLE_SQL.format(table_name="agent_approvals")
            )

        self._ensure_foreign_keys()
        self._ensure_chunks_embedding_identity_column()
        self._ensure_provider_consents_scope_column()

    def _table_has_documents_fk(self, connection: sqlite3.Connection, table_name: str) -> bool:
        rows = connection.execute(f"PRAGMA foreign_key_list({table_name})").fetchall()
        return any(row["table"] == "documents" for row in rows)

    def _find_orphan_document_ids(
        self,
        connection: sqlite3.Connection,
        table_name: str,
    ) -> list[str]:
        rows = connection.execute(
            f"""
            SELECT DISTINCT t.document_id
            FROM {table_name} t
            WHERE NOT EXISTS (
                SELECT 1 FROM documents d WHERE d.id = t.document_id
            )
            ORDER BY t.document_id ASC
            """
        ).fetchall()
        return [str(row[0]) for row in rows]

    def get_foreign_key_status(self) -> dict[str, Any]:
        """Inspect foreign-key constraints and any orphan rows in consents/chunks."""
        with self._connection() as connection:
            return {
                "consents_has_fk": self._table_has_documents_fk(connection, "consents"),
                "chunks_has_fk": self._table_has_documents_fk(connection, "chunks"),
                "provider_consents_has_fk": self._table_has_documents_fk(
                    connection, "provider_consents"
                ),
                "orphan_consent_ids": self._find_orphan_document_ids(connection, "consents"),
                "orphan_chunk_ids": self._find_orphan_document_ids(connection, "chunks"),
            }

    def _ensure_chunks_embedding_identity_column(self) -> None:
        """Add nullable embedding_identity column to legacy chunks tables without data loss."""
        with self._connection() as connection:
            columns = connection.execute("PRAGMA table_info(chunks)").fetchall()
            column_names = {col["name"] for col in columns}
            if "embedding_identity" not in column_names:
                connection.execute(
                    "ALTER TABLE chunks ADD COLUMN embedding_identity TEXT"
                )

    def _ensure_provider_consents_scope_column(self) -> None:
        """Add nullable consent_scope column to existing provider_consents without broadening prior grants."""
        with self._connection() as connection:
            columns = connection.execute("PRAGMA table_info(provider_consents)").fetchall()
            column_names = {col["name"] for col in columns}
            if "consent_scope" not in column_names:
                connection.execute(
                    "ALTER TABLE provider_consents ADD COLUMN consent_scope TEXT"
                )

    def _ensure_foreign_keys(self) -> None:
        """Migrate legacy consents/chunks tables to enforce FKs when no orphans exist."""
        table_specs = (
            ("consents", _CONSENTS_TABLE_SQL, "document_id, granted, granted_at"),
            ("chunks", _CHUNKS_TABLE_SQL, "id, document_id, chunk_index, chunk_id, page_refs"),
        )
        connection = sqlite3.connect(self.path, timeout=10.0, isolation_level=None)
        connection.row_factory = sqlite3.Row
        try:
            for table_name, create_sql, columns in table_specs:
                if self._table_has_documents_fk(connection, table_name):
                    continue
                orphans = self._find_orphan_document_ids(connection, table_name)
                if orphans:
                    logger.warning(
                        "Legacy table '%s' lacks a foreign-key constraint and contains %d orphan row(s); skipping automatic FK migration to prevent data loss.",
                        table_name,
                        len(orphans),
                    )
                    continue

                temp_name = f"{table_name}_fk_migration"
                connection.execute("PRAGMA foreign_keys = OFF")
                connection.execute("BEGIN IMMEDIATE")
                try:
                    connection.execute(f"DROP TABLE IF EXISTS {temp_name}")
                    connection.execute(create_sql.format(table_name=temp_name))
                    connection.execute(
                        f"INSERT INTO {temp_name} ({columns}) SELECT {columns} FROM {table_name}"
                    )
                    connection.execute(f"DROP TABLE {table_name}")
                    connection.execute(f"ALTER TABLE {temp_name} RENAME TO {table_name}")
                    connection.execute("COMMIT")
                except Exception:
                    connection.execute("ROLLBACK")
                    raise
                finally:
                    connection.execute("PRAGMA foreign_keys = ON")

                violations = connection.execute(
                    f"PRAGMA foreign_key_check({table_name})"
                ).fetchall()
                if violations:
                    raise sqlite3.IntegrityError(
                        f"Foreign-key validation failed after migrating {table_name}"
                    )
        finally:
            connection.close()

    def insert_document(
        self,
        *,
        document_id: str,
        original_filename: str,
        storage_key: str,
        status: str,
    ) -> None:
        """Persist one document's approved metadata fields."""
        if Path(storage_key).is_absolute() or PureWindowsPath(storage_key).drive:
            raise ValueError("storage_key must be a relative path")

        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO documents (id, original_filename, storage_key, status)
                VALUES (?, ?, ?, ?)
                """,
                (document_id, original_filename, storage_key, status),
            )
            connection.execute(
                """
                INSERT INTO document_lifecycle (document_id, created_at)
                VALUES (?, CURRENT_TIMESTAMP)
                ON CONFLICT(document_id) DO NOTHING
                """,
                (document_id,),
            )

    def get_document(self, document_id: str) -> dict[str, str] | None:
        """Return a document's metadata or None when it does not exist."""
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT id, original_filename, storage_key, status
                FROM documents
                WHERE id = ?
                """,
                (document_id,),
            ).fetchone()

        return dict(row) if row is not None else None

    def is_deletion_pending(self, document_id: str) -> bool:
        """Return True if deletion has been initiated for the given document."""
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT 1
                FROM document_lifecycle
                WHERE document_id = ? AND deletion_requested_at IS NOT NULL
                """,
                (document_id,),
            ).fetchone()
        return row is not None

    def list_documents(self, *, expected_provider: str = "gemini") -> list[dict[str, Any]]:
        """Return persisted documents in deterministic order without filesystem paths."""
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT
                    d.id AS id,
                    d.original_filename AS original_filename,
                    d.status AS status,
                    dl.created_at AS created_at,
                    dl.deletion_requested_at AS deletion_requested_at,
                    pc.granted AS provider_consent_granted,
                    pc.granted_at AS consent_granted_at,
                    pc.consent_scope AS consent_scope,
                    COALESCE(cc.chunk_count, 0) AS chunk_count
                FROM documents d
                LEFT JOIN document_lifecycle dl
                  ON dl.document_id = d.id
                LEFT JOIN provider_consents pc
                  ON pc.document_id = d.id AND pc.provider = ?
                LEFT JOIN (
                    SELECT document_id, COUNT(*) AS chunk_count
                    FROM chunks
                    GROUP BY document_id
                ) cc
                  ON cc.document_id = d.id
                ORDER BY COALESCE(dl.created_at, '') DESC, d.rowid DESC, d.id ASC
                """,
                (expected_provider,),
            ).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            deletion_pending = item.pop("deletion_requested_at", None) is not None
            consent_granted = bool(item.pop("provider_consent_granted", False))
            consent_scope = item.get("consent_scope")
            if not consent_granted:
                consent_scope = None
                item["consent_scope"] = None
                item["consent_granted_at"] = None
            item["deletion_pending"] = deletion_pending
            item["requires_generation_consent"] = (
                not deletion_pending
                and item["status"] == "ready"
                and (not consent_granted or consent_scope != CONSENT_SCOPE_EMBEDDING_AND_GENERATION)
            )
            results.append(item)
        return results

    def upsert_consent(
        self,
        document_id: str,
        granted: bool,
        *,
        provider: str | None = None,
        consent_scope: str | None = None,
    ) -> None:
        """Insert or update consent without overwriting granted consent with False."""
        with self._connection() as connection:
            doc = connection.execute(
                "SELECT 1 FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if doc is None:
                raise ValueError(f"Document {document_id} not found for consent")

            if provider is not None:
                existing = connection.execute(
                    """
                    SELECT granted FROM provider_consents
                    WHERE document_id = ? AND provider = ?
                    """,
                    (document_id, provider),
                ).fetchone()
                if existing is not None and bool(existing["granted"]) and not granted:
                    raise ValueError(
                        "Previously granted consent cannot be overwritten with False"
                    )

                effective_scope = consent_scope if granted else None
                connection.execute(
                    """
                    INSERT INTO provider_consents (
                        document_id, provider, granted, granted_at, consent_scope
                    )
                    VALUES (?, ?, ?, CURRENT_TIMESTAMP, ?)
                    ON CONFLICT(document_id, provider) DO UPDATE
                    SET granted = excluded.granted,
                        granted_at = CURRENT_TIMESTAMP,
                        consent_scope = COALESCE(
                            excluded.consent_scope,
                            provider_consents.consent_scope
                        )
                    WHERE provider_consents.granted = 0 OR excluded.granted = 1
                    """,
                    (document_id, provider, granted, effective_scope),
                )
                return

            existing = connection.execute(
                "SELECT granted FROM consents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            if existing is not None and bool(existing["granted"]) and not granted:
                raise ValueError("Previously granted consent cannot be overwritten with False")

            connection.execute(
                """
                INSERT INTO consents (document_id, granted, granted_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(document_id) DO UPDATE
                SET granted = excluded.granted,
                    granted_at = CURRENT_TIMESTAMP
                WHERE consents.granted = 0 OR excluded.granted = 1
                """,
                (document_id, granted),
            )

    def get_consent(
        self,
        document_id: str,
        *,
        provider: str | None = None,
    ) -> bool | None:
        """Return True/False if consent exists (optionally scoped by provider), else None."""
        with self._connection() as connection:
            if provider is not None:
                row = connection.execute(
                    """
                    SELECT granted FROM provider_consents
                    WHERE document_id = ? AND provider = ?
                    """,
                    (document_id, provider),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    SELECT granted FROM consents WHERE document_id = ?
                    """,
                    (document_id,),
                ).fetchone()
            return bool(row["granted"]) if row is not None else None

    def get_consent_scope(
        self,
        document_id: str,
        *,
        provider: str = "gemini",
    ) -> str | None:
        """Return the granted consent_scope for a provider, or None if absent/ungranted."""
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT granted, consent_scope FROM provider_consents
                WHERE document_id = ? AND provider = ?
                """,
                (document_id, provider),
            ).fetchone()
            if row is None or not bool(row["granted"]):
                return None
            scope = row["consent_scope"]
            return str(scope) if isinstance(scope, str) and scope else None

    def insert_chunk(
        self,
        *,
        id: str,
        document_id: str,
        chunk_index: int,
        chunk_id: str,
        page_refs: str | None,
        embedding_identity: str | None = None,
    ) -> None:
        """Persist chunk metadata (no raw text)."""
        with self._connection() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO chunks (
                    id, document_id, chunk_index, chunk_id, page_refs, embedding_identity
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (id, document_id, chunk_index, chunk_id, page_refs, embedding_identity),
            )

    def replace_chunks(
        self,
        document_id: str,
        chunks: Sequence[dict[str, Any]],
        *,
        embedding_identity: str | None = None,
    ) -> None:
        """Atomically replace all chunk metadata rows for a document."""
        with self._connection() as connection:
            doc = connection.execute(
                "SELECT 1 FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if doc is None:
                raise ValueError(f"Document {document_id} not found for chunk persistence")

            connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            connection.executemany(
                """
                INSERT INTO chunks (
                    id, document_id, chunk_index, chunk_id, page_refs, embedding_identity
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk["id"],
                        document_id,
                        chunk["chunk_index"],
                        chunk["chunk_id"],
                        chunk["page_refs"],
                        chunk.get("embedding_identity", embedding_identity),
                    )
                    for chunk in chunks
                ],
            )

    def get_chunks(self, document_id: str) -> list[dict[str, Any]]:
        """Return ordered chunk metadata rows for a document."""
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, document_id, chunk_index, chunk_id, page_refs, embedding_identity
                FROM chunks
                WHERE document_id = ?
                ORDER BY chunk_index ASC
                """,
                (document_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def atomic_status_transition(
        self,
        document_id: str,
        expected_current: str,
        new_status: str,
    ) -> bool:
        """Attempt to set status from expected_current to new_status atomically."""
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE documents SET status = ? WHERE id = ? AND status = ?
                """,
                (new_status, document_id, expected_current),
            )
            return cursor.rowcount == 1

    def claim_for_embedding(
        self,
        document_id: str,
        expected_current: str,
        *,
        provider: str = "gemini",
        consent_scope: str | None = None,
    ) -> bool:
        """Atomically record provider-scoped granted consent and claim for embedding."""
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE documents
                SET status = 'embedding'
                WHERE id = ?
                  AND status = ?
                  AND NOT EXISTS (
                      SELECT 1 FROM document_lifecycle dl
                      WHERE dl.document_id = documents.id
                        AND dl.deletion_requested_at IS NOT NULL
                  )
                """,
                (document_id, expected_current),
            )
            if cursor.rowcount != 1:
                return False

            connection.execute(
                """
                INSERT INTO provider_consents (
                    document_id, provider, granted, granted_at, consent_scope
                )
                VALUES (?, ?, 1, CURRENT_TIMESTAMP, ?)
                ON CONFLICT(document_id, provider) DO UPDATE
                SET granted = 1,
                    granted_at = CURRENT_TIMESTAMP,
                    consent_scope = COALESCE(
                        excluded.consent_scope,
                        provider_consents.consent_scope
                    )
                """,
                (document_id, provider, consent_scope),
            )
            return True

    def is_document_indexed(
        self,
        document_id: str,
        *,
        expected_provider: str = "gemini",
        expected_embedding_identity: str | None = None,
    ) -> bool:
        """Return True only when ready, consented for provider, and chunks match identity."""
        with self._connection() as connection:
            if expected_embedding_identity is not None:
                row = connection.execute(
                    """
                    SELECT 1
                    FROM documents d
                    JOIN provider_consents pc
                      ON pc.document_id = d.id AND pc.provider = ?
                    WHERE d.id = ?
                      AND d.status = 'ready'
                      AND NOT EXISTS (
                          SELECT 1 FROM document_lifecycle dl
                          WHERE dl.document_id = d.id
                            AND dl.deletion_requested_at IS NOT NULL
                      )
                      AND pc.granted = 1
                      AND EXISTS (
                          SELECT 1 FROM chunks ch
                          WHERE ch.document_id = d.id
                            AND ch.embedding_identity = ?
                      )
                    """,
                    (expected_provider, document_id, expected_embedding_identity),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    SELECT 1
                    FROM documents d
                    JOIN provider_consents pc
                      ON pc.document_id = d.id AND pc.provider = ?
                    WHERE d.id = ?
                      AND d.status = 'ready'
                      AND NOT EXISTS (
                          SELECT 1 FROM document_lifecycle dl
                          WHERE dl.document_id = d.id
                            AND dl.deletion_requested_at IS NOT NULL
                      )
                      AND pc.granted = 1
                      AND EXISTS (
                          SELECT 1 FROM chunks ch
                          WHERE ch.document_id = d.id
                            AND ch.embedding_identity IS NOT NULL
                            AND ch.embedding_identity != ''
                      )
                    """,
                    (expected_provider, document_id),
                ).fetchone()
            return row is not None

    def get_eligible_indexed_chunks(
        self,
        *,
        expected_provider: str = "gemini",
        expected_embedding_identity: str = "gemini:gemini-embedding-2:1536",
        required_consent_scope: str | None = None,
        allowed_document_ids: Sequence[str] | None = None,
    ) -> dict[str, IndexedChunkMetadata]:
        """Return authoritative metadata for chunks matching provider, consent scope, and embedding identity."""
        scope_clause = ""
        params: list[Any] = [expected_provider, expected_embedding_identity]
        if required_consent_scope is not None:
            scope_clause = "AND pc.consent_scope = ?"
            params.append(required_consent_scope)

        doc_filter_clause = ""
        if allowed_document_ids is not None:
            unique_doc_ids = [
                did for did in dict.fromkeys(allowed_document_ids) if isinstance(did, str) and did
            ]
            if not unique_doc_ids:
                return {}
            doc_placeholders = ", ".join("?" for _ in unique_doc_ids)
            doc_filter_clause = f"AND d.id IN ({doc_placeholders})"
            params.extend(unique_doc_ids)

        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT
                    ch.id AS point_id,
                    ch.document_id AS document_id,
                    ch.chunk_index AS chunk_index,
                    ch.chunk_id AS chunk_id,
                    ch.page_refs AS page_refs,
                    ch.embedding_identity AS embedding_identity,
                    d.original_filename AS original_filename
                FROM documents d
                JOIN provider_consents pc
                  ON pc.document_id = d.id AND pc.provider = ?
                JOIN chunks ch ON ch.document_id = d.id
                WHERE d.status = 'ready'
                  AND NOT EXISTS (
                      SELECT 1 FROM document_lifecycle dl
                      WHERE dl.document_id = d.id
                        AND dl.deletion_requested_at IS NOT NULL
                  )
                  AND pc.granted = 1
                  AND ch.embedding_identity = ?
                  {scope_clause}
                  {doc_filter_clause}
                ORDER BY d.id ASC, ch.chunk_index ASC
                """,
                params,
            ).fetchall()

        eligible: dict[str, IndexedChunkMetadata] = {}
        seen_doc_indices: set[tuple[str, int]] = set()
        for row in rows:
            meta = _validate_indexed_chunk_row(
                row,
                expected_embedding_identity=expected_embedding_identity,
            )
            if meta is None:
                continue
            doc_index_key = (meta.document_id, meta.chunk_index)
            if doc_index_key in seen_doc_indices:
                continue
            seen_doc_indices.add(doc_index_key)
            eligible[meta.point_id] = meta
        return eligible

    def get_eligible_chunks_by_ids(
        self,
        point_ids: Sequence[str],
        *,
        expected_provider: str = "gemini",
        expected_embedding_identity: str = "gemini:gemini-embedding-2:1536",
        required_consent_scope: str | None = None,
        allowed_document_ids: Sequence[str] | None = None,
    ) -> dict[str, IndexedChunkMetadata]:
        """Re-validate eligibility, provider consent, scope, and embedding identity for point IDs."""
        unique_ids = [pid for pid in dict.fromkeys(point_ids) if isinstance(pid, str) and pid]
        if not unique_ids:
            return {}

        placeholders = ", ".join("?" for _ in unique_ids)
        scope_clause = ""
        params: list[Any] = [expected_provider, *unique_ids, expected_embedding_identity]
        if required_consent_scope is not None:
            scope_clause = "AND pc.consent_scope = ?"
            params.append(required_consent_scope)

        doc_filter_clause = ""
        if allowed_document_ids is not None:
            unique_doc_ids = [
                did for did in dict.fromkeys(allowed_document_ids) if isinstance(did, str) and did
            ]
            if not unique_doc_ids:
                return {}
            doc_placeholders = ", ".join("?" for _ in unique_doc_ids)
            doc_filter_clause = f"AND d.id IN ({doc_placeholders})"
            params.extend(unique_doc_ids)

        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT
                    ch.id AS point_id,
                    ch.document_id AS document_id,
                    ch.chunk_index AS chunk_index,
                    ch.chunk_id AS chunk_id,
                    ch.page_refs AS page_refs,
                    ch.embedding_identity AS embedding_identity,
                    d.original_filename AS original_filename
                FROM documents d
                JOIN provider_consents pc
                  ON pc.document_id = d.id AND pc.provider = ?
                JOIN chunks ch ON ch.document_id = d.id
                WHERE ch.id IN ({placeholders})
                  AND d.status = 'ready'
                  AND NOT EXISTS (
                      SELECT 1 FROM document_lifecycle dl
                      WHERE dl.document_id = d.id
                        AND dl.deletion_requested_at IS NOT NULL
                  )
                  AND pc.granted = 1
                  AND ch.embedding_identity = ?
                  {scope_clause}
                  {doc_filter_clause}
                """,
                params,
            ).fetchall()

        eligible: dict[str, IndexedChunkMetadata] = {}
        for row in rows:
            meta = _validate_indexed_chunk_row(
                row,
                expected_embedding_identity=expected_embedding_identity,
            )
            if meta is not None:
                eligible[meta.point_id] = meta
        return eligible

    def recover_interrupted_embeddings(self) -> int:
        """Transition interrupted 'embedding' documents to 'failed' on startup.

        Assumes a single-process synchronous MVP with no background workers:
        no embedding request can be actively running during application startup.
        This strategy must be reconsidered before multi-worker deployment.
        """
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE documents
                SET status = 'failed'
                WHERE status = 'embedding'
                """
            )
            return cursor.rowcount

    def migrate_legacy_unindexed_documents(
        self,
        *,
        expected_provider: str = "gemini",
        expected_embedding_identity: str = "gemini:gemini-embedding-2:1536",
    ) -> int:
        """Move unindexed or incompatible-provider 'ready' documents to 'awaiting_consent'.

        Preserves original files, document rows, historical consents, and chunk rows.
        """
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE documents
                SET status = 'awaiting_consent'
                WHERE status = 'ready'
                  AND NOT EXISTS (
                      SELECT 1 FROM document_lifecycle dl
                      WHERE dl.document_id = documents.id
                        AND dl.deletion_requested_at IS NOT NULL
                  )
                  AND (
                    NOT EXISTS (
                        SELECT 1 FROM provider_consents pc
                        WHERE pc.document_id = documents.id
                          AND pc.provider = ?
                          AND pc.granted = 1
                    )
                    OR NOT EXISTS (
                        SELECT 1 FROM chunks ch
                        WHERE ch.document_id = documents.id
                          AND ch.embedding_identity = ?
                    )
                    OR EXISTS (
                        SELECT 1 FROM chunks ch
                        WHERE ch.document_id = documents.id
                          AND (ch.embedding_identity IS NULL OR ch.embedding_identity != ?)
                    )
                  )
                """,
                (expected_provider, expected_embedding_identity, expected_embedding_identity),
            )
            return cursor.rowcount

    def update_document_status(self, document_id: str, status: str) -> None:
        """Update the status column for a document.

        Raises if the document does not exist.
        """
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE documents SET status = ? WHERE id = ?
                """,
                (status, document_id),
            )
            if cursor.rowcount == 0:
                raise ValueError(
                    f"Document {document_id} not found for status update"
                )

    def claim_for_deletion(self, document_id: str) -> tuple[str, dict[str, Any] | None]:
        """Atomically mark a document ineligible before external deletion cleanup.

        Returns ``("not_found", None)``, ``("conflict_active", doc)`` when the
        document is actively processing or embedding, or ``("claimed", doc)``.
        """
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE documents
                SET status = 'failed'
                WHERE id = ?
                  AND status NOT IN ('processing', 'embedding')
                """,
                (document_id,),
            )
            row = connection.execute(
                """
                SELECT id, original_filename, storage_key, status
                FROM documents
                WHERE id = ?
                """,
                (document_id,),
            ).fetchone()
            if row is None:
                return ("not_found", None)
            doc = dict(row)
            if cursor.rowcount == 1:
                connection.execute(
                    """
                    INSERT INTO document_lifecycle (
                        document_id, created_at, deletion_requested_at
                    )
                    VALUES (?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)
                    ON CONFLICT(document_id) DO UPDATE
                    SET deletion_requested_at = COALESCE(
                        document_lifecycle.deletion_requested_at,
                        CURRENT_TIMESTAMP
                    )
                    """,
                    (document_id,),
                )
                return ("claimed", doc)
            return ("conflict_active", doc)

    def delete_document_records(self, document_id: str) -> bool:
        """Delete SQLite metadata strictly scoped to one document ID."""
        with self._connection() as connection:
            connection.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            connection.execute(
                "DELETE FROM provider_consents WHERE document_id = ?", (document_id,)
            )
            connection.execute("DELETE FROM consents WHERE document_id = ?", (document_id,))
            connection.execute(
                "DELETE FROM document_lifecycle WHERE document_id = ?", (document_id,)
            )
            cursor = connection.execute("DELETE FROM documents WHERE id = ?", (document_id,))
            return cursor.rowcount == 1

    @staticmethod
    def _row_to_agent_approval(row: sqlite3.Row) -> AgentApprovalRecord:
        raw_docs = json.loads(row["allowed_document_ids"])
        if not isinstance(raw_docs, list):
            raise TypeError("Corrupt allowed_document_ids in agent_approvals")
        docs = tuple(str(item) for item in raw_docs if isinstance(item, str) and item)
        return AgentApprovalRecord(
            id=str(row["id"]),
            operation=str(row["operation"]),
            bound_question=str(row["bound_question"]),
            allowed_document_ids=docs,
            share_generated_answer=bool(row["share_generated_answer"]),
            share_source_metadata=bool(row["share_source_metadata"]),
            share_source_excerpts=bool(row["share_source_excerpts"]),
            created_at=str(row["created_at"]),
            expires_at=str(row["expires_at"]),
            expires_at_epoch=float(row["expires_at_epoch"]),
            revoked_at=str(row["revoked_at"]) if row["revoked_at"] is not None else None,
            max_uses=int(row["max_uses"]),
            use_count=int(row["use_count"]),
            last_used_at=(
                str(row["last_used_at"]) if row["last_used_at"] is not None else None
            ),
        )

    def create_agent_approval(
        self,
        *,
        approval_id: str,
        operation: str,
        bound_question: str,
        allowed_document_ids: Sequence[str],
        share_generated_answer: bool,
        share_source_metadata: bool,
        share_source_excerpts: bool,
        ttl_seconds: int,
        max_uses: int = 1,
        now_epoch: float | None = None,
    ) -> AgentApprovalRecord:
        """Persist a short-lived human-approved agent execution record."""
        unique_docs = tuple(
            sorted({did for did in allowed_document_ids if isinstance(did, str) and did})
        )
        if not unique_docs:
            raise ValueError("allowed_document_ids must contain at least one document ID")
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        if max_uses <= 0:
            raise ValueError("max_uses must be positive")

        current_epoch = time.time() if now_epoch is None else float(now_epoch)
        expires_epoch = current_epoch + float(ttl_seconds)
        created_iso = datetime.fromtimestamp(current_epoch, tz=UTC).isoformat()
        expires_iso = datetime.fromtimestamp(expires_epoch, tz=UTC).isoformat()

        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO agent_approvals (
                    id,
                    operation,
                    bound_question,
                    allowed_document_ids,
                    share_generated_answer,
                    share_source_metadata,
                    share_source_excerpts,
                    created_at,
                    expires_at,
                    expires_at_epoch,
                    revoked_at,
                    max_uses,
                    use_count,
                    last_used_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, 0, NULL)
                """,
                (
                    approval_id,
                    operation,
                    bound_question,
                    json.dumps(list(unique_docs)),
                    int(bool(share_generated_answer)),
                    int(bool(share_source_metadata)),
                    int(bool(share_source_excerpts)),
                    created_iso,
                    expires_iso,
                    expires_epoch,
                    max_uses,
                ),
            )
            row = connection.execute(
                "SELECT * FROM agent_approvals WHERE id = ?",
                (approval_id,),
            ).fetchone()
            assert row is not None
            return self._row_to_agent_approval(row)

    def get_agent_approval(self, approval_id: str) -> AgentApprovalRecord | None:
        """Return one approval record by ID or None."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT * FROM agent_approvals WHERE id = ?",
                (approval_id,),
            ).fetchone()
        return self._row_to_agent_approval(row) if row is not None else None

    def list_agent_approvals(self) -> list[AgentApprovalRecord]:
        """List approval records ordered newest first."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT * FROM agent_approvals ORDER BY created_at DESC, rowid DESC"
            ).fetchall()
        return [self._row_to_agent_approval(row) for row in rows]

    def revoke_agent_approval(
        self,
        approval_id: str,
        *,
        now_epoch: float | None = None,
    ) -> AgentApprovalRecord | None:
        """Idempotently revoke an existing approval record."""
        current_epoch = time.time() if now_epoch is None else float(now_epoch)
        revoked_iso = datetime.fromtimestamp(current_epoch, tz=UTC).isoformat()
        with self._connection() as connection:
            connection.execute(
                """
                UPDATE agent_approvals
                SET revoked_at = COALESCE(revoked_at, ?)
                WHERE id = ?
                """,
                (revoked_iso, approval_id),
            )
            row = connection.execute(
                "SELECT * FROM agent_approvals WHERE id = ?",
                (approval_id,),
            ).fetchone()
        return self._row_to_agent_approval(row) if row is not None else None

    def claim_agent_approval(
        self,
        approval_id: str,
        *,
        operation: str,
        question: str,
        requested_document_ids: Sequence[str] | None = None,
        now_epoch: float | None = None,
    ) -> tuple[str, AgentApprovalRecord | None]:
        """Atomically validate and consume one use of a scoped human approval."""
        current_epoch = time.time() if now_epoch is None else float(now_epoch)
        used_iso = datetime.fromtimestamp(current_epoch, tz=UTC).isoformat()

        connection = sqlite3.connect(self.path, timeout=10.0, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM agent_approvals WHERE id = ?",
                (approval_id,),
            ).fetchone()
            if row is None:
                connection.execute("ROLLBACK")
                return ("not_found", None)

            record = self._row_to_agent_approval(row)
            if record.revoked_at is not None:
                connection.execute("ROLLBACK")
                return ("revoked", None)
            if record.expires_at_epoch <= current_epoch:
                connection.execute("ROLLBACK")
                return ("expired", None)
            if record.operation != operation:
                connection.execute("ROLLBACK")
                return ("operation_mismatch", None)
            if record.bound_question != question:
                connection.execute("ROLLBACK")
                return ("question_mismatch", None)

            if requested_document_ids is not None:
                cleaned_req = [
                    did for did in requested_document_ids if isinstance(did, str) and did
                ]
                if (
                    not cleaned_req
                    or len(cleaned_req) != len(requested_document_ids)
                    or not set(cleaned_req).issubset(set(record.allowed_document_ids))
                ):
                    connection.execute("ROLLBACK")
                    return ("scope_violation", None)

            if record.use_count >= record.max_uses:
                connection.execute("ROLLBACK")
                return ("already_used", None)

            cursor = connection.execute(
                """
                UPDATE agent_approvals
                SET use_count = use_count + 1,
                    last_used_at = ?
                WHERE id = ?
                  AND revoked_at IS NULL
                  AND expires_at_epoch > ?
                  AND use_count < max_uses
                """,
                (used_iso, approval_id, current_epoch),
            )
            if cursor.rowcount != 1:
                connection.execute("ROLLBACK")
                return ("already_used", None)

            updated_row = connection.execute(
                "SELECT * FROM agent_approvals WHERE id = ?",
                (approval_id,),
            ).fetchone()
            connection.execute("COMMIT")
            assert updated_row is not None
            return ("claimed", self._row_to_agent_approval(updated_row))
        except Exception:
            try:
                connection.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            connection.close()

    def is_agent_approval_still_valid(
        self,
        approval_id: str,
        *,
        now_epoch: float | None = None,
    ) -> bool:
        """Re-check post-generation that an approval was not revoked or expired."""
        current_epoch = time.time() if now_epoch is None else float(now_epoch)
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT 1
                FROM agent_approvals
                WHERE id = ?
                  AND revoked_at IS NULL
                  AND expires_at_epoch > ?
                """,
                (approval_id, current_epoch),
            ).fetchone()
        return row is not None

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=10.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()
