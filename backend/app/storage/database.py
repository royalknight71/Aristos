import logging
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path, PureWindowsPath
from typing import Any

logger = logging.getLogger(__name__)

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
    FOREIGN KEY (document_id) REFERENCES documents(id)
)
"""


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

        self._ensure_foreign_keys()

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
                "orphan_consent_ids": self._find_orphan_document_ids(connection, "consents"),
                "orphan_chunk_ids": self._find_orphan_document_ids(connection, "chunks"),
            }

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

    def upsert_consent(self, document_id: str, granted: bool) -> None:
        """Insert or update consent without overwriting granted consent with False."""
        with self._connection() as connection:
            doc = connection.execute(
                "SELECT 1 FROM documents WHERE id = ?",
                (document_id,),
            ).fetchone()
            if doc is None:
                raise ValueError(f"Document {document_id} not found for consent")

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

    def get_consent(self, document_id: str) -> bool | None:
        """Return True/False if consent exists, otherwise None."""
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT granted FROM consents WHERE document_id = ?
                """,
                (document_id,),
            ).fetchone()
            return bool(row["granted"]) if row is not None else None

    def insert_chunk(
        self,
        *,
        id: str,
        document_id: str,
        chunk_index: int,
        chunk_id: str,
        page_refs: str | None,
    ) -> None:
        """Persist chunk metadata (no raw text)."""
        with self._connection() as connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO chunks (id, document_id, chunk_index, chunk_id, page_refs)
                VALUES (?, ?, ?, ?, ?)
                """,
                (id, document_id, chunk_index, chunk_id, page_refs),
            )

    def replace_chunks(self, document_id: str, chunks: Sequence[dict[str, Any]]) -> None:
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
                INSERT INTO chunks (id, document_id, chunk_index, chunk_id, page_refs)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        chunk["id"],
                        document_id,
                        chunk["chunk_index"],
                        chunk["chunk_id"],
                        chunk["page_refs"],
                    )
                    for chunk in chunks
                ],
            )

    def get_chunks(self, document_id: str) -> list[dict[str, Any]]:
        """Return ordered chunk metadata rows for a document."""
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, document_id, chunk_index, chunk_id, page_refs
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

    def claim_for_embedding(self, document_id: str, expected_current: str) -> bool:
        """Atomically record granted consent and claim a document for embedding."""
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE documents SET status = 'embedding' WHERE id = ? AND status = ?
                """,
                (document_id, expected_current),
            )
            if cursor.rowcount != 1:
                return False

            connection.execute(
                """
                INSERT INTO consents (document_id, granted, granted_at)
                VALUES (?, 1, CURRENT_TIMESTAMP)
                ON CONFLICT(document_id) DO UPDATE
                SET granted = 1,
                    granted_at = CURRENT_TIMESTAMP
                """,
                (document_id,),
            )
            return True

    def is_document_indexed(self, document_id: str) -> bool:
        """Return True only when status is ready, consent is granted, and chunks exist."""
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT 1
                FROM documents d
                JOIN consents c ON c.document_id = d.id
                WHERE d.id = ?
                  AND d.status = 'ready'
                  AND c.granted = 1
                  AND EXISTS (SELECT 1 FROM chunks ch WHERE ch.document_id = d.id)
                """,
                (document_id,),
            ).fetchone()
            return row is not None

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

    def migrate_legacy_unindexed_documents(self) -> int:
        """Move legacy Day 2 unindexed 'ready' documents back to 'awaiting_consent'."""
        with self._connection() as connection:
            cursor = connection.execute(
                """
                UPDATE documents
                SET status = 'awaiting_consent'
                WHERE status = 'ready'
                  AND (
                    NOT EXISTS (
                        SELECT 1 FROM consents c
                        WHERE c.document_id = documents.id AND c.granted = 1
                    )
                    OR NOT EXISTS (
                        SELECT 1 FROM chunks ch
                        WHERE ch.document_id = documents.id
                    )
                  )
                """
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
