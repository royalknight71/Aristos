import sqlite3

from app.storage.database import SQLiteDatabase


def test_database_initialization_creates_parent_directory_and_file(tmp_path) -> None:
    database_path = tmp_path / "nested" / "aristos.sqlite"

    SQLiteDatabase(database_path).initialize()

    assert database_path.is_file()


def test_documents_table_has_exact_approved_schema(tmp_path) -> None:
    database_path = tmp_path / "aristos.sqlite"
    SQLiteDatabase(database_path).initialize()

    with sqlite3.connect(database_path) as connection:
        columns = connection.execute("PRAGMA table_info(documents)").fetchall()

    assert [(column[1], column[2]) for column in columns] == [
        ("id", "TEXT"),
        ("original_filename", "TEXT"),
        ("storage_key", "TEXT"),
        ("status", "TEXT"),
    ]
    assert columns[0][5] == 1
    assert all(column[3] == 1 for column in columns[1:])


def test_document_metadata_can_be_inserted_and_retrieved(tmp_path) -> None:
    database = SQLiteDatabase(tmp_path / "aristos.sqlite")
    database.initialize()

    database.insert_document(
        document_id="doc-1",
        original_filename="spec.md",
        storage_key="documents/doc-1/spec.md",
        status="ready",
    )

    assert database.get_document("doc-1") == {
        "id": "doc-1",
        "original_filename": "spec.md",
        "storage_key": "documents/doc-1/spec.md",
        "status": "ready",
    }
    assert database.get_document("missing") is None


def test_repeated_initialization_preserves_existing_metadata(tmp_path) -> None:
    database = SQLiteDatabase(tmp_path / "aristos.sqlite")
    database.initialize()
    database.insert_document(
        document_id="doc-1",
        original_filename="spec.md",
        storage_key="documents/doc-1/spec.md",
        status="ready",
    )

    database.initialize()

    assert database.get_document("doc-1") == {
        "id": "doc-1",
        "original_filename": "spec.md",
        "storage_key": "documents/doc-1/spec.md",
        "status": "ready",
    }


def test_storage_key_rejects_absolute_paths(tmp_path) -> None:
    database = SQLiteDatabase(tmp_path / "aristos.sqlite")
    database.initialize()

    try:
        database.insert_document(
            document_id="doc-1",
            original_filename="spec.md",
            storage_key=str(tmp_path / "spec.md"),
            status="ready",
        )
    except ValueError as error:
        assert str(error) == "storage_key must be a relative path"
    else:
        raise AssertionError("absolute storage keys must be rejected")


def test_foreign_keys_enforced_on_every_connection(tmp_path) -> None:
    import pytest

    database = SQLiteDatabase(tmp_path / "aristos.sqlite")
    database.initialize()

    status = database.get_foreign_key_status()
    assert status["consents_has_fk"] is True
    assert status["chunks_has_fk"] is True

    with database._connection() as connection:
        fk_enabled = connection.execute("PRAGMA foreign_keys").fetchone()[0]
        assert fk_enabled == 1

    with pytest.raises(sqlite3.IntegrityError):
        database.insert_chunk(
            id="chunk-orphan",
            document_id="missing-doc",
            chunk_index=0,
            chunk_id="missing-doc_c0",
            page_refs="[]",
        )


def test_legacy_tables_without_foreign_keys_and_no_orphans_migrate_idempotently(
    tmp_path,
) -> None:
    database_path = tmp_path / "legacy_clean.sqlite"
    with sqlite3.connect(database_path) as conn:
        conn.execute(
            """
            CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                original_filename TEXT NOT NULL,
                storage_key TEXT NOT NULL,
                status TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE consents (
                document_id TEXT PRIMARY KEY,
                granted BOOLEAN NOT NULL,
                granted_at TIMESTAMP NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_id TEXT NOT NULL,
                page_refs TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO documents VALUES ('doc-1', 'spec.md', 'doc-1.md', 'ready')"
        )
        conn.execute(
            "INSERT INTO consents VALUES ('doc-1', 1, '2026-11-06 09:51:29')"
        )
        conn.execute(
            "INSERT INTO chunks VALUES ('pt-1', 'doc-1', 0, 'doc-1_c0', '[]')"
        )

    database = SQLiteDatabase(database_path)
    database.initialize()
    database.initialize()  # Idempotent

    status = database.get_foreign_key_status()
    assert status["consents_has_fk"] is True
    assert status["chunks_has_fk"] is True
    assert status["orphan_consent_ids"] == []
    assert status["orphan_chunk_ids"] == []

    # Valid records are preserved
    assert database.get_document("doc-1") == {
        "id": "doc-1",
        "original_filename": "spec.md",
        "storage_key": "doc-1.md",
        "status": "ready",
    }
    assert database.get_consent("doc-1") is True
    assert len(database.get_chunks("doc-1")) == 1


def test_legacy_tables_with_orphan_consent_preserve_data_and_report_blocker(
    tmp_path,
) -> None:
    database_path = tmp_path / "legacy_orphan.sqlite"
    with sqlite3.connect(database_path) as conn:
        conn.execute(
            """
            CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                original_filename TEXT NOT NULL,
                storage_key TEXT NOT NULL,
                status TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE consents (
                document_id TEXT PRIMARY KEY,
                granted BOOLEAN NOT NULL,
                granted_at TIMESTAMP NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_id TEXT NOT NULL,
                page_refs TEXT
            )
            """
        )
        conn.execute(
            "INSERT INTO documents VALUES ('doc-1', 'spec.md', 'doc-1.md', 'ready')"
        )
        conn.execute(
            "INSERT INTO consents VALUES ('doc-1', 1, '2026-11-06 09:51:29')"
        )
        conn.execute(
            "INSERT INTO consents VALUES ('orphan-id', 1, '2026-11-06 09:51:29')"
        )

    database = SQLiteDatabase(database_path)
    database.initialize()

    status = database.get_foreign_key_status()
    assert status["consents_has_fk"] is False
    assert status["chunks_has_fk"] is True
    assert status["orphan_consent_ids"] == ["orphan-id"]
    # Neither valid records nor pre-existing orphan records are silently deleted
    assert database.get_consent("doc-1") is True
    assert database.get_consent("orphan-id") is True


def test_legacy_openai_database_migration_is_idempotent_and_preserves_history(
    tmp_path,
) -> None:
    database_path = tmp_path / "legacy_openai.sqlite"
    with sqlite3.connect(database_path) as conn:
        conn.execute(
            """
            CREATE TABLE documents (
                id TEXT PRIMARY KEY,
                original_filename TEXT NOT NULL,
                storage_key TEXT NOT NULL,
                status TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE consents (
                document_id TEXT PRIMARY KEY,
                granted BOOLEAN NOT NULL,
                granted_at TIMESTAMP NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE chunks (
                id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_id TEXT NOT NULL,
                page_refs TEXT,
                FOREIGN KEY (document_id) REFERENCES documents(id)
            )
            """
        )
        conn.execute(
            "INSERT INTO documents VALUES ('doc-openai', 'old.pdf', 'doc-openai.pdf', 'ready')"
        )
        conn.execute(
            "INSERT INTO consents VALUES ('doc-openai', 1, '2026-11-06 09:51:29')"
        )
        conn.execute(
            "INSERT INTO consents VALUES ('orphan-id', 1, '2026-11-06 09:51:29')"
        )
        conn.execute(
            "INSERT INTO chunks VALUES ('pt-openai', 'doc-openai', 0, 'doc-openai_c0', '[1]')"
        )

    database = SQLiteDatabase(database_path)
    database.initialize()
    database.initialize()

    fk_status = database.get_foreign_key_status()
    assert fk_status["provider_consents_has_fk"] is True
    assert fk_status["orphan_consent_ids"] == ["orphan-id"]

    migrated_first = database.migrate_legacy_unindexed_documents(
        expected_provider="gemini",
        expected_embedding_identity="gemini:gemini-embedding-2:1536",
    )
    migrated_second = database.migrate_legacy_unindexed_documents(
        expected_provider="gemini",
        expected_embedding_identity="gemini:gemini-embedding-2:1536",
    )
    assert migrated_first == 1
    assert migrated_second == 0

    assert database.get_document("doc-openai")["status"] == "awaiting_consent"
    assert database.get_consent("doc-openai") is True
    assert database.get_consent("orphan-id") is True
    assert database.get_consent("doc-openai", provider="gemini") is None
    assert database.get_chunks("doc-openai")[0]["embedding_identity"] is None
    assert (
        database.is_document_indexed(
            "doc-openai",
            expected_provider="gemini",
            expected_embedding_identity="gemini:gemini-embedding-2:1536",
        )
        is False
    )
    assert (
        database.get_eligible_indexed_chunks(
            expected_provider="gemini",
            expected_embedding_identity="gemini:gemini-embedding-2:1536",
        )
        == {}
    )
