"""Tests for the SQLite document and chunk metadata store."""

import hashlib
import sqlite3
from contextlib import closing

import pytest

from app import database
from app.services.chunking import TextChunk


def make_chunk(index: int, page: int, text: str) -> TextChunk:
    return TextChunk(
        chunk_index=index,
        page_number=page,
        text=text,
        character_count=len(text),
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
    )


def make_document(document_id: str = "doc-1") -> dict[str, str | int]:
    return {
        "document_id": document_id,
        "original_filename": f"{document_id}.pdf",
        "stored_filename": f"{document_id}.pdf",
        "page_count": 2,
        "character_count": 80,
        "uploaded_at": "2026-01-01T00:00:00+00:00",
        "file_hash": hashlib.sha256(document_id.encode("utf-8")).hexdigest(),
    }


def count_rows(table: str) -> int:
    with closing(database.get_connection()) as connection:
        row = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
    return int(row[0])


def test_save_and_read_document_with_chunks(database_path):
    chunks = [
        make_chunk(0, 1, "Attendance requirement is 75 percent."),
        make_chunk(1, 2, "Leave policy allows 10 days."),
    ]

    chunk_ids = database.save_document_with_chunks(make_document(), chunks)

    assert database_path.exists()
    assert len(chunk_ids) == 2
    assert len(set(chunk_ids)) == 2

    document = database.get_document("doc-1")
    assert document == make_document()

    stored_chunks = database.get_document_chunks("doc-1")
    assert [row["chunk_id"] for row in stored_chunks] == chunk_ids
    assert [row["chunk_index"] for row in stored_chunks] == [0, 1]
    assert [row["page_number"] for row in stored_chunks] == [1, 2]
    assert [row["text"] for row in stored_chunks] == [c.text for c in chunks]
    assert [row["content_hash"] for row in stored_chunks] == [
        c.content_hash for c in chunks
    ]
    assert all(row["document_id"] == "doc-1" for row in stored_chunks)


def test_lookup_by_chunk_ids_includes_document_metadata():
    chunks = [
        make_chunk(0, 1, "First chunk."),
        make_chunk(1, 2, "Second chunk."),
    ]
    chunk_ids = database.save_document_with_chunks(make_document(), chunks)

    rows = database.get_chunks_by_ids([chunk_ids[1], chunk_ids[0]])

    assert set(rows) == set(chunk_ids)
    assert rows[chunk_ids[0]]["text"] == "First chunk."
    assert rows[chunk_ids[1]]["page_number"] == 2
    assert rows[chunk_ids[0]]["original_filename"] == "doc-1.pdf"
    assert database.get_chunks_by_ids([]) == {}


def test_missing_lookups_return_empty_values():
    assert database.get_document("does-not-exist") is None
    assert database.get_document_chunks("does-not-exist") == []
    assert database.get_chunks_by_ids([12345]) == {}


def test_duplicate_document_id_rolls_back_new_chunks():
    database.save_document_with_chunks(
        make_document(), [make_chunk(0, 1, "Original chunk.")]
    )

    renamed_chunks = [
        make_chunk(0, 1, "New chunk one."),
        make_chunk(1, 2, "New chunk two."),
    ]
    with pytest.raises(sqlite3.IntegrityError):
        database.save_document_with_chunks(make_document(), renamed_chunks)

    stored = database.get_document_chunks("doc-1")
    assert len(stored) == 1
    assert stored[0]["text"] == "Original chunk."
    assert count_rows("documents") == 1
    assert count_rows("chunks") == 1


def test_deleting_document_also_deletes_only_its_chunks():
    first_ids = database.save_document_with_chunks(
        make_document("doc-1"),
        [make_chunk(0, 1, "First document chunk one."), make_chunk(1, 2, "First document chunk two.")],
    )
    second_ids = database.save_document_with_chunks(
        make_document("doc-2"),
        [make_chunk(0, 1, "Second document chunk.")],
    )

    database.delete_document("doc-1")

    assert database.get_document("doc-1") is None
    assert database.get_document_chunks("doc-1") == []
    assert database.get_chunks_by_ids(first_ids) == {}

    assert database.get_document("doc-2") is not None
    remaining = database.get_document_chunks("doc-2")
    assert [row["chunk_id"] for row in remaining] == second_ids
    assert count_rows("documents") == 1
    assert count_rows("chunks") == 1


def test_file_hash_lookup_and_backfill():
    document = make_document("doc-1")
    database.save_document_with_chunks(document, [])

    assert database.get_document_by_file_hash(document["file_hash"]) == document
    assert database.get_document_by_file_hash("missing-hash") is None

    # Simulate a document saved before file hashes were recorded.
    with closing(database.get_connection()) as connection:
        with connection:
            connection.execute(
                "UPDATE documents SET file_hash = NULL WHERE document_id = ?",
                ("doc-1",),
            )

    assert database.list_documents_without_file_hash() == [
        {"document_id": "doc-1", "stored_filename": "doc-1.pdf"}
    ]

    database.set_document_file_hash("doc-1", "backfilled-hash")

    assert database.list_documents_without_file_hash() == []
    stored = database.get_document_by_file_hash("backfilled-hash")
    assert stored is not None
    assert stored["document_id"] == "doc-1"


def test_initialize_database_adds_file_hash_column_to_older_database(database_path):
    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute(
            """
            CREATE TABLE documents (
                document_id TEXT PRIMARY KEY,
                original_filename TEXT NOT NULL,
                stored_filename TEXT NOT NULL,
                page_count INTEGER NOT NULL,
                character_count INTEGER NOT NULL,
                uploaded_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO documents (
                document_id, original_filename, stored_filename,
                page_count, character_count, uploaded_at
            )
            VALUES ('old-doc', 'old.pdf', 'old-doc.pdf', 1, 10, '2026-01-01')
            """
        )
        connection.commit()

    database.initialize_database()

    with closing(database.get_connection()) as connection:
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(documents)")
        }
        row = connection.execute(
            "SELECT file_hash FROM documents WHERE document_id = 'old-doc'"
        ).fetchone()

    assert "file_hash" in columns
    assert row is not None
    assert row["file_hash"] is None


def test_initialize_database_adds_question_embedding_to_stage_5_cache(database_path):
    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute(
            """
            CREATE TABLE exact_cache (
                normalized_question TEXT NOT NULL,
                top_k INTEGER NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources_json TEXT NOT NULL,
                model TEXT NOT NULL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                total_tokens INTEGER,
                created_at TEXT NOT NULL,
                PRIMARY KEY (normalized_question, top_k)
            )
            """
        )
        connection.execute(
            """
            INSERT INTO exact_cache (
                normalized_question, top_k, question, answer, sources_json,
                model, input_tokens, output_tokens, total_tokens, created_at
            )
            VALUES (
                'old question', 4, 'Old question', 'Old answer', '[]',
                'old-model', 1, 2, 3, '2026-01-01T00:00:00+00:00'
            )
            """
        )
        connection.commit()

    database.initialize_database()

    with closing(database.get_connection()) as connection:
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(exact_cache)")
        }
    entry = database.get_exact_cache_entry("old question", 4)

    assert "question_embedding" in columns
    assert entry is not None
    assert entry["answer"] == "Old answer"
    assert entry["question_embedding"] is None
