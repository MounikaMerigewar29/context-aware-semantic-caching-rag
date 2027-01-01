"""SQLite storage for uploaded documents and their text chunks.

The database keeps metadata and the chunk text itself. Embedding vectors are
kept in the FAISS index (see ``app/services/vector_store.py``); a chunk's
SQLite ``id`` is also the ID used inside that FAISS index.
"""

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from app.config import DATA_DIRECTORY
from app.services.chunking import TextChunk

DATABASE_PATH = DATA_DIRECTORY / "app.db"

SCHEMA_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS documents (
        document_id TEXT PRIMARY KEY,
        original_filename TEXT NOT NULL,
        stored_filename TEXT NOT NULL,
        page_count INTEGER NOT NULL,
        character_count INTEGER NOT NULL,
        uploaded_at TEXT NOT NULL,
        file_hash TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS chunks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        document_id TEXT NOT NULL,
        chunk_index INTEGER NOT NULL,
        page_number INTEGER NOT NULL,
        text TEXT NOT NULL,
        character_count INTEGER NOT NULL,
        content_hash TEXT NOT NULL,
        FOREIGN KEY (document_id) REFERENCES documents (document_id)
            ON DELETE CASCADE,
        UNIQUE (document_id, chunk_index)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_chunks_document_id
    ON chunks (document_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS exact_cache (
        normalized_question TEXT NOT NULL,
        top_k INTEGER NOT NULL,
        question TEXT NOT NULL,
        question_embedding BLOB,
        answer TEXT NOT NULL,
        sources_json TEXT NOT NULL,
        model TEXT NOT NULL,
        input_tokens INTEGER,
        output_tokens INTEGER,
        total_tokens INTEGER,
        created_at TEXT NOT NULL,
        PRIMARY KEY (normalized_question, top_k)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_exact_cache_top_k
    ON exact_cache (top_k)
    """,
)


def get_connection() -> sqlite3.Connection:
    """Open a new SQLite connection with rows accessible by column name."""
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    # SQLite ignores foreign keys unless they are enabled for each connection.
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def initialize_database() -> None:
    """Create tables and add the file_hash column to older databases."""
    with closing(get_connection()) as connection:
        with connection:
            for statement in SCHEMA_STATEMENTS:
                connection.execute(statement)

            # Stage 5 databases were created before document duplicate checks.
            # Add the column in place without touching existing rows or files.
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(documents)")
            }
            if "file_hash" not in columns:
                connection.execute("ALTER TABLE documents ADD COLUMN file_hash TEXT")

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_documents_file_hash
                ON documents (file_hash)
                """
            )

            # Stage 5 exact-cache rows were created before Stage 6 stored
            # question embeddings. Existing rows are kept and backfilled lazily
            # by the semantic-cache lookup.
            cache_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(exact_cache)")
            }
            if "question_embedding" not in cache_columns:
                connection.execute(
                    "ALTER TABLE exact_cache ADD COLUMN question_embedding BLOB"
                )


def save_document_with_chunks(
    document: dict[str, str | int],
    chunks: list[TextChunk],
) -> list[int]:
    """Insert one document and all of its chunks in a single transaction.

    Returns the generated SQLite ID of every chunk, in the same order as
    ``chunks``. If any insert fails, nothing is saved.
    """
    initialize_database()

    with closing(get_connection()) as connection:
        try:
            connection.execute("BEGIN")

            connection.execute(
                """
                INSERT INTO documents (
                    document_id, original_filename, stored_filename,
                    page_count, character_count, uploaded_at, file_hash
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    document["document_id"],
                    document["original_filename"],
                    document["stored_filename"],
                    document["page_count"],
                    document["character_count"],
                    document["uploaded_at"],
                    document["file_hash"],
                ),
            )

            chunk_ids: list[int] = []
            for chunk in chunks:
                cursor = connection.execute(
                    """
                    INSERT INTO chunks (
                        document_id, chunk_index, page_number, text,
                        character_count, content_hash
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document["document_id"],
                        chunk.chunk_index,
                        chunk.page_number,
                        chunk.text,
                        chunk.character_count,
                        chunk.content_hash,
                    ),
                )
                if cursor.lastrowid is None:
                    raise sqlite3.DatabaseError("SQLite did not return a chunk ID.")
                chunk_ids.append(int(cursor.lastrowid))

            connection.commit()
        except Exception:
            connection.rollback()
            raise

    return chunk_ids


def delete_document(document_id: str) -> None:
    """Delete a document and (through ON DELETE CASCADE) its chunks."""
    initialize_database()

    with closing(get_connection()) as connection:
        with connection:
            connection.execute(
                "DELETE FROM documents WHERE document_id = ?",
                (document_id,),
            )


def get_document(document_id: str) -> dict[str, str | int | None] | None:
    """Return a document's metadata, or None when it is not stored."""
    initialize_database()

    with closing(get_connection()) as connection:
        row = connection.execute(
            "SELECT * FROM documents WHERE document_id = ?",
            (document_id,),
        ).fetchone()

    return dict(row) if row is not None else None


def get_document_by_file_hash(
    file_hash: str,
) -> dict[str, str | int | None] | None:
    """Return the first stored document with this PDF file hash, or None."""
    initialize_database()

    with closing(get_connection()) as connection:
        row = connection.execute(
            "SELECT * FROM documents WHERE file_hash = ? LIMIT 1",
            (file_hash,),
        ).fetchone()

    return dict(row) if row is not None else None


def list_documents_without_file_hash() -> list[dict[str, str]]:
    """Return documents saved before file hashes were recorded."""
    initialize_database()

    with closing(get_connection()) as connection:
        rows = connection.execute(
            """
            SELECT document_id, stored_filename
            FROM documents
            WHERE file_hash IS NULL
            """
        ).fetchall()

    return [dict(row) for row in rows]


def set_document_file_hash(document_id: str, file_hash: str) -> None:
    """Fill in the file hash for one older document."""
    initialize_database()

    with closing(get_connection()) as connection:
        with connection:
            connection.execute(
                """
                UPDATE documents
                SET file_hash = ?
                WHERE document_id = ? AND file_hash IS NULL
                """,
                (file_hash, document_id),
            )


def get_document_chunks(document_id: str) -> list[dict[str, str | int]]:
    """Return all chunks of one document in reading order."""
    initialize_database()

    with closing(get_connection()) as connection:
        rows = connection.execute(
            """
            SELECT id AS chunk_id, document_id, chunk_index, page_number, text,
                   character_count, content_hash
            FROM chunks
            WHERE document_id = ?
            ORDER BY chunk_index
            """,
            (document_id,),
        ).fetchall()

    return [dict(row) for row in rows]


def get_chunks_by_ids(chunk_ids: list[int]) -> dict[int, dict[str, str | int]]:
    """Return chunk rows joined with their document filename, keyed by chunk ID."""
    if not chunk_ids:
        return {}

    initialize_database()

    # Build "?, ?, ?" placeholders for the IN (...) list. The IDs are bound as
    # parameters, so this is still safe against SQL injection.
    placeholders = ", ".join("?" for _ in chunk_ids)

    with closing(get_connection()) as connection:
        rows = connection.execute(
            f"""
            SELECT c.id AS chunk_id, c.document_id, d.original_filename,
                   c.chunk_index, c.page_number, c.text, c.character_count,
                   c.content_hash
            FROM chunks AS c
            JOIN documents AS d ON d.document_id = c.document_id
            WHERE c.id IN ({placeholders})
            """,
            chunk_ids,
        ).fetchall()

    return {int(row["chunk_id"]): dict(row) for row in rows}


def get_exact_cache_entry(
    normalized_question: str,
    top_k: int,
) -> dict[str, str | int | None] | None:
    """Return a saved exact-match cache entry, or None when it is not stored."""
    initialize_database()

    with closing(get_connection()) as connection:
        row = connection.execute(
            """
            SELECT normalized_question, top_k, question, question_embedding,
                   answer, sources_json, model, input_tokens, output_tokens,
                   total_tokens, created_at
            FROM exact_cache
            WHERE normalized_question = ? AND top_k = ?
            """,
            (normalized_question, top_k),
        ).fetchone()

    return dict(row) if row is not None else None


def save_exact_cache_entry(
    normalized_question: str,
    top_k: int,
    question: str,
    answer: str,
    sources: list[dict[str, str | int | float]],
    model: str,
    usage: dict[str, int | None],
    question_embedding: bytes | None = None,
) -> None:
    """Insert or replace one cached answer and its optional question embedding."""
    initialize_database()

    with closing(get_connection()) as connection:
        with connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO exact_cache (
                    normalized_question, top_k, question, question_embedding,
                    answer, sources_json, model, input_tokens, output_tokens,
                    total_tokens, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    normalized_question,
                    top_k,
                    question,
                    question_embedding,
                    answer,
                    json.dumps(sources, ensure_ascii=False),
                    model,
                    usage.get("input_tokens"),
                    usage.get("output_tokens"),
                    usage.get("total_tokens"),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )


def list_cache_entries_for_semantic_lookup(
    top_k: int,
) -> list[dict[str, str | int | float | bytes | None]]:
    """Return cached answers for one top_k so their embeddings can be compared."""
    initialize_database()

    with closing(get_connection()) as connection:
        rows = connection.execute(
            """
            SELECT normalized_question, top_k, question, question_embedding,
                   answer, sources_json, model, input_tokens, output_tokens,
                   total_tokens, created_at
            FROM exact_cache
            WHERE top_k = ?
            ORDER BY created_at DESC, normalized_question ASC
            """,
            (top_k,),
        ).fetchall()

    return [dict(row) for row in rows]


def set_exact_cache_embedding(
    normalized_question: str,
    top_k: int,
    question_embedding: bytes,
) -> None:
    """Save an embedding for an older cache row created by Stage 5."""
    initialize_database()

    with closing(get_connection()) as connection:
        with connection:
            connection.execute(
                """
                UPDATE exact_cache
                SET question_embedding = ?
                WHERE normalized_question = ? AND top_k = ?
                """,
                (question_embedding, normalized_question, top_k),
            )
