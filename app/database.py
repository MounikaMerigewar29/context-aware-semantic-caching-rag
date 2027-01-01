"""SQLite storage for uploaded documents and their text chunks.

The database keeps metadata and the chunk text itself. Embedding vectors are
kept in the FAISS index (see ``app/services/vector_store.py``); a chunk's
SQLite ``id`` is also the ID used inside that FAISS index.
"""

import json
import sqlite3
from collections.abc import Callable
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
    """
    CREATE TABLE IF NOT EXISTS cache_dependencies (
        normalized_question TEXT NOT NULL,
        top_k INTEGER NOT NULL,
        chunk_id INTEGER NOT NULL,
        content_hash TEXT NOT NULL,
        PRIMARY KEY (normalized_question, top_k, chunk_id),
        FOREIGN KEY (normalized_question, top_k)
            REFERENCES exact_cache (normalized_question, top_k)
            ON DELETE CASCADE,
        FOREIGN KEY (chunk_id) REFERENCES chunks (id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_cache_dependencies_chunk_id
    ON cache_dependencies (chunk_id)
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
    """Create tables and apply small in-place schema migrations."""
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


def _delete_cache_entries_for_chunk_ids(
    connection: sqlite3.Connection,
    chunk_ids: list[int],
) -> int:
    """Delete cache entries that depend on any of the given chunks."""
    if not chunk_ids:
        return 0

    placeholders = ", ".join("?" for _ in chunk_ids)
    rows = connection.execute(
        f"""
        SELECT DISTINCT normalized_question, top_k
        FROM cache_dependencies
        WHERE chunk_id IN ({placeholders})
        """,
        chunk_ids,
    ).fetchall()

    for row in rows:
        connection.execute(
            """
            DELETE FROM exact_cache
            WHERE normalized_question = ? AND top_k = ?
            """,
            (row["normalized_question"], row["top_k"]),
        )
    return len(rows)


def delete_document(document_id: str) -> int:
    """Delete a document, chunks, and affected cache entries.

    Returns the number of cache entries that were invalidated.
    """
    initialize_database()

    with closing(get_connection()) as connection:
        try:
            connection.execute("BEGIN")
            chunk_rows = connection.execute(
                "SELECT id FROM chunks WHERE document_id = ?",
                (document_id,),
            ).fetchall()
            chunk_ids = [int(row["id"]) for row in chunk_rows]

            invalidated_count = _delete_cache_entries_for_chunk_ids(
                connection, chunk_ids
            )
            connection.execute(
                "DELETE FROM documents WHERE document_id = ?",
                (document_id,),
            )
            connection.commit()
        except Exception:
            connection.rollback()
            raise

    return invalidated_count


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
    exclude_document_id: str | None = None,
) -> dict[str, str | int | None] | None:
    """Return the first stored document with this hash, optionally excluding one."""
    initialize_database()

    with closing(get_connection()) as connection:
        if exclude_document_id is None:
            row = connection.execute(
                "SELECT * FROM documents WHERE file_hash = ? LIMIT 1",
                (file_hash,),
            ).fetchone()
        else:
            row = connection.execute(
                """
                SELECT * FROM documents
                WHERE file_hash = ? AND document_id != ?
                LIMIT 1
                """,
                (file_hash, exclude_document_id),
            ).fetchone()

    return dict(row) if row is not None else None


def list_documents() -> list[dict[str, str | int]]:
    """Return all uploaded documents with their current chunk counts."""
    initialize_database()

    with closing(get_connection()) as connection:
        rows = connection.execute(
            """
            SELECT d.document_id, d.original_filename, d.page_count,
                   d.character_count, d.uploaded_at,
                   COUNT(c.id) AS chunk_count
            FROM documents AS d
            LEFT JOIN chunks AS c ON c.document_id = d.document_id
            GROUP BY d.document_id
            ORDER BY d.uploaded_at DESC, d.document_id ASC
            """
        ).fetchall()

    return [dict(row) for row in rows]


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


def update_document_with_chunks(
    document_id: str,
    document: dict[str, str | int],
    chunks: list[TextChunk],
    after_chunks_saved: Callable[[list[int], list[tuple[int, int]]], None] | None = None,
) -> dict[str, int]:
    """Replace a document's metadata and chunks while reusing unchanged rows.

    A chunk is treated as unchanged when its chunk index, page number, and
    content hash are all the same. Its SQLite ID is kept, so cache entries that
    depend on it stay valid. Cache entries that depend on removed or changed
    chunks are deleted. ``after_chunks_saved`` runs inside the transaction with
    the removed chunk IDs and the new ``(chunk_id, chunk_index)`` pairs, so
    callers can update the FAISS index before the database commit.
    """
    initialize_database()

    with closing(get_connection()) as connection:
        try:
            connection.execute("BEGIN")
            existing = connection.execute(
                "SELECT document_id FROM documents WHERE document_id = ?",
                (document_id,),
            ).fetchone()
            if existing is None:
                raise ValueError("Document not found.")

            old_rows = connection.execute(
                """
                SELECT id, chunk_index, page_number, content_hash
                FROM chunks
                WHERE document_id = ?
                """,
                (document_id,),
            ).fetchall()
            old_by_key = {
                (
                    int(row["chunk_index"]),
                    int(row["page_number"]),
                    str(row["content_hash"]),
                ): int(row["id"])
                for row in old_rows
            }

            reused_chunk_ids: set[int] = set()
            new_chunks: list[TextChunk] = []
            for chunk in chunks:
                key = (chunk.chunk_index, chunk.page_number, chunk.content_hash)
                existing_chunk_id = old_by_key.get(key)
                if (
                    existing_chunk_id is not None
                    and existing_chunk_id not in reused_chunk_ids
                ):
                    reused_chunk_ids.add(existing_chunk_id)
                else:
                    new_chunks.append(chunk)

            removed_chunk_ids = [
                int(row["id"])
                for row in old_rows
                if int(row["id"]) not in reused_chunk_ids
            ]
            invalidated_count = _delete_cache_entries_for_chunk_ids(
                connection, removed_chunk_ids
            )

            if removed_chunk_ids:
                placeholders = ", ".join("?" for _ in removed_chunk_ids)
                connection.execute(
                    f"DELETE FROM chunks WHERE id IN ({placeholders})",
                    removed_chunk_ids,
                )

            added_chunks: list[tuple[int, int]] = []
            for chunk in new_chunks:
                cursor = connection.execute(
                    """
                    INSERT INTO chunks (
                        document_id, chunk_index, page_number, text,
                        character_count, content_hash
                    )
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        document_id,
                        chunk.chunk_index,
                        chunk.page_number,
                        chunk.text,
                        chunk.character_count,
                        chunk.content_hash,
                    ),
                )
                if cursor.lastrowid is None:
                    raise sqlite3.DatabaseError("SQLite did not return a chunk ID.")
                added_chunks.append((int(cursor.lastrowid), chunk.chunk_index))

            connection.execute(
                """
                UPDATE documents
                SET original_filename = ?, stored_filename = ?, page_count = ?,
                    character_count = ?, uploaded_at = ?, file_hash = ?
                WHERE document_id = ?
                """,
                (
                    document["original_filename"],
                    document["stored_filename"],
                    document["page_count"],
                    document["character_count"],
                    document["uploaded_at"],
                    document["file_hash"],
                    document_id,
                ),
            )

            if after_chunks_saved is not None:
                after_chunks_saved(removed_chunk_ids, added_chunks)

            connection.commit()
        except Exception:
            connection.rollback()
            raise

    return {
        "chunk_count": len(chunks),
        "reused_chunk_count": len(reused_chunk_ids),
        "replaced_chunk_count": len(removed_chunk_ids),
        "invalidated_cache_entries": invalidated_count,
    }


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
    chunk_dependencies: list[dict[str, str | int]] | None = None,
) -> None:
    """Insert or replace one cached answer, embedding, and chunk dependencies."""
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
            connection.execute(
                """
                DELETE FROM cache_dependencies
                WHERE normalized_question = ? AND top_k = ?
                """,
                (normalized_question, top_k),
            )
            for dependency in chunk_dependencies or []:
                chunk_id = dependency.get("chunk_id")
                content_hash = dependency.get("content_hash")
                if chunk_id is None or not content_hash:
                    continue
                connection.execute(
                    """
                    INSERT OR IGNORE INTO cache_dependencies (
                        normalized_question, top_k, chunk_id, content_hash
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        normalized_question,
                        top_k,
                        int(chunk_id),
                        str(content_hash),
                    ),
                )


def delete_exact_cache_entry(normalized_question: str, top_k: int) -> bool:
    """Delete one cached answer and its dependencies; return True if found."""
    initialize_database()

    with closing(get_connection()) as connection:
        with connection:
            cursor = connection.execute(
                """
                DELETE FROM exact_cache
                WHERE normalized_question = ? AND top_k = ?
                """,
                (normalized_question, top_k),
            )
            deleted = cursor.rowcount > 0
    return deleted


def get_cache_dependencies(
    normalized_question: str,
    top_k: int,
) -> list[dict[str, str | int]]:
    """Return the saved chunk dependencies for one cached answer."""
    initialize_database()

    with closing(get_connection()) as connection:
        rows = connection.execute(
            """
            SELECT chunk_id, content_hash
            FROM cache_dependencies
            WHERE normalized_question = ? AND top_k = ?
            ORDER BY chunk_id
            """,
            (normalized_question, top_k),
        ).fetchall()

    return [dict(row) for row in rows]


def are_cache_dependencies_valid(
    normalized_question: str,
    top_k: int,
) -> bool:
    """Return True when every saved dependency still points to the same chunk."""
    initialize_database()

    with closing(get_connection()) as connection:
        dependencies = connection.execute(
            """
            SELECT chunk_id, content_hash
            FROM cache_dependencies
            WHERE normalized_question = ? AND top_k = ?
            """,
            (normalized_question, top_k),
        ).fetchall()
        if not dependencies:
            return False

        chunk_ids = [int(row["chunk_id"]) for row in dependencies]
        placeholders = ", ".join("?" for _ in chunk_ids)
        chunk_rows = connection.execute(
            f"SELECT id, content_hash FROM chunks WHERE id IN ({placeholders})",
            chunk_ids,
        ).fetchall()

    current_hashes = {int(row["id"]): row["content_hash"] for row in chunk_rows}
    if len(current_hashes) != len(dependencies):
        return False
    return all(
        current_hashes.get(int(dependency["chunk_id"]))
        == dependency["content_hash"]
        for dependency in dependencies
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
