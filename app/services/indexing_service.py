"""Index uploaded documents and search for chunks similar to a query.

Indexing a document means four steps:
1. Split the extracted page text into chunks.
2. Convert each chunk into an embedding vector.
3. Save the document and chunk metadata in SQLite.
4. Add the vectors to the FAISS index, keyed by the SQLite chunk IDs.

Searching embeds the query, asks FAISS for the closest chunk IDs, and loads
their text and metadata from SQLite.
"""

import logging
from datetime import datetime, timezone

import numpy as np

from app import database
from app.services import chunking, embeddings, vector_store

logger = logging.getLogger(__name__)


class IndexingError(Exception):
    """Raised when a document cannot be indexed or the index cannot be searched."""


def index_document(
    document_id: str,
    original_filename: str,
    stored_filename: str,
    page_count: int,
    character_count: int,
    page_texts: list[str],
    file_hash: str,
) -> int:
    """Chunk, embed, and store one uploaded document.

    Returns the number of chunks created. A PDF with no extractable text has
    zero chunks: its document metadata is still saved, but nothing is added to
    the FAISS index.

    If saving or indexing fails, the SQLite document row is removed again so
    the database and the FAISS index do not disagree about what was indexed.
    """
    try:
        chunks = chunking.chunk_pages(page_texts)
    except Exception as exc:
        logger.exception("Chunking failed for document %s", document_id)
        raise IndexingError("The document text could not be split into chunks.") from exc

    vectors = None
    if chunks:
        try:
            vectors = embeddings.embed_texts([chunk.text for chunk in chunks])
        except Exception as exc:
            logger.exception("Embedding generation failed for document %s", document_id)
            raise IndexingError("The document text could not be converted into embeddings.") from exc

        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise IndexingError("The embedding model returned an unexpected result.")

    document = {
        "document_id": document_id,
        "original_filename": original_filename,
        "stored_filename": stored_filename,
        "page_count": page_count,
        "character_count": character_count,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "file_hash": file_hash,
    }

    try:
        chunk_ids = database.save_document_with_chunks(document, chunks)
    except Exception as exc:
        logger.exception("Saving document metadata failed for %s", document_id)
        raise IndexingError("The document metadata could not be saved.") from exc

    if chunks and vectors is not None:
        try:
            vector_store.add_embeddings(chunk_ids, vectors)
        except Exception as exc:
            logger.exception("Adding document %s to the FAISS index failed", document_id)
            # The SQLite rows were saved, but the vectors were not. Roll the
            # database back so the two stores stay consistent.
            try:
                database.delete_document(document_id)
            except Exception:
                logger.exception("Could not roll back document %s", document_id)
            raise IndexingError("The document could not be added to the FAISS index.") from exc

    return len(chunks)


def update_document(
    document_id: str,
    original_filename: str,
    stored_filename: str,
    page_count: int,
    character_count: int,
    page_texts: list[str],
    file_hash: str,
) -> dict[str, int]:
    """Re-index an existing document and return chunk/invalidation counts.

    Unchanged chunks keep their SQLite IDs and FAISS vectors. Removed or
    changed chunks are deleted from both stores, and cached answers that
    depended on them are invalidated by the database layer.
    """
    try:
        chunks = chunking.chunk_pages(page_texts)
    except Exception as exc:
        logger.exception("Chunking failed for updated document %s", document_id)
        raise IndexingError("The updated document text could not be split into chunks.") from exc

    vectors = None
    if chunks:
        try:
            vectors = embeddings.embed_texts([chunk.text for chunk in chunks])
        except Exception as exc:
            logger.exception(
                "Embedding generation failed for updated document %s", document_id
            )
            raise IndexingError(
                "The updated document text could not be converted into embeddings."
            ) from exc
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise IndexingError("The embedding model returned an unexpected result.")

    vectors_by_chunk_index: dict[int, np.ndarray] = {}
    if vectors is not None:
        for index, chunk in enumerate(chunks):
            vectors_by_chunk_index[chunk.chunk_index] = vectors[index]

    document = {
        "original_filename": original_filename,
        "stored_filename": stored_filename,
        "page_count": page_count,
        "character_count": character_count,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
        "file_hash": file_hash,
    }

    def apply_vector_changes(
        removed_chunk_ids: list[int],
        added_chunks: list[tuple[int, int]],
    ) -> None:
        if not removed_chunk_ids and not added_chunks:
            return
        added_chunk_ids = [chunk_id for chunk_id, _index in added_chunks]
        added_vectors = None
        if added_chunks:
            added_vectors = np.asarray(
                [
                    vectors_by_chunk_index[chunk_index]
                    for _chunk_id, chunk_index in added_chunks
                ],
                dtype=np.float32,
            )
        vector_store.update_embeddings(
            removed_chunk_ids,
            added_chunk_ids,
            added_vectors,
        )

    try:
        stats = database.update_document_with_chunks(
            document_id=document_id,
            document=document,
            chunks=chunks,
            after_chunks_saved=apply_vector_changes,
        )
    except Exception as exc:
        logger.exception("Saving updated document %s failed", document_id)
        raise IndexingError("The updated document could not be saved.") from exc

    return stats


def remove_chunks_from_index(chunk_ids: list[int]) -> None:
    """Remove deleted document chunks from the FAISS index."""
    try:
        vector_store.remove_embeddings(chunk_ids)
    except Exception as exc:
        logger.exception("Removing deleted chunks from the FAISS index failed")
        raise IndexingError("The document could not be removed from the search index.") from exc


def search_similar_chunks(
    query: str,
    top_k: int = 5,
    query_embedding: np.ndarray | None = None,
) -> list[dict[str, str | int | float]]:
    """Return the chunks most semantically similar to ``query``, best first.

    Each result contains the chunk's text, page number, document ID, original
    filename, content hash, and its cosine similarity score to the query.
    Pass ``query_embedding`` to reuse a vector that was already computed (for
    example during the semantic-cache lookup). Raises ValueError for an empty
    query or a non-positive ``top_k``.
    """
    if not query or not query.strip():
        raise ValueError("query must not be empty.")
    if top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if query_embedding is None:
        try:
            query_embedding = embeddings.embed_query(query.strip())
        except Exception as exc:
            logger.exception("Query embedding failed")
            raise IndexingError("The query could not be converted into an embedding.") from exc
    else:
        try:
            query_embedding = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
        except Exception as exc:
            raise IndexingError("The query embedding is invalid.") from exc
        if query_embedding.size == 0:
            raise IndexingError("The query embedding is invalid.")

    try:
        matches = vector_store.search_embeddings(query_embedding, top_k)
    except Exception as exc:
        logger.exception("FAISS search failed")
        raise IndexingError("Similar chunks could not be searched.") from exc

    if not matches:
        return []

    try:
        rows_by_id = database.get_chunks_by_ids(
            [chunk_id for chunk_id, _score in matches]
        )
    except Exception as exc:
        logger.exception("Reading chunk metadata failed")
        raise IndexingError("Chunk metadata could not be read.") from exc

    results: list[dict[str, str | int | float]] = []
    for chunk_id, score in matches:
        row = rows_by_id.get(chunk_id)
        if row is None:
            # The vector exists but its SQLite row is gone. Skip it instead of
            # returning a result without source text.
            continue
        result: dict[str, str | int | float] = dict(row)
        result["similarity_score"] = score
        results.append(result)

    return results
