"""FAISS index that stores chunk embeddings and finds the nearest ones.

The index is an inner-product index over L2-normalized vectors, so FAISS's
inner-product score is the cosine similarity between the query and each chunk.
Each vector is stored under its SQLite chunk ID using IndexIDMap, which means a
search result already tells us which chunk row to read from SQLite.

The index is loaded from disk for every operation. That keeps the code simple
and means a server restart, or a test that points at a temporary file, always
uses the current file on disk. For this project's data size the load cost is
negligible.
"""

import os
import threading

import faiss
import numpy as np

from app.config import DATA_DIRECTORY

FAISS_INDEX_PATH = DATA_DIRECTORY / "faiss.index"

# FastAPI may run uploads in worker threads later, so guard file access with a
# lock. add_embeddings and search_embeddings are quick for small indexes.
_index_lock = threading.Lock()


class VectorStoreError(Exception):
    """Raised when the FAISS index cannot be read, updated, or searched."""


def _create_index(dimension: int):
    """Create an empty inner-product index that accepts SQLite chunk IDs."""
    base_index = faiss.IndexFlatIP(dimension)
    return faiss.IndexIDMap(base_index)


def _load_index(dimension: int | None = None):
    """Load the index from disk, or create an empty one when needed.

    With ``dimension=None`` (used by search) a missing index file returns None
    instead of creating a file. When a file exists, its vector dimension must
    match the expected one.
    """
    if FAISS_INDEX_PATH.exists():
        try:
            index = faiss.read_index(str(FAISS_INDEX_PATH))
        except Exception as exc:
            raise VectorStoreError("The FAISS index file could not be read.") from exc

        if dimension is not None and index.d != dimension:
            raise VectorStoreError(
                "The FAISS index dimension does not match the embedding model."
            )
        return index

    if dimension is None:
        return None
    return _create_index(dimension)


def _write_index(index) -> None:
    """Write the index atomically so a crash cannot leave a half-written file."""
    temp_path = FAISS_INDEX_PATH.with_name(FAISS_INDEX_PATH.name + ".tmp")
    try:
        FAISS_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(temp_path))
        os.replace(temp_path, FAISS_INDEX_PATH)
    finally:
        # If writing or replacing failed, remove the temporary file.
        if temp_path.exists():
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass


def add_embeddings(chunk_ids: list[int], embeddings: np.ndarray) -> None:
    """Add embeddings for the given SQLite chunk IDs to the saved index."""
    vectors = np.ascontiguousarray(embeddings, dtype=np.float32)

    if vectors.ndim != 2:
        raise VectorStoreError("Embeddings must be a 2-D array.")
    if not chunk_ids:
        return
    if vectors.shape[0] != len(chunk_ids):
        raise VectorStoreError("The number of embeddings must match the number of chunk IDs.")

    ids = np.asarray(chunk_ids, dtype=np.int64)

    with _index_lock:
        try:
            index = _load_index(dimension=int(vectors.shape[1]))
            if index is None:
                raise VectorStoreError("The FAISS index could not be created.")
            index.add_with_ids(vectors, ids)
            _write_index(index)
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError("The FAISS index could not be updated.") from exc


def remove_embeddings(chunk_ids: list[int]) -> None:
    """Remove vectors for the given SQLite chunk IDs from the saved index."""
    if not chunk_ids:
        return

    ids = np.asarray(chunk_ids, dtype=np.int64)

    with _index_lock:
        try:
            index = _load_index()
            if index is None:
                return
            index.remove_ids(ids)
            _write_index(index)
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError("The FAISS index could not be updated.") from exc


def update_embeddings(
    remove_ids: list[int],
    add_ids: list[int],
    embeddings: np.ndarray | None = None,
) -> None:
    """Remove old vectors and add new ones in one atomic index write."""
    vectors = None
    if embeddings is not None:
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2:
            raise VectorStoreError("Embeddings must be a 2-D array.")
        if vectors.shape[0] != len(add_ids):
            raise VectorStoreError(
                "The number of embeddings must match the number of chunk IDs."
            )
    elif add_ids:
        raise VectorStoreError("Embeddings are required for new chunk IDs.")

    with _index_lock:
        try:
            if vectors is not None:
                index = _load_index(dimension=int(vectors.shape[1]))
            else:
                index = _load_index()
            if index is None:
                if not add_ids:
                    return
                raise VectorStoreError("The FAISS index could not be created.")

            if remove_ids:
                index.remove_ids(np.asarray(remove_ids, dtype=np.int64))
            if add_ids:
                index.add_with_ids(
                    vectors,
                    np.asarray(add_ids, dtype=np.int64),
                )
            _write_index(index)
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError("The FAISS index could not be updated.") from exc


def search_embeddings(
    query_embedding: np.ndarray,
    top_k: int,
) -> list[tuple[int, float]]:
    """Return up to ``top_k`` (chunk_id, similarity score) pairs, best first."""
    if top_k <= 0:
        raise VectorStoreError("top_k must be a positive integer.")

    query = np.ascontiguousarray(query_embedding, dtype=np.float32).reshape(1, -1)
    dimension = int(query.shape[1])

    with _index_lock:
        try:
            index = _load_index(dimension=dimension)
            if index is None or index.ntotal == 0:
                return []
            scores, ids = index.search(query, top_k)
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError("The FAISS index could not be searched.") from exc

    # FAISS pads missing results with ID -1; those are not real chunks.
    matches: list[tuple[int, float]] = []
    for chunk_id, score in zip(ids[0], scores[0]):
        if int(chunk_id) != -1:
            matches.append((int(chunk_id), float(score)))
    return matches
