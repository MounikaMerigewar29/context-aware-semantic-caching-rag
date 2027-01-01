"""Tests for the FAISS vector store using small synthetic vectors."""

import faiss
import numpy as np
import pytest

from app.services import vector_store
from app.services.vector_store import VectorStoreError


def test_search_without_an_index_file_returns_no_matches(faiss_index_path):
    query = np.array([1.0, 0.0, 0.0], dtype=np.float32)

    assert vector_store.search_embeddings(query, top_k=3) == []
    assert not faiss_index_path.exists()


def test_add_then_search_returns_best_matches_first(faiss_index_path):
    vectors = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.8, 0.6, 0.0],
        ],
        dtype=np.float32,
    )

    vector_store.add_embeddings([10, 20, 30], vectors)

    assert faiss_index_path.exists()

    matches = vector_store.search_embeddings(
        np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=2
    )
    assert [chunk_id for chunk_id, _score in matches] == [10, 30]
    assert matches[0][1] == pytest.approx(1.0, abs=1e-5)
    assert matches[1][1] == pytest.approx(0.8, abs=1e-5)

    matches = vector_store.search_embeddings(
        np.array([0.0, 1.0, 0.0], dtype=np.float32), top_k=3
    )
    assert [chunk_id for chunk_id, _score in matches] == [20, 30, 10]
    assert matches[0][1] == pytest.approx(1.0, abs=1e-5)


def test_second_add_appends_to_the_saved_index(faiss_index_path):
    vector_store.add_embeddings(
        [10, 20],
        np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32),
    )
    vector_store.add_embeddings(
        [30, 40],
        np.array([[0.0, 0.0, 1.0], [0.6, 0.8, 0.0]], dtype=np.float32),
    )

    saved_index = faiss.read_index(str(faiss_index_path))
    assert saved_index.ntotal == 4
    assert saved_index.d == 3

    matches = vector_store.search_embeddings(
        np.array([0.6, 0.8, 0.0], dtype=np.float32), top_k=10
    )
    assert [chunk_id for chunk_id, _score in matches] == [40, 20, 10, 30]
    assert matches[0][1] == pytest.approx(1.0, abs=1e-5)


def test_empty_add_does_not_create_an_index_file(faiss_index_path):
    vector_store.add_embeddings([], np.empty((0, 0), dtype=np.float32))

    assert not faiss_index_path.exists()


def test_dimension_mismatch_is_rejected_and_keeps_existing_index(faiss_index_path):
    vector_store.add_embeddings(
        [10], np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    )

    with pytest.raises(VectorStoreError):
        vector_store.add_embeddings(
            [20], np.array([[1.0, 0.0]], dtype=np.float32)
        )
    with pytest.raises(VectorStoreError):
        vector_store.search_embeddings(
            np.array([1.0, 0.0], dtype=np.float32), top_k=3
        )

    saved_index = faiss.read_index(str(faiss_index_path))
    assert saved_index.ntotal == 1
    matches = vector_store.search_embeddings(
        np.array([1.0, 0.0, 0.0], dtype=np.float32), top_k=3
    )
    assert [chunk_id for chunk_id, _score in matches] == [10]


def test_invalid_shapes_and_counts_are_rejected(faiss_index_path):
    with pytest.raises(VectorStoreError):
        vector_store.add_embeddings([1], np.array([1.0, 0.0, 0.0], dtype=np.float32))

    vector_store.add_embeddings(
        [1, 2], np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    )

    with pytest.raises(VectorStoreError):
        vector_store.add_embeddings(
            [3], np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        )
    with pytest.raises(VectorStoreError):
        vector_store.search_embeddings(
            np.array([1.0, 0.0], dtype=np.float32), top_k=0
        )

    # No temporary file should be left behind after successful writes.
    assert not faiss_index_path.with_name(faiss_index_path.name + ".tmp").exists()


def test_remove_embeddings_deletes_only_the_requested_vectors(faiss_index_path):
    vector_store.add_embeddings(
        [10, 20, 30],
        np.array(
            [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]],
            dtype=np.float32,
        ),
    )

    vector_store.remove_embeddings([20])
    vector_store.remove_embeddings([])
    vector_store.remove_embeddings([999])

    matches = vector_store.search_embeddings(
        np.array([1.0, 0.0], dtype=np.float32), top_k=10
    )
    assert [chunk_id for chunk_id, _score in matches] == [10, 30]


def test_update_embeddings_removes_and_adds_in_one_operation(faiss_index_path):
    vector_store.add_embeddings(
        [10, 20],
        np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32),
    )

    vector_store.update_embeddings(
        [10],
        [30],
        np.array([[0.8, 0.6]], dtype=np.float32),
    )

    saved_index = faiss.read_index(str(faiss_index_path))
    assert saved_index.ntotal == 2
    stored_ids = set(faiss.vector_to_array(saved_index.id_map))
    assert stored_ids == {20, 30}
    matches = vector_store.search_embeddings(
        np.array([1.0, 0.0], dtype=np.float32), top_k=10
    )
    assert [chunk_id for chunk_id, _score in matches] == [30, 20]


def test_update_embeddings_requires_vectors_for_new_ids(faiss_index_path):
    with pytest.raises(VectorStoreError):
        vector_store.update_embeddings([], [10], None)
