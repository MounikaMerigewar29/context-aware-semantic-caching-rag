"""Tests for Stage 3 indexing: chunking, embeddings, SQLite, and FAISS wiring.

Most tests replace the real Sentence Transformer model with a tiny keyword
based fake embedder so these tests stay fast and deterministic. The real model
is tested in ``test_embeddings_and_similarity.py``.
"""

import hashlib
from contextlib import closing

import faiss
import numpy as np
import pytest

from app import database
from app.services import chunking, embeddings, indexing_service, vector_store
from tests.helpers import build_pdf, saved_files

KEYWORDS = ("attendance", "leave", "library")
FAKE_VECTOR_DIMENSION = len(KEYWORDS) + 1

POLICY_PAGES = [
    "The attendance requirement for semester exams is 75 percent. "
    "Students must attend classes regularly to stay eligible.",
    "The leave policy allows 10 days of medical leave per semester.",
    "The library issues three books for 14 days and charges a fine for late returns.",
]


def make_fake_embed_texts():
    """Build a deterministic stand-in for ``embeddings.embed_texts``.

    Each text is mapped to a 4-dimensional one-hot-like vector based on which
    policy keyword it contains. Every vector has length 1, just like the real
    normalized embeddings, so cosine scores are simple to predict.
    """

    def fake_embed_texts(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        vectors = []
        for text in texts:
            lowered = text.lower()
            vector = [1.0 if keyword in lowered else 0.0 for keyword in KEYWORDS]
            vector.append(1.0 if not any(vector) else 0.0)
            vectors.append(vector)
        return np.asarray(vectors, dtype=np.float32)

    return fake_embed_texts


@pytest.fixture
def fake_embedder(monkeypatch):
    monkeypatch.setattr(embeddings, "embed_texts", make_fake_embed_texts())


def upload_pdf(client, filename: str, pages: list[str]):
    return client.post(
        "/documents/upload",
        files={"file": (filename, build_pdf(pages), "application/pdf")},
    )


def row_count(table: str) -> int:
    with closing(database.get_connection()) as connection:
        row = connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
    return int(row[0])


def test_upload_indexes_document_and_supports_similarity_search(
    client, fake_embedder, upload_directory, faiss_index_path
):
    response = upload_pdf(client, "college_policy.pdf", POLICY_PAGES)

    assert response.status_code == 201
    data = response.json()

    # The Stage 2 upload response contract is unchanged: exactly five fields.
    assert set(data) == {
        "document_id",
        "original_filename",
        "page_count",
        "extracted_character_count",
        "extracted_text_preview",
    }
    assert data["page_count"] == 3
    assert len(saved_files(upload_directory)) == 1

    document = database.get_document(data["document_id"])
    assert document is not None
    assert document["original_filename"] == "college_policy.pdf"
    assert document["stored_filename"] == f"{data['document_id']}.pdf"
    assert document["page_count"] == 3
    assert document["character_count"] == data["extracted_character_count"]
    assert document["uploaded_at"]

    chunks = database.get_document_chunks(data["document_id"])
    assert len(chunks) == 3
    assert [chunk["chunk_index"] for chunk in chunks] == [0, 1, 2]
    assert [chunk["page_number"] for chunk in chunks] == [1, 2, 3]
    for chunk in chunks:
        assert chunk["character_count"] == len(chunk["text"])
        assert chunk["content_hash"] == hashlib.sha256(
            chunk["text"].encode("utf-8")
        ).hexdigest()

    # The FAISS index stores one vector per chunk, keyed by the SQLite chunk ID.
    index = faiss.read_index(str(faiss_index_path))
    assert index.ntotal == 3
    assert index.d == FAKE_VECTOR_DIMENSION

    attendances = indexing_service.search_similar_chunks(
        "What attendance is required for semester exams?", top_k=1
    )
    assert len(attendances) == 1
    assert attendances[0]["page_number"] == 1
    assert attendances[0]["document_id"] == data["document_id"]
    assert attendances[0]["original_filename"] == "college_policy.pdf"
    assert attendances[0]["chunk_id"] in {chunk["chunk_id"] for chunk in chunks}
    assert attendances[0]["similarity_score"] == pytest.approx(1.0, abs=1e-5)

    leave = indexing_service.search_similar_chunks(
        "How many days of medical leave are allowed?", top_k=1
    )
    assert leave[0]["page_number"] == 2

    library = indexing_service.search_similar_chunks(
        "How many books can a student borrow from the library?", top_k=2
    )
    assert len(library) == 2
    assert library[0]["page_number"] == 3
    assert library[0]["similarity_score"] >= library[1]["similarity_score"]
    assert library[0]["similarity_score"] == pytest.approx(1.0, abs=1e-5)
    assert library[1]["similarity_score"] == pytest.approx(0.0, abs=1e-5)


def test_long_page_is_split_into_multiple_indexed_chunks(
    client, fake_embedder, faiss_index_path
):
    long_page = " ".join(
        f"Rule {i}: students must follow the attendance policy for every course."
        for i in range(1, 31)
    )

    response = upload_pdf(client, "long_policy.pdf", [long_page])

    assert response.status_code == 201
    document_id = response.json()["document_id"]

    chunks = database.get_document_chunks(document_id)
    assert len(chunks) > 1
    assert [chunk["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert {chunk["page_number"] for chunk in chunks} == {1}
    assert all(len(chunk["text"]) <= chunking.CHUNK_SIZE for chunk in chunks)
    assert all("attendance" in chunk["text"] for chunk in chunks)

    index = faiss.read_index(str(faiss_index_path))
    assert index.ntotal == len(chunks)


def test_pdf_without_extractable_text_is_stored_but_not_indexed(
    client, fake_embedder, faiss_index_path
):
    response = upload_pdf(client, "blank.pdf", [""])

    assert response.status_code == 201
    data = response.json()
    assert data["page_count"] == 1
    assert data["extracted_character_count"] == 0
    assert data["extracted_text_preview"] == ""

    document = database.get_document(data["document_id"])
    assert document is not None
    assert database.get_document_chunks(data["document_id"]) == []
    assert not faiss_index_path.exists()
    assert indexing_service.search_similar_chunks("attendance requirement") == []


def test_two_documents_share_one_index_and_keep_their_metadata(
    client, fake_embedder, faiss_index_path
):
    first = upload_pdf(
        client,
        "attendance_policy.pdf",
        ["The attendance requirement is 75 percent for all students."],
    )
    second = upload_pdf(
        client,
        "library_rules.pdf",
        ["The library issues three books for 14 days."],
    )
    assert first.status_code == 201
    assert second.status_code == 201

    first_id = first.json()["document_id"]
    second_id = second.json()["document_id"]

    index = faiss.read_index(str(faiss_index_path))
    assert index.ntotal == 2

    library_results = indexing_service.search_similar_chunks(
        "Where can I borrow library books?", top_k=5
    )
    assert [result["document_id"] for result in library_results] == [
        second_id,
        first_id,
    ]
    assert library_results[0]["original_filename"] == "library_rules.pdf"
    assert library_results[0]["page_number"] == 1

    attendance_results = indexing_service.search_similar_chunks(
        "attendance requirement", top_k=1
    )
    assert attendance_results[0]["document_id"] == first_id
    assert attendance_results[0]["original_filename"] == "attendance_policy.pdf"


def test_embedding_failure_returns_500_and_leaves_no_files(
    client, monkeypatch, upload_directory, database_path, faiss_index_path
):
    def failing_embed_texts(texts):
        raise RuntimeError("simulated embedding failure")

    monkeypatch.setattr(embeddings, "embed_texts", failing_embed_texts)

    response = upload_pdf(client, "policy.pdf", POLICY_PAGES)

    assert response.status_code == 500
    assert response.json() == {
        "detail": "The PDF could not be indexed for search. Please try again."
    }
    assert saved_files(upload_directory) == []
    assert not database_path.exists()
    assert not faiss_index_path.exists()


def test_faiss_failure_rolls_back_database_rows_and_removes_pdf(
    client, fake_embedder, monkeypatch, upload_directory, database_path, faiss_index_path
):
    def failing_add_embeddings(chunk_ids, vectors):
        raise vector_store.VectorStoreError("simulated FAISS failure")

    monkeypatch.setattr(vector_store, "add_embeddings", failing_add_embeddings)

    response = upload_pdf(client, "policy.pdf", POLICY_PAGES)

    assert response.status_code == 500
    assert response.json() == {
        "detail": "The PDF could not be indexed for search. Please try again."
    }
    assert saved_files(upload_directory) == []
    assert not faiss_index_path.exists()
    assert database_path.exists()
    assert row_count("documents") == 0
    assert row_count("chunks") == 0


@pytest.mark.parametrize("query, top_k", [("", 5), ("   ", 5), ("valid question", 0)])
def test_search_rejects_invalid_arguments(fake_embedder, query, top_k):
    with pytest.raises(ValueError):
        indexing_service.search_similar_chunks(query, top_k=top_k)
