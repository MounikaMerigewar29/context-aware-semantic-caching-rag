"""Tests for Stage 3 real embeddings and semantic similarity.

These tests use the real Sentence Transformer model
(``sentence-transformers/all-MiniLM-L6-v2``). The first run downloads the model
to the local Hugging Face cache, so it may take longer than the other tests.
"""

import faiss
import numpy as np
import pytest

from app.services import embeddings, indexing_service
from tests.helpers import build_pdf

MODEL_DIMENSION = 384

POLICY_PAGES = [
    "The minimum attendance requirement for all students is 75 percent. "
    "Students whose attendance is below 75 percent will not be allowed to "
    "sit for the semester examinations.",
    "The leave policy allows every student up to 10 days of medical leave per "
    "semester. A leave request must be submitted to the department office "
    "with a medical certificate.",
    "The college library issues up to three books to each student for 14 days. "
    "Late returns attract a fine of two rupees per day.",
]


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.dot(first, second))


def test_embeddings_are_normalized_float_vectors_of_expected_size():
    vectors = embeddings.embed_texts(
        [
            "The attendance requirement is 75 percent.",
            "The library lends three books for 14 days.",
        ]
    )

    assert vectors.shape == (2, MODEL_DIMENSION)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    assert embeddings.embed_texts([]).shape == (0, 0)


def test_related_sentences_are_closer_than_unrelated_ones():
    vectors = embeddings.embed_texts(
        [
            "The minimum attendance requirement is 75 percent.",
            "Students need at least 75% attendance to be eligible for exams.",
            "The library issues three books for fourteen days.",
        ]
    )

    related = cosine_similarity(vectors[0], vectors[1])
    unrelated = cosine_similarity(vectors[0], vectors[2])

    assert related > 0.5
    assert related > unrelated + 0.2
    assert embeddings.embed_query("attendance requirement").shape == (MODEL_DIMENSION,)


@pytest.mark.parametrize(
    "question, expected_page",
    [
        ("How much attendance is needed to be eligible for the exams?", 1),
        ("How many days of medical leave can a student take?", 2),
        ("How many books can I borrow from the library?", 3),
        ("What is the fine for returning a library book late?", 3),
    ],
)
def test_semantic_search_finds_the_right_page(
    client, faiss_index_path, question, expected_page
):
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "college_policy.pdf",
                build_pdf(POLICY_PAGES),
                "application/pdf",
            )
        },
    )
    assert response.status_code == 201
    document_id = response.json()["document_id"]

    # A PDF with one chunk per page should produce exactly three vectors.
    index = faiss.read_index(str(faiss_index_path))
    assert index.ntotal == 3
    assert index.d == MODEL_DIMENSION

    results = indexing_service.search_similar_chunks(question, top_k=3)

    assert len(results) == 3
    assert results[0]["page_number"] == expected_page
    assert results[0]["document_id"] == document_id
    assert results[0]["original_filename"] == "college_policy.pdf"
    assert results[0]["text"]
    assert 0.0 < results[0]["similarity_score"] <= 1.0 + 1e-4

    scores = [result["similarity_score"] for result in results]
    assert scores == sorted(scores, reverse=True)
    # The right page should be a clearly better match than the two others.
    assert results[0]["similarity_score"] > results[1]["similarity_score"] + 0.1
