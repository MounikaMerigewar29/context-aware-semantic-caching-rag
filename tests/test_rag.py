"""Tests for Stage 4 basic RAG question answering.

These tests use a fake embedder and a fake Gemini request so they stay fast and
never need network access or a real API key. The real Gemini call is checked
manually after the automated suite passes.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from app import config
from app.services import embeddings, indexing_service, rag
from tests.helpers import build_pdf

KEYWORDS = ("attendance", "leave", "library")

POLICY_PAGES = [
    "The attendance requirement for semester exams is 75 percent. "
    "Students must attend classes regularly to stay eligible.",
    "The leave policy allows 10 days of medical leave per semester.",
    "The library issues three books for 14 days and charges a fine for late returns.",
]


def make_fake_embed_texts():
    """Return a deterministic keyword-based stand-in for embeddings.embed_texts."""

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
    calls = []
    fake_embed_texts = make_fake_embed_texts()

    def counting_embed_texts(texts: list[str]) -> np.ndarray:
        calls.append(list(texts))
        return fake_embed_texts(texts)

    monkeypatch.setattr(embeddings, "embed_texts", counting_embed_texts)
    return calls


@pytest.fixture
def fake_gemini(monkeypatch):
    """Configure a fake API key/model and record prompts instead of calling Gemini."""
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-api-key")
    monkeypatch.setattr(config, "GEMINI_MODEL", "test-gemini-model")

    calls = []

    def fake_request_gemini(prompt, *, api_key, model):
        calls.append({"prompt": prompt, "api_key": api_key, "model": model})
        return SimpleNamespace(
            text="Students need 75 percent attendance [Source 1].",
            usage_metadata=SimpleNamespace(
                prompt_token_count=120,
                candidates_token_count=12,
                total_token_count=132,
            ),
        )

    monkeypatch.setattr(rag, "_request_gemini", fake_request_gemini)
    return calls


def upload_pdf(client, filename: str, pages: list[str]):
    return client.post(
        "/documents/upload",
        files={"file": (filename, build_pdf(pages), "application/pdf")},
    )


def test_ask_returns_grounded_answer_and_source_references(
    client, fake_embedder, fake_gemini
):
    upload = upload_pdf(client, "college_policy.pdf", POLICY_PAGES)
    assert upload.status_code == 201
    document_id = upload.json()["document_id"]

    question = "How much attendance is required for semester exams?"
    response = client.post("/questions/ask", json={"question": question})

    assert response.status_code == 200
    data = response.json()
    assert data["question"] == question
    assert data["answer"] == "Students need 75 percent attendance [Source 1]."
    assert data["model"] == "test-gemini-model"
    assert data["usage"] == {
        "input_tokens": 120,
        "output_tokens": 12,
        "total_tokens": 132,
    }
    assert data["cache_hit"] is False

    # Three chunks were uploaded, and default top_k=4 returns all three.
    assert len(data["sources"]) == 3
    first_source = data["sources"][0]
    assert first_source["source_number"] == 1
    assert first_source["document_id"] == document_id
    assert first_source["original_filename"] == "college_policy.pdf"
    assert first_source["page_number"] == 1
    assert first_source["chunk_index"] == 0
    assert first_source["similarity_score"] == pytest.approx(1.0, abs=1e-5)

    source_numbers = [source["source_number"] for source in data["sources"]]
    assert source_numbers == [1, 2, 3]

    assert len(fake_gemini) == 1
    call = fake_gemini[0]
    assert call["api_key"] == "test-api-key"
    assert call["model"] == "test-gemini-model"
    prompt = call["prompt"]
    assert question in prompt
    assert "[Source 1] File: college_policy.pdf | Page: 1" in prompt
    assert "The attendance requirement for semester exams is 75 percent." in prompt
    assert "[Source 2] File: college_policy.pdf | Page:" in prompt
    assert "[Source 3] File: college_policy.pdf | Page:" in prompt
    assert "The leave policy allows 10 days of medical leave per semester." in prompt
    assert "The library issues three books for 14 days" in prompt


def test_ask_respects_top_k(client, fake_embedder, fake_gemini):
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201

    response = client.post(
        "/questions/ask",
        json={
            "question": "How much attendance is required for semester exams?",
            "top_k": 5,
        },
    )

    assert response.status_code == 200
    data = response.json()
    # All three chunks are retrieved, capped at the three chunks available.
    assert len(data["sources"]) == 3
    assert [source["source_number"] for source in data["sources"]] == [1, 2, 3]
    assert len(fake_gemini) == 1

    one_source = client.post(
        "/questions/ask",
        json={
            "question": "How much attendance is required for semester exams?",
            "top_k": 1,
        },
    )
    assert one_source.status_code == 200
    assert one_source.json()["cache_hit"] is False
    assert len(one_source.json()["sources"]) == 1
    assert one_source.json()["sources"][0]["page_number"] == 1


def test_retrieve_chunks_removes_duplicate_chunk_content(monkeypatch):
    duplicate_results = [
        {
            "chunk_id": 1,
            "document_id": "doc-1",
            "original_filename": "policy.pdf",
            "chunk_index": 0,
            "page_number": 1,
            "text": "Same chunk text.",
            "content_hash": "same-hash",
            "similarity_score": 0.9,
        },
        {
            "chunk_id": 2,
            "document_id": "doc-2",
            "original_filename": "policy-copy.pdf",
            "chunk_index": 0,
            "page_number": 1,
            "text": "Same chunk text.",
            "content_hash": "same-hash",
            "similarity_score": 0.8,
        },
        {
            "chunk_id": 3,
            "document_id": "doc-1",
            "original_filename": "policy.pdf",
            "chunk_index": 1,
            "page_number": 2,
            "text": "Different chunk text.",
            "content_hash": "other-hash",
            "similarity_score": 0.7,
        },
    ]

    monkeypatch.setattr(
        indexing_service,
        "search_similar_chunks",
        lambda query, top_k: duplicate_results,
    )

    results = rag._retrieve_chunks("attendance question", top_k=5)

    assert [result["chunk_id"] for result in results] == [1, 3]


def test_ask_without_indexed_documents_returns_message_without_gemini(
    client, fake_embedder, monkeypatch
):
    def fail_if_called(*args, **kwargs):
        raise AssertionError("Gemini must not be called when there are no chunks")

    monkeypatch.setattr(rag, "_request_gemini", fail_if_called)

    response = client.post(
        "/questions/ask",
        json={"question": "  What is the attendance policy?  "},
    )

    assert response.status_code == 200
    assert response.json() == {
        "question": "What is the attendance policy?",
        "answer": rag.NO_CONTEXT_ANSWER,
        "sources": [],
        "model": None,
        "usage": None,
        "cache_hit": False,
        "cache_hit_type": None,
        "cache_similarity": None,
    }


def test_ask_returns_503_when_gemini_is_not_configured(
    client, fake_embedder, monkeypatch
):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "")
    monkeypatch.setattr(config, "GEMINI_MODEL", "test-gemini-model")

    upload = upload_pdf(client, "college_policy.pdf", POLICY_PAGES)
    assert upload.status_code == 201

    response = client.post(
        "/questions/ask",
        json={"question": "How much attendance is required?"},
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": "Gemini is not configured. Set GEMINI_API_KEY and GEMINI_MODEL in .env."
    }


def test_ask_returns_502_when_gemini_request_fails(
    client, fake_embedder, monkeypatch
):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-api-key")
    monkeypatch.setattr(config, "GEMINI_MODEL", "test-gemini-model")

    def failing_request_gemini(prompt, *, api_key, model):
        raise RuntimeError("simulated Gemini outage")

    monkeypatch.setattr(rag, "_request_gemini", failing_request_gemini)

    upload = upload_pdf(client, "college_policy.pdf", POLICY_PAGES)
    assert upload.status_code == 201

    response = client.post(
        "/questions/ask",
        json={"question": "How much attendance is required?"},
    )

    assert response.status_code == 502
    assert response.json() == {
        "detail": "The answer could not be generated right now. Please try again."
    }


def test_ask_returns_502_when_gemini_returns_empty_text(
    client, fake_embedder, monkeypatch
):
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-api-key")
    monkeypatch.setattr(config, "GEMINI_MODEL", "test-gemini-model")

    def empty_response(prompt, *, api_key, model):
        return SimpleNamespace(text=None, usage_metadata=None)

    monkeypatch.setattr(rag, "_request_gemini", empty_response)

    upload = upload_pdf(client, "college_policy.pdf", POLICY_PAGES)
    assert upload.status_code == 201

    response = client.post(
        "/questions/ask",
        json={"question": "How much attendance is required?"},
    )

    assert response.status_code == 502
    assert response.json() == {
        "detail": "The answer could not be generated right now. Please try again."
    }


def test_ask_returns_500_when_document_retrieval_fails(
    client, fake_embedder, monkeypatch
):
    upload = upload_pdf(client, "college_policy.pdf", POLICY_PAGES)
    assert upload.status_code == 201

    def failing_search(query, top_k=5, query_embedding=None):
        raise indexing_service.IndexingError("simulated retrieval failure")

    monkeypatch.setattr(indexing_service, "search_similar_chunks", failing_search)

    response = client.post(
        "/questions/ask",
        json={"question": "How much attendance is required?"},
    )

    assert response.status_code == 500
    assert response.json() == {
        "detail": "The uploaded documents could not be searched. Please try again."
    }


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "How much attendance is required?", "top_k": 0},
        {"question": "How much attendance is required?", "top_k": 11},
    ],
)
def test_ask_rejects_invalid_requests(client, payload):
    response = client.post("/questions/ask", json=payload)
    assert response.status_code == 422
