"""Tests for Stage 5 exact-match caching.

These tests fake both the embedder and Gemini. They check that repeated
questions are served from SQLite without retrieval or an LLM call, and that
near-matches are still treated as cache misses.
"""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from app import config, database
from app.services import embeddings, rag
from tests.helpers import build_pdf

KEYWORDS = ("attendance", "leave", "library")

POLICY_PAGES = [
    "The attendance requirement for semester exams is 75 percent. "
    "Students must attend classes regularly to stay eligible.",
    "The leave policy allows 10 days of medical leave per semester.",
    "The library issues three books for 14 days and charges a fine for late returns.",
]


def make_fake_embed_texts():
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
    monkeypatch.setattr(config, "GEMINI_API_KEY", "test-api-key")
    monkeypatch.setattr(config, "GEMINI_MODEL", "test-gemini-model")
    calls = []

    def fake_request_gemini(prompt, *, api_key, model):
        calls.append({"prompt": prompt, "api_key": api_key, "model": model})
        return SimpleNamespace(
            text=f"Grounded answer number {len(calls)} [Source 1].",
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


def test_repeated_question_uses_exact_match_cache_without_retrieval_or_gemini(
    client, fake_embedder, fake_gemini
):
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201

    question = "What does the policy say about attendance?"
    first = client.post("/questions/ask", json={"question": question})
    assert first.status_code == 200
    first_data = first.json()
    assert first_data["cache_hit"] is False
    assert first_data["cache_hit_type"] is None
    assert first_data["cache_similarity"] is None
    assert first_data["answer"] == "Grounded answer number 1 [Source 1]."
    assert len(fake_gemini) == 1
    embed_calls_after_first = len(fake_embedder)

    # Different case and extra whitespace normalize to the same cache key.
    normalized_question = "  WHAT does   the policy say about attendance?  "
    second = client.post(
        "/questions/ask", json={"question": normalized_question}
    )
    assert second.status_code == 200
    second_data = second.json()
    assert second_data["cache_hit"] is True
    assert second_data["cache_hit_type"] == "exact"
    assert second_data["cache_similarity"] is None
    assert second_data["question"] == "WHAT does   the policy say about attendance?"
    assert second_data["answer"] == first_data["answer"]
    assert second_data["sources"] == first_data["sources"]
    assert second_data["model"] == first_data["model"]
    assert second_data["usage"] == first_data["usage"]

    # The cache hit skipped both the embedding/retrieval step and Gemini.
    assert len(fake_gemini) == 1
    assert len(fake_embedder) == embed_calls_after_first

    entry = database.get_exact_cache_entry(
        rag.normalize_question(question), rag.DEFAULT_TOP_K
    )
    assert entry is not None
    assert entry["question"] == question
    assert entry["answer"] == first_data["answer"]
    assert json.loads(entry["sources_json"]) == first_data["sources"]
    assert entry["model"] == "test-gemini-model"
    assert entry["input_tokens"] == 120
    assert entry["output_tokens"] == 12
    assert entry["total_tokens"] == 132
    assert entry["created_at"]
    assert entry["question_embedding"] is not None


def test_punctuation_change_uses_semantic_cache_but_top_k_change_misses(
    client, fake_embedder, fake_gemini
):
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201

    question = "How much attendance is required?"
    first = client.post("/questions/ask", json={"question": question})
    assert first.status_code == 200
    assert first.json()["cache_hit"] is False
    assert len(fake_gemini) == 1

    exact_again = client.post("/questions/ask", json={"question": question})
    assert exact_again.json()["cache_hit"] is True
    assert exact_again.json()["cache_hit_type"] == "exact"
    assert len(fake_gemini) == 1

    # The exact key still differs, but the question is similar enough to hit
    # the Stage 6 semantic cache.
    no_question_mark = client.post(
        "/questions/ask", json={"question": "How much attendance is required"}
    )
    no_question_mark_data = no_question_mark.json()
    assert no_question_mark_data["cache_hit"] is True
    assert no_question_mark_data["cache_hit_type"] == "semantic"
    assert no_question_mark_data["cache_similarity"] == pytest.approx(1.0)
    assert no_question_mark_data["answer"] == first.json()["answer"]
    assert len(fake_gemini) == 1

    # A different top_k asks for a different amount of context, so it misses.
    different_top_k = client.post(
        "/questions/ask",
        json={"question": question, "top_k": 1},
    )
    different_top_k_data = different_top_k.json()
    assert different_top_k_data["cache_hit"] is False
    assert different_top_k_data["cache_hit_type"] is None
    assert different_top_k_data["cache_similarity"] is None
    assert len(fake_gemini) == 2


def test_no_context_answer_is_not_cached_so_new_uploads_can_be_searched(
    client, fake_embedder, fake_gemini
):
    question = "What does the policy say about attendance?"

    before_upload = client.post("/questions/ask", json={"question": question})
    assert before_upload.status_code == 200
    before_data = before_upload.json()
    assert before_data["cache_hit"] is False
    assert before_data["cache_hit_type"] is None
    assert before_data["answer"] == rag.NO_CONTEXT_ANSWER
    assert before_data["sources"] == []
    assert len(fake_gemini) == 0

    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201

    after_upload = client.post("/questions/ask", json={"question": question})
    assert after_upload.status_code == 200
    after_data = after_upload.json()
    assert after_data["cache_hit"] is False
    assert after_data["answer"] != rag.NO_CONTEXT_ANSWER
    assert len(after_data["sources"]) > 0
    assert len(fake_gemini) == 1


def test_cache_save_failure_still_returns_the_fresh_answer(
    client, fake_embedder, fake_gemini, monkeypatch
):
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201

    def failing_save(**kwargs):
        raise RuntimeError("simulated cache write failure")

    monkeypatch.setattr(database, "save_exact_cache_entry", failing_save)

    response = client.post(
        "/questions/ask",
        json={"question": "What does the policy say about attendance?"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["cache_hit"] is False
    assert "Grounded answer" in data["answer"]
    assert len(data["sources"]) == 3
    assert len(fake_gemini) == 1


def test_cache_lookup_failure_falls_back_to_the_normal_rag_flow(
    client, fake_embedder, fake_gemini, monkeypatch
):
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201

    def failing_lookup(normalized_question, top_k):
        raise RuntimeError("simulated cache read failure")

    monkeypatch.setattr(database, "get_exact_cache_entry", failing_lookup)

    response = client.post(
        "/questions/ask",
        json={"question": "What does the policy say about attendance?"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["cache_hit"] is False
    assert "Grounded answer" in data["answer"]
    assert len(fake_gemini) == 1
