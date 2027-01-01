"""Tests for Stage 6 conventional semantic caching.

The tests fake both the embedder and Gemini. They check cosine-similarity
lookups against cached questions, the configured threshold, and graceful
fallback when semantic cache data is missing or broken.
"""

from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from app import config, database
from app.services import embeddings, indexing_service, rag
from tests.helpers import build_pdf

POLICY_PAGES = [
    "The attendance requirement for semester exams is 75 percent. "
    "Students must attend classes regularly to stay eligible.",
    "The leave policy allows 10 days of medical leave per semester.",
    "The library issues three books for 14 days and charges a fine for late returns.",
]


@pytest.fixture
def fake_embedder(monkeypatch):
    calls: list[list[str]] = []
    overrides: dict[str, np.ndarray] = {}

    def configure(mapping: dict[str, list[float]] | None = None) -> None:
        overrides.clear()
        if mapping:
            overrides.update(
                {
                    text.strip().lower(): np.asarray(vector, dtype=np.float32)
                    for text, vector in mapping.items()
                }
            )

    def fake_embed_texts(texts: list[str]) -> np.ndarray:
        calls.append(list(texts))
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        vectors = []
        for text in texts:
            lowered = text.strip().lower()
            if lowered in overrides:
                vectors.append(overrides[lowered])
            elif "attendance" in lowered:
                vectors.append(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
            elif "leave" in lowered:
                vectors.append(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
            elif "library" in lowered:
                vectors.append(np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32))
            else:
                vectors.append(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32))
        return np.asarray(vectors, dtype=np.float32)

    monkeypatch.setattr(embeddings, "embed_texts", fake_embed_texts)
    return calls, configure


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


def test_paraphrase_hits_semantic_cache_without_retrieval_or_gemini(
    client, fake_embedder, fake_gemini, monkeypatch
):
    _, configure_embedder = fake_embedder
    configure_embedder(
        {
            "how much attendance is required?": [1.0, 0.0, 0.0, 0.0],
            "what attendance percentage is needed?": [0.98, 0.199, 0.0, 0.0],
        }
    )
    search_calls = []
    real_search = indexing_service.search_similar_chunks

    def counting_search(*args, **kwargs):
        search_calls.append(1)
        return real_search(*args, **kwargs)

    monkeypatch.setattr(indexing_service, "search_similar_chunks", counting_search)
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201

    first = client.post(
        "/questions/ask",
        json={"question": "How much attendance is required?"},
    )
    assert first.status_code == 200
    first_data = first.json()
    assert first_data["cache_hit"] is False
    assert first_data["cache_hit_type"] is None
    assert first_data["cache_similarity"] is None
    assert len(fake_gemini) == 1
    assert len(search_calls) == 1

    paraphrase = "What attendance percentage is needed?"
    second = client.post("/questions/ask", json={"question": paraphrase})
    assert second.status_code == 200
    second_data = second.json()
    assert second_data["question"] == paraphrase
    assert second_data["cache_hit"] is True
    assert second_data["cache_hit_type"] == "semantic"
    assert second_data["cache_similarity"] == pytest.approx(0.98, abs=1e-3)
    assert second_data["answer"] == first_data["answer"]
    assert second_data["sources"] == first_data["sources"]
    assert second_data["model"] == first_data["model"]
    assert second_data["usage"] == first_data["usage"]

    # A semantic hit returns before retrieval and before asking Gemini again.
    assert len(fake_gemini) == 1
    assert len(search_calls) == 1

    entry = database.get_exact_cache_entry(
        rag.normalize_question("How much attendance is required?"),
        rag.DEFAULT_TOP_K,
    )
    assert entry is not None
    assert entry["question_embedding"] is not None


def test_unrelated_question_misses_semantic_cache_and_generates_fresh_answer(
    client, fake_embedder, fake_gemini
):
    _, configure_embedder = fake_embedder
    configure_embedder(
        {
            "how much attendance is required?": [1.0, 0.0, 0.0, 0.0],
            "how many library books can i borrow?": [0.0, 0.0, 1.0, 0.0],
        }
    )
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201

    first = client.post(
        "/questions/ask",
        json={"question": "How much attendance is required?"},
    )
    assert first.json()["cache_hit"] is False
    assert len(fake_gemini) == 1

    unrelated = client.post(
        "/questions/ask",
        json={"question": "How many library books can I borrow?"},
    )
    assert unrelated.status_code == 200
    data = unrelated.json()
    assert data["cache_hit"] is False
    assert data["cache_hit_type"] is None
    assert data["cache_similarity"] is None
    assert data["answer"] != first.json()["answer"]
    assert len(fake_gemini) == 2


@pytest.mark.parametrize(
    "threshold, expected_hit, expected_gemini_calls",
    [
        (0.85, True, 1),
        (0.95, False, 2),
    ],
)
def test_semantic_threshold_controls_cache_hit(
    client,
    fake_embedder,
    fake_gemini,
    monkeypatch,
    threshold,
    expected_hit,
    expected_gemini_calls,
):
    _, configure_embedder = fake_embedder
    configure_embedder(
        {
            "attendance rule": [1.0, 0.0, 0.0, 0.0],
            "attendance requirement": [0.9, 0.4358899, 0.0, 0.0],
        }
    )
    monkeypatch.setattr(config, "SEMANTIC_CACHE_THRESHOLD", threshold)
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201

    first = client.post("/questions/ask", json={"question": "attendance rule"})
    assert first.json()["cache_hit"] is False

    second = client.post(
        "/questions/ask",
        json={"question": "attendance requirement"},
    )
    assert second.status_code == 200
    data = second.json()
    assert data["cache_hit"] is expected_hit
    assert len(fake_gemini) == expected_gemini_calls
    if expected_hit:
        assert data["cache_hit_type"] == "semantic"
        assert data["cache_similarity"] == pytest.approx(0.9, abs=1e-3)
        assert data["answer"] == first.json()["answer"]
    else:
        assert data["cache_hit_type"] is None
        assert data["cache_similarity"] is None
        assert data["answer"] != first.json()["answer"]


def test_semantic_threshold_is_inclusive(
    client, fake_embedder, fake_gemini, monkeypatch
):
    _, configure_embedder = fake_embedder
    configure_embedder(
        {
            "attendance rule": [1.0, 0.0, 0.0, 0.0],
            "attendance requirement": [1.0, 0.0, 0.0, 0.0],
        }
    )
    monkeypatch.setattr(config, "SEMANTIC_CACHE_THRESHOLD", 1.0)
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201

    assert (
        client.post("/questions/ask", json={"question": "attendance rule"}).json()[
            "cache_hit"
        ]
        is False
    )
    second = client.post(
        "/questions/ask",
        json={"question": "attendance requirement"},
    )

    data = second.json()
    assert data["cache_hit"] is True
    assert data["cache_hit_type"] == "semantic"
    assert data["cache_similarity"] == pytest.approx(1.0)
    assert len(fake_gemini) == 1


def test_semantic_cache_does_not_reuse_a_different_top_k(
    client, fake_embedder, fake_gemini
):
    _, configure_embedder = fake_embedder
    configure_embedder(
        {
            "how much attendance is required?": [1.0, 0.0, 0.0, 0.0],
            "what attendance percentage is needed?": [1.0, 0.0, 0.0, 0.0],
        }
    )
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201

    first = client.post(
        "/questions/ask",
        json={"question": "How much attendance is required?", "top_k": 4},
    )
    assert first.json()["cache_hit"] is False
    assert len(fake_gemini) == 1

    different_top_k = client.post(
        "/questions/ask",
        json={"question": "What attendance percentage is needed?", "top_k": 1},
    )
    data = different_top_k.json()
    assert data["cache_hit"] is False
    assert data["cache_hit_type"] is None
    assert data["cache_similarity"] is None
    assert len(data["sources"]) == 1
    assert len(fake_gemini) == 2


def test_older_cache_row_without_embedding_is_backfilled_then_hit(
    client, fake_embedder, fake_gemini
):
    _, configure_embedder = fake_embedder
    configure_embedder(
        {
            "how much attendance is required?": [1.0, 0.0, 0.0, 0.0],
            "what attendance percentage is needed?": [0.99, 0.14, 0.0, 0.0],
        }
    )
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201
    question = "How much attendance is required?"
    first = client.post("/questions/ask", json={"question": question})
    assert first.status_code == 200

    # Simulate a Stage 5 row saved before question embeddings were stored.
    with closing(database.get_connection()) as connection:
        with connection:
            connection.execute(
                """
                UPDATE exact_cache
                SET question_embedding = NULL
                WHERE normalized_question = ? AND top_k = ?
                """,
                (rag.normalize_question(question), rag.DEFAULT_TOP_K),
            )

    paraphrase = client.post(
        "/questions/ask",
        json={"question": "What attendance percentage is needed?"},
    )
    assert paraphrase.status_code == 200
    data = paraphrase.json()
    assert data["cache_hit"] is True
    assert data["cache_hit_type"] == "semantic"
    assert data["answer"] == first.json()["answer"]
    assert len(fake_gemini) == 1

    entry = database.get_exact_cache_entry(
        rag.normalize_question(question), rag.DEFAULT_TOP_K
    )
    assert entry is not None
    assert entry["question_embedding"] is not None


def test_semantic_lookup_failure_falls_back_to_normal_rag(
    client, fake_embedder, fake_gemini, monkeypatch
):
    _, configure_embedder = fake_embedder
    configure_embedder(
        {
            "how much attendance is required?": [1.0, 0.0, 0.0, 0.0],
            "what attendance percentage is needed?": [1.0, 0.0, 0.0, 0.0],
        }
    )
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201
    assert (
        client.post(
            "/questions/ask",
            json={"question": "How much attendance is required?"},
        ).status_code
        == 200
    )

    def failing_semantic_lookup(top_k):
        raise RuntimeError("simulated semantic cache read failure")

    monkeypatch.setattr(
        database,
        "list_cache_entries_for_semantic_lookup",
        failing_semantic_lookup,
    )

    response = client.post(
        "/questions/ask",
        json={"question": "What attendance percentage is needed?"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["cache_hit"] is False
    assert data["cache_hit_type"] is None
    assert "Grounded answer" in data["answer"]
    assert len(fake_gemini) == 2


def test_incompatible_cached_embedding_is_skipped(
    client, fake_embedder, fake_gemini
):
    _, configure_embedder = fake_embedder
    configure_embedder(
        {
            "how much attendance is required?": [1.0, 0.0, 0.0, 0.0],
            "what attendance percentage is needed?": [1.0, 0.0, 0.0, 0.0],
        }
    )
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201
    question = "How much attendance is required?"
    assert (
        client.post("/questions/ask", json={"question": question}).status_code == 200
    )

    # Simulate an embedding saved by a model with a different vector size.
    wrong_embedding = np.array([1.0, 0.0], dtype=np.float32).tobytes()
    with closing(database.get_connection()) as connection:
        with connection:
            connection.execute(
                """
                UPDATE exact_cache
                SET question_embedding = ?
                WHERE normalized_question = ? AND top_k = ?
                """,
                (
                    wrong_embedding,
                    rag.normalize_question(question),
                    rag.DEFAULT_TOP_K,
                ),
            )

    response = client.post(
        "/questions/ask",
        json={"question": "What attendance percentage is needed?"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["cache_hit"] is False
    assert data["cache_hit_type"] is None
    assert len(fake_gemini) == 2


@pytest.mark.parametrize(
    "raw_value, expected",
    [
        (None, 0.85),
        ("0.90", 0.90),
        ("not-a-number", 0.85),
        ("1.5", 0.85),
    ],
)
def test_semantic_threshold_setting_parsing(monkeypatch, raw_value, expected):
    if raw_value is None:
        monkeypatch.delenv("SEMANTIC_CACHE_THRESHOLD", raising=False)
    else:
        monkeypatch.setenv("SEMANTIC_CACHE_THRESHOLD", raw_value)

    assert config._read_semantic_cache_threshold() == expected
