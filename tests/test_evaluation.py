"""Tests for Stage 8 cache modes and the evaluation harness."""

from types import SimpleNamespace

import numpy as np
import pytest

from app import config, database
from app.services import embeddings, rag
from evaluation.run_evaluation import default_output_path, run_evaluation
from tests.helpers import build_pdf

KEYWORDS = ("attendance", "leave", "library")

POLICY_PAGES = [
    "The attendance requirement for semester exams is 75 percent.",
    "The leave policy allows 10 days of medical leave per semester.",
    "The library issues three books for 14 days.",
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
    fake_embed_texts = make_fake_embed_texts()
    monkeypatch.setattr(embeddings, "embed_texts", fake_embed_texts)
    return fake_embed_texts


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


def replace_pdf(client, document_id: str, filename: str, pages: list[str]):
    return client.put(
        f"/documents/{document_id}",
        files={"file": (filename, build_pdf(pages), "application/pdf")},
    )


def ask(client, question: str, top_k: int = 1):
    return client.post(
        "/questions/ask",
        json={"question": question, "top_k": top_k},
    )


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        ("", "context_aware"),
        ("off", "off"),
        ("EXACT", "exact"),
        (" semantic ", "semantic"),
        ("context_aware", "context_aware"),
        ("not-a-mode", "context_aware"),
    ],
)
def test_cache_mode_setting_parses_with_a_safe_default(
    monkeypatch, raw_value, expected
):
    monkeypatch.setenv("CACHE_MODE", raw_value)
    assert config._read_cache_mode() == expected


def test_cache_mode_off_never_reads_or_writes_cache(
    client, fake_embedder, fake_gemini, monkeypatch
):
    monkeypatch.setattr(config, "CACHE_MODE", "off")
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201
    question = "What is the attendance requirement?"

    first = ask(client, question)
    second = ask(client, question)

    assert first.json()["cache_hit"] is False
    assert second.json()["cache_hit"] is False
    assert len(fake_gemini) == 2
    assert database.list_cache_entries_for_semantic_lookup(1) == []


def test_cache_mode_exact_uses_exact_only_and_does_not_track_dependencies(
    client, fake_embedder, fake_gemini, monkeypatch
):
    monkeypatch.setattr(config, "CACHE_MODE", "exact")
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201

    first = ask(client, "What is the attendance requirement?")
    repeat = ask(client, "What is the attendance requirement?")
    paraphrase = ask(client, "What attendance percentage is needed?")

    assert first.json()["cache_hit"] is False
    assert repeat.json()["cache_hit"] is True
    assert repeat.json()["cache_hit_type"] == "exact"
    # Even with an almost identical embedding, exact mode never checks semantics.
    assert paraphrase.json()["cache_hit"] is False
    assert len(fake_gemini) == 2
    assert database.get_cache_dependencies(
        rag.normalize_question("What is the attendance requirement?"),
        1,
    ) == []


def test_cache_mode_semantic_skips_dependency_validation_and_can_be_stale(
    client, fake_embedder, fake_gemini, monkeypatch
):
    monkeypatch.setattr(config, "CACHE_MODE", "semantic")
    upload = upload_pdf(client, "college_policy.pdf", POLICY_PAGES)
    assert upload.status_code == 201
    document_id = upload.json()["document_id"]
    question = "What is the attendance requirement?"

    first = ask(client, question)
    paraphrase = ask(client, "What attendance percentage is needed?")
    assert first.json()["cache_hit"] is False
    assert paraphrase.json()["cache_hit"] is True
    assert paraphrase.json()["cache_hit_type"] == "semantic"
    assert len(fake_gemini) == 1

    updated_pages = [
        "The attendance requirement for semester exams is 80 percent.",
        POLICY_PAGES[1],
        POLICY_PAGES[2],
    ]
    update = replace_pdf(client, document_id, "updated.pdf", updated_pages)
    assert update.status_code == 200
    assert update.json()["invalidated_cache_entries"] == 0

    # Conventional semantic caching has no dependency rows to invalidate, so
    # the old answer is still returned after the source chunk changed.
    stale = ask(client, question)
    assert stale.status_code == 200
    assert stale.json()["cache_hit"] is True
    assert stale.json()["cache_hit_type"] == "exact"
    assert stale.json()["answer"] == first.json()["answer"]
    assert len(fake_gemini) == 1


def test_run_evaluation_produces_all_variants_with_real_harness_logic(
    fake_embedder, monkeypatch
):
    monkeypatch.setattr(config, "CACHE_MODE", "context_aware")
    report = run_evaluation(answerer="local")

    assert report["configuration"]["answerer"] == "local_extractive"
    assert report["configuration"]["variants"] == [
        "off",
        "exact",
        "semantic",
        "context_aware",
    ]
    assert set(report["variants"]) == set(report["configuration"]["variants"])

    for metrics in report["variants"].values():
        assert metrics["total_requests"] == 11
        assert metrics["mean_latency_ms"] > 0
        assert metrics["total_tokens"] is None
        assert metrics["estimated_cost_usd"] is None
        assert len(metrics["steps"]) == 11

    off = report["variants"]["off"]
    assert off["cache_hits"] == 0
    assert off["generation_requests"] == 9
    assert off["stale_answers"] == 0
    assert off["answer_accuracy"] == 1.0

    exact = report["variants"]["exact"]
    assert exact["semantic_cache_hits"] == 0
    assert exact["generation_requests"] == 4
    assert exact["stale_answers"] == 4
    assert exact["invalidated_cache_entries_on_update"] == 0

    semantic = report["variants"]["semantic"]
    assert semantic["semantic_cache_hits"] == 2
    assert semantic["generation_requests"] == 3
    assert semantic["stale_answers"] == 4
    assert semantic["invalidated_cache_entries_on_delete"] == 0
    assert semantic["remaining_cache_entries_after_delete"] == 3

    context_aware = report["variants"]["context_aware"]
    assert context_aware["generation_requests"] == 4
    assert context_aware["stale_answers"] == 0
    assert context_aware["answer_accuracy"] == 1.0
    assert context_aware["invalidated_cache_entries_on_update"] == 1
    assert context_aware["preserved_unaffected_entries"] == 2
    assert context_aware["unnecessary_invalidations"] == 0
    assert context_aware["invalidated_cache_entries_on_delete"] == 3
    assert context_aware["remaining_cache_entries_after_delete"] == 0


def test_run_evaluation_rejects_invalid_options():
    with pytest.raises(ValueError):
        run_evaluation(answerer="unknown")
    with pytest.raises(ValueError):
        run_evaluation(answerer="local", threshold=1.5)
    with pytest.raises(ValueError):
        run_evaluation(answerer="local", min_request_interval=-0.1)
    with pytest.raises(ValueError):
        run_evaluation(answerer="local", input_cost_per_million=-1)


def test_default_output_path_does_not_overwrite_local_report_for_gemini():
    assert default_output_path("local").name == "results.json"
    assert default_output_path("gemini").name == "results-gemini.json"
    assert default_output_path("local").parent.name == "evaluation"
    assert default_output_path("gemini").parent.name == "evaluation"
