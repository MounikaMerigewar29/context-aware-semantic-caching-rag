r"""Stage 8: compare the four cache variants with a reproducible scenario.

Run from the project root:

    .\.venv\Scripts\python.exe evaluation\run_evaluation.py
    .\.venv\Scripts\python.exe evaluation\run_evaluation.py --answerer gemini

The script never reads or writes the real ``data/`` directory. Every variant
gets its own temporary upload folder, SQLite database, and FAISS index.

By default the answer generator is a deterministic local extractive answerer,
so the benchmark can be repeated without API cost or network variability. Use
``--answerer gemini`` to measure the real Gemini API instead.
"""

import argparse
import json
import math
import platform
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

# Allow both "python evaluation\run_evaluation.py" and module imports in tests.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient

from app import config, database
from app.main import app
from app.services import document_service, embeddings, rag, vector_store
from tests.helpers import build_pdf

CACHE_VARIANTS = ("off", "exact", "semantic", "context_aware")
TOP_K = 1

ATTENDANCE_PAGE = "The attendance requirement for semester exams is 75 percent."
LEAVE_PAGE = "The leave policy allows 10 days of medical leave per semester."
LIBRARY_PAGE = "The library issues three books for 14 days."
INITIAL_PAGES = [ATTENDANCE_PAGE, LEAVE_PAGE, LIBRARY_PAGE]
UPDATED_PAGES = [
    "The attendance requirement for semester exams is 80 percent.",
    LEAVE_PAGE,
    LIBRARY_PAGE,
]

ATTENDANCE_QUESTION = "What is the attendance requirement for semester exams?"
ATTENDANCE_PARAPHRASE = "What is the required attendance for semester exams?"
LEAVE_QUESTION = "How many days of medical leave are allowed?"
LIBRARY_QUESTION = "How many books can students borrow from the library?"

OUTDATED_ATTENDANCE = ("75 percent", "75%")
CURRENT_ATTENDANCE = ("80 percent", "80%")
NO_CONTEXT_MARKERS = ("could not find", "couldn't find")


def _first_source_excerpt(prompt: str) -> str:
    """Extract the first numbered source excerpt from a RAG prompt."""
    source_marker = "[Source 1] "
    question_marker = "\n\nQuestion: "
    try:
        source_start = prompt.index(source_marker)
        body_start = prompt.index("\n", source_start) + 1
        body_end = prompt.index(question_marker, body_start)
    except ValueError as exc:
        raise RuntimeError("The prompt did not contain a source excerpt.") from exc

    excerpt = prompt[body_start:body_end]
    next_source = excerpt.find("\n\n[Source ")
    if next_source != -1:
        excerpt = excerpt[:next_source]
    return excerpt.strip()


def _local_request_gemini(prompt: str, *, api_key: str, model: str):
    """Return a deterministic extractive answer without calling Gemini."""
    excerpt = _first_source_excerpt(prompt)
    return SimpleNamespace(
        text=f"{excerpt} [Source 1]",
        usage_metadata=None,
    )


def _install_answerer(answerer: str, min_request_interval: float = 0.0):
    """Install the selected answer backend and return its call recorder."""
    calls: list[dict[str, str]] = []
    throttle_state = {"slept_seconds": 0.0}
    original_request = rag._request_gemini
    original_api_key = config.GEMINI_API_KEY
    original_model = config.GEMINI_MODEL
    last_request_started: float | None = None

    def wait_for_rate_limit() -> None:
        nonlocal last_request_started
        if min_request_interval <= 0:
            return
        now = time.monotonic()
        if last_request_started is not None:
            remaining = min_request_interval - (now - last_request_started)
            if remaining > 0:
                time.sleep(remaining)
                throttle_state["slept_seconds"] += remaining
        last_request_started = time.monotonic()

    if answerer == "local":
        config.GEMINI_API_KEY = "local-evaluation-key"
        config.GEMINI_MODEL = "local-extractive-answerer"

        def local_request(prompt: str, *, api_key: str, model: str):
            wait_for_rate_limit()
            calls.append({"prompt": prompt, "api_key": api_key, "model": model})
            return _local_request_gemini(prompt, api_key=api_key, model=model)

        rag._request_gemini = local_request
    else:
        api_key = str(config.GEMINI_API_KEY or "").strip()
        model = str(config.GEMINI_MODEL or "").strip()
        if (
            not api_key
            or api_key.startswith("replace_")
            or not model
            or model.startswith("replace_")
        ):
            raise RuntimeError(
                "--answerer gemini requires GEMINI_API_KEY and GEMINI_MODEL in .env."
            )

        def gemini_request(prompt: str, *, api_key: str, model: str):
            wait_for_rate_limit()
            calls.append({"prompt": prompt, "api_key": api_key, "model": model})
            return original_request(prompt, api_key=api_key, model=model)

        rag._request_gemini = gemini_request

    def restore() -> None:
        rag._request_gemini = original_request
        config.GEMINI_API_KEY = original_api_key
        config.GEMINI_MODEL = original_model

    return calls, throttle_state, restore


def _expect_ok(response, action: str) -> dict:
    """Fail with a readable message when an evaluation API call fails."""
    if response.status_code not in (200, 201):
        raise RuntimeError(
            f"{action} failed with HTTP {response.status_code}: {response.text}"
        )
    return response.json()


def _cache_keys() -> set[str]:
    """Return the normalized questions currently stored in the cache."""
    entries = database.list_cache_entries_for_semantic_lookup(TOP_K)
    return {str(entry["normalized_question"]) for entry in entries}


def _matches_any(text: str, markers: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in markers)


def _is_correct(answer: str, expected_markers: tuple[str, ...]) -> bool:
    return _matches_any(answer, expected_markers)


def _answer_is_stale(
    answer: str,
    expected_markers: tuple[str, ...],
    outdated_markers: tuple[str, ...],
) -> bool:
    return not _is_correct(answer, expected_markers) and _matches_any(
        answer, outdated_markers
    )


def _percentile(values: list[float], percentile: int) -> float:
    ordered = sorted(values)
    index = min(
        len(ordered) - 1,
        max(0, math.ceil(percentile / 100 * len(ordered)) - 1),
    )
    return ordered[index]


def _summarize_metrics(steps: list[dict], latencies: list[float]) -> dict:
    total_requests = len(steps)
    cache_hits = sum(1 for step in steps if step["cache_hit"])
    exact_hits = sum(1 for step in steps if step["cache_hit_type"] == "exact")
    semantic_hits = sum(
        1 for step in steps if step["cache_hit_type"] == "semantic"
    )
    stale_answers = sum(1 for step in steps if step["stale"])
    correct_answers = sum(1 for step in steps if step["correct"])

    return {
        "total_requests": total_requests,
        "cache_hits": cache_hits,
        "exact_cache_hits": exact_hits,
        "semantic_cache_hits": semantic_hits,
        "cache_hit_rate": round(cache_hits / total_requests, 4),
        "stale_answers": stale_answers,
        "stale_answer_rate": round(stale_answers / total_requests, 4),
        "correct_answers": correct_answers,
        "answer_accuracy": round(correct_answers / total_requests, 4),
        "mean_latency_ms": round(statistics.mean(latencies), 3),
        "median_latency_ms": round(statistics.median(latencies), 3),
        "p95_latency_ms": round(_percentile(latencies, 95), 3),
    }


def _run_variant(
    mode: str,
    calls: list[dict[str, str]],
    throttle_state: dict[str, float],
    threshold: float,
) -> dict:
    """Run the full upload/ask/update/delete scenario for one cache mode."""
    previous_mode = config.CACHE_MODE
    previous_threshold = config.SEMANTIC_CACHE_THRESHOLD
    previous_database_path = database.DATABASE_PATH
    previous_index_path = vector_store.FAISS_INDEX_PATH
    previous_upload_directory = document_service.UPLOAD_DIRECTORY

    config.CACHE_MODE = mode
    config.SEMANTIC_CACHE_THRESHOLD = threshold

    try:
        with tempfile.TemporaryDirectory(prefix=f"mp2-eval-{mode}-") as temp:
            temp_path = Path(temp)
            database.DATABASE_PATH = temp_path / "app.db"
            vector_store.FAISS_INDEX_PATH = temp_path / "faiss.index"
            document_service.UPLOAD_DIRECTORY = temp_path / "uploads"
            calls.clear()

            latencies: list[float] = []
            steps: list[dict] = []
            usage_totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
            usage_seen = {"input_tokens": False, "output_tokens": False, "total_tokens": False}

            def ask(
                phase: str,
                question: str,
                expected_markers: tuple[str, ...],
                outdated_markers: tuple[str, ...] = (),
            ) -> None:
                throttle_state["slept_seconds"] = 0.0
                started = time.perf_counter()
                response = client.post(
                    "/questions/ask",
                    json={"question": question, "top_k": TOP_K},
                )
                raw_latency = time.perf_counter() - started
                # Exclude any optional rate-limit sleep added by the harness.
                latency_ms = max(
                    0.0,
                    raw_latency - throttle_state["slept_seconds"],
                ) * 1000
                data = _expect_ok(response, f"{mode} ask during {phase}")
                answer = str(data["answer"])
                correct = _is_correct(answer, expected_markers)
                stale = _answer_is_stale(
                    answer,
                    expected_markers,
                    outdated_markers,
                )
                step = {
                    "step": len(steps) + 1,
                    "phase": phase,
                    "question": question,
                    "cache_hit": bool(data["cache_hit"]),
                    "cache_hit_type": data.get("cache_hit_type"),
                    "latency_ms": round(latency_ms, 3),
                    "correct": correct,
                    "stale": stale,
                    "answer_preview": answer[:180],
                }
                steps.append(step)
                latencies.append(latency_ms)

                if not data["cache_hit"] and data.get("model") is not None:
                    usage = data.get("usage") or {}
                    for key in usage_totals:
                        value = usage.get(key)
                        if value is not None:
                            usage_seen[key] = True
                            usage_totals[key] += int(value)

            with TestClient(app) as client:
                upload = client.post(
                    "/documents/upload",
                    files={
                        "file": (
                            "college_policy.pdf",
                            build_pdf(INITIAL_PAGES),
                            "application/pdf",
                        )
                    },
                )
                upload_data = _expect_ok(upload, f"{mode} upload")
                document_id = upload_data["document_id"]
                initial_tokens = {"initial_attendance": ("75 percent", "75%")}

                ask(
                    "initial_attendance",
                    ATTENDANCE_QUESTION,
                    initial_tokens["initial_attendance"],
                )
                ask(
                    "initial_attendance_repeat",
                    ATTENDANCE_QUESTION,
                    initial_tokens["initial_attendance"],
                )
                ask(
                    "initial_attendance_paraphrase",
                    ATTENDANCE_PARAPHRASE,
                    initial_tokens["initial_attendance"],
                )
                ask("initial_leave", LEAVE_QUESTION, ("10 days",))
                ask("initial_library", LIBRARY_QUESTION, ("three books", "3 books"))

                before_update_keys = _cache_keys()
                affected_keys = {
                    rag.normalize_question(ATTENDANCE_QUESTION),
                    rag.normalize_question(ATTENDANCE_PARAPHRASE),
                }
                unaffected_before = before_update_keys - affected_keys

                update = client.put(
                    f"/documents/{document_id}",
                    files={
                        "file": (
                            "college_policy_v2.pdf",
                            build_pdf(UPDATED_PAGES),
                            "application/pdf",
                        )
                    },
                )
                update_data = _expect_ok(update, f"{mode} update")
                after_update_keys = _cache_keys()

                ask(
                    "updated_attendance",
                    ATTENDANCE_QUESTION,
                    CURRENT_ATTENDANCE,
                    OUTDATED_ATTENDANCE,
                )
                ask(
                    "updated_attendance_paraphrase",
                    ATTENDANCE_PARAPHRASE,
                    CURRENT_ATTENDANCE,
                    OUTDATED_ATTENDANCE,
                )
                ask("updated_leave", LEAVE_QUESTION, ("10 days",))
                ask("updated_library", LIBRARY_QUESTION, ("three books", "3 books"))

                delete = client.delete(f"/documents/{document_id}")
                delete_data = _expect_ok(delete, f"{mode} delete")
                after_delete_keys = _cache_keys()

                outage_markers = CURRENT_ATTENDANCE + OUTDATED_ATTENDANCE + (
                    "10 days",
                    "three books",
                    "3 books",
                )
                ask(
                    "after_delete_attendance",
                    ATTENDANCE_QUESTION,
                    NO_CONTEXT_MARKERS,
                    outage_markers,
                )
                ask(
                    "after_delete_leave",
                    LEAVE_QUESTION,
                    NO_CONTEXT_MARKERS,
                    outage_markers,
                )

            metrics = _summarize_metrics(steps, latencies)
            metrics.update(
                {
                    "generation_requests": len(calls),
                    "total_input_tokens": (
                        usage_totals["input_tokens"]
                        if usage_seen["input_tokens"]
                        else None
                    ),
                    "total_output_tokens": (
                        usage_totals["output_tokens"]
                        if usage_seen["output_tokens"]
                        else None
                    ),
                    "total_tokens": (
                        usage_totals["total_tokens"]
                        if usage_seen["total_tokens"]
                        else None
                    ),
                    "invalidated_cache_entries_on_update": int(
                        update_data["invalidated_cache_entries"]
                    ),
                    "preserved_unaffected_entries": len(
                        unaffected_before & after_update_keys
                    ),
                    "unnecessary_invalidations": len(
                        unaffected_before - after_update_keys
                    ),
                    "invalidated_cache_entries_on_delete": int(
                        delete_data["invalidated_cache_entries"]
                    ),
                    "remaining_cache_entries_after_delete": len(after_delete_keys),
                    "steps": steps,
                }
            )
            return metrics
    finally:
        config.CACHE_MODE = previous_mode
        config.SEMANTIC_CACHE_THRESHOLD = previous_threshold
        database.DATABASE_PATH = previous_database_path
        vector_store.FAISS_INDEX_PATH = previous_index_path
        document_service.UPLOAD_DIRECTORY = previous_upload_directory


def run_evaluation(
    answerer: str = "local",
    *,
    threshold: float | None = None,
    min_request_interval: float = 0.0,
    input_cost_per_million: float | None = None,
    output_cost_per_million: float | None = None,
) -> dict:
    """Run all four cache variants and return a JSON-serializable report."""
    if answerer not in ("local", "gemini"):
        raise ValueError("answerer must be 'local' or 'gemini'.")
    if min_request_interval < 0:
        raise ValueError("min_request_interval must not be negative.")

    effective_threshold = (
        float(threshold)
        if threshold is not None
        else float(config.SEMANTIC_CACHE_THRESHOLD)
    )
    if not 0.0 <= effective_threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")
    if (
        input_cost_per_million is not None
        and input_cost_per_million < 0
    ) or (
        output_cost_per_million is not None
        and output_cost_per_million < 0
    ):
        raise ValueError("cost rates must not be negative.")

    calls, throttle_state, restore_answerer = _install_answerer(
        answerer,
        min_request_interval=min_request_interval,
    )
    try:
        variants = {}
        for mode in CACHE_VARIANTS:
            variants[mode] = _run_variant(
                mode,
                calls,
                throttle_state,
                effective_threshold,
            )

        for metrics in variants.values():
            input_tokens = metrics["total_input_tokens"]
            output_tokens = metrics["total_output_tokens"]
            if (
                input_cost_per_million is not None
                and output_cost_per_million is not None
                and input_tokens is not None
                and output_tokens is not None
            ):
                metrics["estimated_cost_usd"] = round(
                    (
                        input_tokens * input_cost_per_million
                        + output_tokens * output_cost_per_million
                    )
                    / 1_000_000,
                    6,
                )
            else:
                metrics["estimated_cost_usd"] = None
    finally:
        restore_answerer()

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "configuration": {
            "answerer": (
                "local_extractive" if answerer == "local" else "gemini"
            ),
            "embedding_model": embeddings.EMBEDDING_MODEL_NAME,
            "semantic_cache_threshold": effective_threshold,
            "top_k": TOP_K,
            "generation_model": (
                "local-extractive-answerer"
                if answerer == "local"
                else str(config.GEMINI_MODEL).strip()
            ),
            "min_request_interval_seconds": min_request_interval,
            "latency_excludes_request_throttle": True,
            "input_cost_per_million_tokens": input_cost_per_million,
            "output_cost_per_million_tokens": output_cost_per_million,
            "variants": list(CACHE_VARIANTS),
        },
        "variants": variants,
    }


def print_summary(report: dict) -> None:
    """Print a compact Markdown-style table of the main metrics."""
    config_data = report["configuration"]
    print(
        f"Stage 8 evaluation | answerer={config_data['answerer']} | "
        f"threshold={config_data['semantic_cache_threshold']} | "
        f"top_k={config_data['top_k']}"
    )
    print(
        f"{'variant':<15} {'gen':>4} {'hits':>5} {'hit%':>6} "
        f"{'stale':>5} {'acc%':>6} {'mean_ms':>9} "
        f"{'upd_inv':>7} {'del_inv':>7}"
    )
    for mode in CACHE_VARIANTS:
        metrics = report["variants"][mode]
        print(
            f"{mode:<15} {metrics['generation_requests']:>4} "
            f"{metrics['cache_hits']:>5} "
            f"{metrics['cache_hit_rate'] * 100:>6.1f} "
            f"{metrics['stale_answers']:>5} "
            f"{metrics['answer_accuracy'] * 100:>6.1f} "
            f"{metrics['mean_latency_ms']:>9.1f} "
            f"{metrics['invalidated_cache_entries_on_update']:>7} "
            f"{metrics['invalidated_cache_entries_on_delete']:>7}"
        )
    print(
        "Tokens/cost are reported only when the answerer returns usage "
        "metadata (for example --answerer gemini with cost-rate flags)."
    )


def default_output_path(answerer: str) -> Path:
    """Return the default report path for the selected answerer."""
    filename = (
        "results-gemini.json" if answerer == "gemini" else "results.json"
    )
    return PROJECT_ROOT / "evaluation" / filename


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--answerer",
        choices=("local", "gemini"),
        default="local",
        help="Use the deterministic local answerer or the real Gemini API.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Override SEMANTIC_CACHE_THRESHOLD for this run (0 to 1).",
    )
    parser.add_argument(
        "--min-request-interval",
        type=float,
        default=0.0,
        help=(
            "Minimum seconds between generation requests; use about 5 for "
            "Gemini's 15 requests/minute free-tier limit."
        ),
    )
    parser.add_argument(
        "--input-cost-per-million",
        type=float,
        default=None,
        help="Optional input-token price in USD per million tokens.",
    )
    parser.add_argument(
        "--output-cost-per-million",
        type=float,
        default=None,
        help="Optional output-token price in USD per million tokens.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Where to write the JSON report (default: evaluation/results.json "
            "for local, evaluation/results-gemini.json for gemini)."
        ),
    )
    args = parser.parse_args()
    output_path = args.output or default_output_path(args.answerer)

    try:
        report = run_evaluation(
            answerer=args.answerer,
            threshold=args.threshold,
            min_request_interval=args.min_request_interval,
            input_cost_per_million=args.input_cost_per_million,
            output_cost_per_million=args.output_cost_per_million,
        )
    except Exception as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print_summary(report)
    print(f"JSON report written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
