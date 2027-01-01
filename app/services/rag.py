"""Stages 4-8: grounded answers with configurable exact, semantic, and
context-aware caching.

The flow for a question in the default ``context_aware`` mode is:
1. Check the exact-match cache using the normalized question and top_k, and
   verify that every source chunk it depends on is still unchanged.
2. On an exact miss or stale entry, embed the question once and compare it
   with cached questions that used the same top_k (cosine similarity).
3. If a sufficiently similar cached answer exists and all of its source chunks
   are still unchanged, return it.
4. Otherwise retrieve the most similar document chunks, ask Gemini using only
   those excerpts, and store the answer with its question embedding and the
   chunk dependencies that future cache hits must validate.

Stage 8's ``config.CACHE_MODE`` selects the comparison variant:
- ``off``: never read or write the cache (normal RAG).
- ``exact``: only exact-question cache hits; no dependency tracking.
- ``semantic``: exact and similarity cache hits; no dependency tracking.
- ``context_aware``: exact and semantic hits with dependency validation.
"""

import json
import logging
from typing import Any

import numpy as np

from app import config, database
from app.services import embeddings, indexing_service
from app.services.indexing_service import IndexingError

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 4
MAX_TOP_K = 10

NO_CONTEXT_ANSWER = (
    "I could not find relevant information in the uploaded documents."
)

SYSTEM_INSTRUCTION = (
    "You answer questions using ONLY the document excerpts provided by the user. "
    "Do not use outside knowledge. If the excerpts do not contain enough information "
    "to answer, say that you could not find enough information in the uploaded documents. "
    "Cite the source labels for every fact you use, for example [Source 1]. "
    "Use only source numbers that appear in the excerpts."
)


class RagError(Exception):
    """A question-answering problem with an HTTP status code and matching message."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def normalize_question(question: str) -> str:
    """Normalize case and whitespace for exact-match cache lookups."""
    return " ".join(question.strip().lower().split())


def _embedding_to_bytes(embedding: np.ndarray) -> bytes:
    """Serialize a 1-D float32 embedding for SQLite's BLOB column."""
    return np.asarray(embedding, dtype=np.float32).reshape(-1).tobytes()


def _embedding_from_bytes(value: Any) -> np.ndarray | None:
    """Read a stored embedding, or return None when the bytes are unusable."""
    if not isinstance(value, (bytes, bytearray, memoryview)):
        return None
    try:
        return np.frombuffer(value, dtype=np.float32).copy()
    except (TypeError, ValueError):
        return None


def _cosine_similarity(first: np.ndarray, second: np.ndarray) -> float | None:
    """Return cosine similarity for two same-sized vectors, or None if invalid."""
    if first.shape != second.shape or first.size == 0:
        return None
    if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)):
        return None

    first_norm = float(np.linalg.norm(first))
    second_norm = float(np.linalg.norm(second))
    if first_norm == 0.0 or second_norm == 0.0:
        return None
    return float(np.dot(first, second) / (first_norm * second_norm))


def _decode_cached_sources(sources_json: Any) -> list[Any] | None:
    """Decode the sources saved in SQLite, returning None if they are broken."""
    try:
        sources = json.loads(sources_json)
    except (TypeError, ValueError):
        logger.exception("Cached sources could not be read")
        return None
    if not isinstance(sources, list):
        logger.error("Cached sources are not a list")
        return None
    return sources


def _get_cache_mode() -> str:
    """Return the active evaluation cache mode, falling back safely."""
    mode = getattr(config, "CACHE_MODE", config.DEFAULT_CACHE_MODE)
    if isinstance(mode, str):
        mode = mode.strip().lower()
    if mode not in config.CACHE_MODES:
        logger.warning("Unsupported cache mode %r; using context_aware", mode)
        return config.DEFAULT_CACHE_MODE
    return mode


def _cached_answer_is_current(normalized_question: str, top_k: int) -> bool:
    """Return True only when every saved source chunk still has the same hash.

    An entry without dependency rows (for example one created by an older
    Stage 5/6 version) cannot be proven fresh, so it is invalidated and missed.
    """
    try:
        dependencies_are_valid = database.are_cache_dependencies_valid(
            normalized_question,
            top_k,
        )
    except Exception:
        logger.exception("Cache dependency validation failed")
        return False

    if dependencies_are_valid:
        return True

    logger.info(
        "Invalidating cache entry %r (top_k=%s) because its dependencies are stale",
        normalized_question,
        top_k,
    )
    try:
        database.delete_exact_cache_entry(normalized_question, top_k)
    except Exception:
        logger.exception("Could not delete an invalid cache entry")
    return False


def _read_cached_answer(
    normalized_question: str,
    top_k: int,
    *,
    verify_dependencies: bool,
) -> dict[str, Any] | None:
    """Return a usable exact-match cached answer, or None on a cache miss."""
    try:
        entry = database.get_exact_cache_entry(normalized_question, top_k)
    except Exception:
        logger.exception("Exact cache lookup failed")
        return None

    if entry is None:
        return None

    if verify_dependencies and not _cached_answer_is_current(
        normalized_question,
        top_k,
    ):
        return None

    sources = _decode_cached_sources(entry["sources_json"])
    if sources is None:
        return None

    return {
        "answer": entry["answer"],
        "sources": sources,
        "model": entry["model"],
        "usage": {
            "input_tokens": entry["input_tokens"],
            "output_tokens": entry["output_tokens"],
            "total_tokens": entry["total_tokens"],
        },
    }


def _backfill_cached_embedding(entry: dict[str, Any]) -> np.ndarray | None:
    """Embed an older Stage 5 cache question that has no saved embedding yet."""
    question = entry.get("question")
    normalized_question = entry.get("normalized_question")
    top_k = entry.get("top_k")
    if (
        not isinstance(question, str)
        or not question.strip()
        or not isinstance(normalized_question, str)
        or not isinstance(top_k, int)
    ):
        return None

    try:
        embedding = embeddings.embed_query(question.strip())
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    except Exception:
        logger.exception("Could not embed an older cached question")
        return None
    if vector.size == 0:
        return None

    try:
        database.set_exact_cache_embedding(
            normalized_question,
            top_k,
            _embedding_to_bytes(vector),
        )
    except Exception:
        logger.exception("Could not save the embedding for an older cached question")
    return vector


def _read_semantic_cached_answer(
    question_embedding: np.ndarray,
    top_k: int,
    *,
    verify_dependencies: bool,
) -> dict[str, Any] | None:
    """Return the best cached answer meeting the similarity threshold, if any."""
    try:
        entries = database.list_cache_entries_for_semantic_lookup(top_k)
    except Exception:
        logger.exception("Semantic cache lookup failed")
        return None
    if not entries:
        return None

    query_vector = np.asarray(question_embedding, dtype=np.float32).reshape(-1)
    scored_entries: list[tuple[float, dict[str, Any]]] = []

    for entry in entries:
        raw_embedding = entry.get("question_embedding")
        if raw_embedding is None:
            stored_embedding = _backfill_cached_embedding(entry)
        else:
            stored_embedding = _embedding_from_bytes(raw_embedding)
            if stored_embedding is None:
                logger.error("A cached question embedding is invalid")
        if stored_embedding is None:
            continue

        score = _cosine_similarity(query_vector, stored_embedding)
        if score is None:
            logger.warning(
                "Skipped cached question %r because its embedding is incompatible",
                entry.get("normalized_question"),
            )
            continue
        scored_entries.append((score, entry))

    scored_entries.sort(key=lambda item: item[0], reverse=True)
    threshold = float(config.SEMANTIC_CACHE_THRESHOLD)

    for score, entry in scored_entries:
        if score < threshold:
            break
        normalized_question = entry.get("normalized_question")
        entry_top_k = entry.get("top_k")
        if not isinstance(normalized_question, str) or not isinstance(entry_top_k, int):
            continue
        if verify_dependencies and not _cached_answer_is_current(
            normalized_question,
            entry_top_k,
        ):
            continue
        sources = _decode_cached_sources(entry["sources_json"])
        if sources is None:
            continue
        return {
            "answer": entry["answer"],
            "sources": sources,
            "model": entry["model"],
            "usage": {
                "input_tokens": entry["input_tokens"],
                "output_tokens": entry["output_tokens"],
                "total_tokens": entry["total_tokens"],
            },
            "similarity": score,
        }
    return None


def _embed_question(question: str) -> np.ndarray:
    """Embed a cleaned question once for semantic lookup and retrieval."""
    try:
        embedding = embeddings.embed_query(question)
        vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
    except Exception as exc:
        logger.exception("Question embedding failed")
        raise RagError(
            500,
            "The uploaded documents could not be searched. Please try again.",
        ) from exc
    if vector.size == 0:
        raise RagError(
            500,
            "The uploaded documents could not be searched. Please try again.",
        )
    return vector


def _store_cached_answer(
    normalized_question: str,
    top_k: int,
    question: str,
    answer: str,
    sources: list[dict[str, str | int | float]],
    model: str,
    usage: dict[str, int | None],
    question_embedding: np.ndarray | None,
    chunk_dependencies: list[dict[str, str | int]],
) -> None:
    """Save a fresh answer, embedding, and dependencies; failures are logged."""
    try:
        embedding_bytes = (
            _embedding_to_bytes(question_embedding)
            if question_embedding is not None
            else None
        )
        database.save_exact_cache_entry(
            normalized_question=normalized_question,
            top_k=top_k,
            question=question,
            answer=answer,
            sources=sources,
            model=model,
            usage=usage,
            question_embedding=embedding_bytes,
            chunk_dependencies=chunk_dependencies,
        )
    except Exception:
        logger.exception("Saving cache entry failed")


def _retrieve_chunks(
    question: str,
    top_k: int,
    query_embedding: np.ndarray | None = None,
) -> list[dict[str, str | int | float]]:
    try:
        if query_embedding is None:
            results = indexing_service.search_similar_chunks(question, top_k=top_k)
        else:
            results = indexing_service.search_similar_chunks(
                question,
                top_k=top_k,
                query_embedding=query_embedding,
            )
    except IndexingError as exc:
        logger.exception("Document retrieval failed")
        raise RagError(
            500,
            "The uploaded documents could not be searched. Please try again.",
        ) from exc

    # The same PDF may be uploaded more than once. Passing identical chunks to
    # Gemini more than once wastes context, so keep only the first (best-scoring)
    # copy of each chunk content.
    unique_results = []
    seen_hashes = set()
    for result in results:
        content_hash = result.get("content_hash")
        if content_hash in seen_hashes:
            continue
        if content_hash is not None:
            seen_hashes.add(content_hash)
        unique_results.append(result)
    return unique_results


def build_prompt(question: str, chunks: list[dict[str, str | int | float]]) -> str:
    """Build the prompt containing numbered document excerpts and the question."""
    excerpts = []
    for source_number, chunk in enumerate(chunks, start=1):
        excerpts.append(
            f"[Source {source_number}] File: {chunk['original_filename']} | "
            f"Page: {chunk['page_number']}\n{chunk['text']}"
        )

    context = "\n\n".join(excerpts)
    return (
        "Document excerpts:\n\n"
        f"{context}\n\n"
        f"Question: {question}\n\n"
        "Answer the question using only the document excerpts above. "
        "Cite each fact with its [Source N] label."
    )


def _request_gemini(prompt: str, *, api_key: str, model: str) -> Any:
    """Send one prompt to Gemini and return the SDK response object."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    return client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.0,
            max_output_tokens=600,
        ),
    )


def _generate_with_gemini(prompt: str) -> tuple[str, str, dict[str, int | None]]:
    """Generate an answer and return (answer, model, token usage)."""
    api_key = config.GEMINI_API_KEY.strip()
    model = config.GEMINI_MODEL.strip()

    if (
        not api_key
        or api_key.startswith("replace_")
        or not model
        or model.startswith("replace_")
    ):
        raise RagError(
            503,
            "Gemini is not configured. Set GEMINI_API_KEY and GEMINI_MODEL in .env.",
        )

    try:
        response = _request_gemini(prompt, api_key=api_key, model=model)
    except Exception as exc:
        logger.exception("Gemini request failed")
        raise RagError(
            502,
            "The answer could not be generated right now. Please try again.",
        ) from exc

    answer = (getattr(response, "text", None) or "").strip()
    if not answer:
        logger.error("Gemini returned an empty answer")
        raise RagError(
            502,
            "The answer could not be generated right now. Please try again.",
        )

    usage_metadata = getattr(response, "usage_metadata", None)
    usage = {
        "input_tokens": getattr(usage_metadata, "prompt_token_count", None),
        "output_tokens": getattr(usage_metadata, "candidates_token_count", None),
        "total_tokens": getattr(usage_metadata, "total_token_count", None),
    }
    return answer, model, usage


def answer_question(
    question: str,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, Any]:
    """Retrieve relevant chunks and ask Gemini for a grounded answer.

    Cache reads and writes follow ``config.CACHE_MODE`` so the evaluation
    harness can compare no cache, exact cache, conventional semantic cache, and
    context-aware semantic cache without changing the route.
    """
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise RagError(422, "The question must not be empty.")
    if top_k <= 0 or top_k > MAX_TOP_K:
        raise RagError(422, f"top_k must be between 1 and {MAX_TOP_K}.")

    mode = _get_cache_mode()
    verify_dependencies = mode == "context_aware"
    use_exact_cache = mode in ("exact", "semantic", "context_aware")
    use_semantic_cache = mode in ("semantic", "context_aware")

    normalized_question = normalize_question(cleaned_question)
    cached = None
    if use_exact_cache:
        cached = _read_cached_answer(
            normalized_question,
            top_k,
            verify_dependencies=verify_dependencies,
        )
    if cached is not None:
        return {
            "question": cleaned_question,
            "answer": cached["answer"],
            "sources": cached["sources"],
            "model": cached["model"],
            "usage": cached["usage"],
            "cache_hit": True,
            "cache_hit_type": "exact",
            "cache_similarity": None,
        }

    question_embedding = _embed_question(cleaned_question)
    semantic_cached = None
    if use_semantic_cache:
        semantic_cached = _read_semantic_cached_answer(
            question_embedding,
            top_k,
            verify_dependencies=verify_dependencies,
        )
    if semantic_cached is not None:
        return {
            "question": cleaned_question,
            "answer": semantic_cached["answer"],
            "sources": semantic_cached["sources"],
            "model": semantic_cached["model"],
            "usage": semantic_cached["usage"],
            "cache_hit": True,
            "cache_hit_type": "semantic",
            "cache_similarity": semantic_cached["similarity"],
        }

    chunks = _retrieve_chunks(
        cleaned_question,
        top_k,
        query_embedding=question_embedding,
    )

    if not chunks:
        # Do not cache this message: after a PDF is uploaded, the same question
        # should be allowed to search the new documents.
        return {
            "question": cleaned_question,
            "answer": NO_CONTEXT_ANSWER,
            "sources": [],
            "model": None,
            "usage": None,
            "cache_hit": False,
            "cache_hit_type": None,
            "cache_similarity": None,
        }

    prompt = build_prompt(cleaned_question, chunks)
    answer, model, usage = _generate_with_gemini(prompt)

    sources = []
    for source_number, chunk in enumerate(chunks, start=1):
        sources.append(
            {
                "source_number": source_number,
                "document_id": chunk["document_id"],
                "original_filename": chunk["original_filename"],
                "page_number": chunk["page_number"],
                "chunk_index": chunk["chunk_index"],
                "similarity_score": chunk["similarity_score"],
            }
        )

    result = {
        "question": cleaned_question,
        "answer": answer,
        "sources": sources,
        "model": model,
        "usage": usage,
        "cache_hit": False,
        "cache_hit_type": None,
        "cache_similarity": None,
    }
    chunk_dependencies = [
        {
            "chunk_id": int(chunk["chunk_id"]),
            "content_hash": str(chunk["content_hash"]),
        }
        for chunk in chunks
    ]
    if mode != "off":
        # Conventional exact/semantic variants intentionally do not record
        # dependencies, matching the pre-Stage-7 cache behavior used as the
        # baseline in the Stage 8 evaluation.
        stored_dependencies = (
            chunk_dependencies if mode == "context_aware" else []
        )
        _store_cached_answer(
            normalized_question=normalized_question,
            top_k=top_k,
            question=cleaned_question,
            answer=answer,
            sources=sources,
            model=model,
            usage=usage,
            question_embedding=question_embedding,
            chunk_dependencies=stored_dependencies,
        )
    return result
