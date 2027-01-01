"""Stage 4: retrieve document chunks and generate a grounded answer with Gemini.

The basic RAG flow is:
1. Embed the question and retrieve the most similar document chunks.
2. Put those chunks into a prompt with numbered [Source N] labels.
3. Ask Gemini to answer using only those excerpts.
4. Return the answer together with the source details for the chunks sent.
"""

import json
import logging
from typing import Any

from app import config, database
from app.services import indexing_service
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


def _read_cached_answer(
    normalized_question: str,
    top_k: int,
) -> dict[str, Any] | None:
    """Return a usable cached answer, or None when the cache cannot be used."""
    try:
        entry = database.get_exact_cache_entry(normalized_question, top_k)
    except Exception:
        logger.exception("Exact cache lookup failed")
        return None

    if entry is None:
        return None

    try:
        sources = json.loads(entry["sources_json"])
    except (TypeError, ValueError):
        logger.exception("Cached sources could not be read")
        return None

    if not isinstance(sources, list):
        logger.error("Cached sources are not a list")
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


def _store_cached_answer(
    normalized_question: str,
    top_k: int,
    question: str,
    answer: str,
    sources: list[dict[str, str | int | float]],
    model: str,
    usage: dict[str, int | None],
) -> None:
    """Save an answer for later exact-match questions; failures are only logged."""
    try:
        database.save_exact_cache_entry(
            normalized_question=normalized_question,
            top_k=top_k,
            question=question,
            answer=answer,
            sources=sources,
            model=model,
            usage=usage,
        )
    except Exception:
        logger.exception("Saving exact cache entry failed")


def _retrieve_chunks(question: str, top_k: int) -> list[dict[str, str | int | float]]:
    try:
        results = indexing_service.search_similar_chunks(question, top_k=top_k)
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
    """Retrieve relevant chunks and ask Gemini for a grounded answer."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise RagError(422, "The question must not be empty.")
    if top_k <= 0 or top_k > MAX_TOP_K:
        raise RagError(422, f"top_k must be between 1 and {MAX_TOP_K}.")

    normalized_question = normalize_question(cleaned_question)
    cached = _read_cached_answer(normalized_question, top_k)
    if cached is not None:
        return {
            "question": cleaned_question,
            "answer": cached["answer"],
            "sources": cached["sources"],
            "model": cached["model"],
            "usage": cached["usage"],
            "cache_hit": True,
        }

    chunks = _retrieve_chunks(cleaned_question, top_k)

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
    }
    _store_cached_answer(
        normalized_question=normalized_question,
        top_k=top_k,
        question=cleaned_question,
        answer=answer,
        sources=sources,
        model=model,
        usage=usage,
    )
    return result
