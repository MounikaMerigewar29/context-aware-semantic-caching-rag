"""Tests for Stage 7 context-aware cache validation and document changes."""

import hashlib
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest

from app import config, database
from app.services import embeddings, rag, vector_store
from app.services.vector_store import VectorStoreError
from tests.helpers import build_pdf, saved_files

KEYWORDS = ("attendance", "leave", "library")

ATTENDANCE_PAGE = "The attendance requirement for semester exams is 75 percent."
LEAVE_PAGE = "The leave policy allows 10 days of medical leave per semester."
LIBRARY_PAGE = "The library issues three books for 14 days."

POLICY_PAGES = [ATTENDANCE_PAGE, LEAVE_PAGE, LIBRARY_PAGE]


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


def test_fresh_answer_saves_dependencies_and_valid_exact_hit_works(
    client, fake_embedder, fake_gemini
):
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201
    question = "What is the attendance requirement?"

    first = ask(client, question)
    assert first.status_code == 200
    assert first.json()["cache_hit"] is False
    assert len(fake_gemini) == 1

    cache_key = rag.normalize_question(question)
    dependencies = database.get_cache_dependencies(cache_key, 1)
    assert len(dependencies) == 1
    assert database.are_cache_dependencies_valid(cache_key, 1) is True

    document = next(iter(database.list_documents()))
    chunks = database.get_document_chunks(document["document_id"])
    assert dependencies[0]["chunk_id"] == chunks[0]["chunk_id"]
    assert dependencies[0]["content_hash"] == chunks[0]["content_hash"]

    second = ask(client, question)
    assert second.status_code == 200
    assert second.json()["cache_hit"] is True
    assert second.json()["cache_hit_type"] == "exact"
    assert len(fake_gemini) == 1


def test_stale_chunk_content_rejects_exact_and_semantic_cache_hits(
    client, fake_embedder, fake_gemini
):
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201
    question = "What is the attendance requirement?"
    assert ask(client, question).json()["cache_hit"] is False
    assert len(fake_gemini) == 1

    chunk = database.get_document_chunks(
        database.list_documents()[0]["document_id"]
    )[0]
    changed_text = "The attendance requirement for semester exams is 80 percent."
    changed_hash = hashlib.sha256(changed_text.encode("utf-8")).hexdigest()
    with closing(database.get_connection()) as connection:
        with connection:
            connection.execute(
                "UPDATE chunks SET text = ?, content_hash = ? WHERE id = ?",
                (changed_text, changed_hash, chunk["chunk_id"]),
            )

    # The exact lookup finds the old row, notices the chunk hash mismatch, and
    # regenerates a fresh answer instead of returning the outdated one.
    refreshed = ask(client, question)
    assert refreshed.status_code == 200
    assert refreshed.json()["cache_hit"] is False
    assert len(fake_gemini) == 2

    # The new cache entry is valid again, and the semantic path checks it too.
    assert database.are_cache_dependencies_valid(rag.normalize_question(question), 1)
    assert ask(client, question).json()["cache_hit"] is True

    # Change the chunk again without letting the update endpoint invalidate it.
    changed_text = "The attendance requirement for semester exams is 85 percent."
    changed_hash = hashlib.sha256(changed_text.encode("utf-8")).hexdigest()
    with closing(database.get_connection()) as connection:
        with connection:
            connection.execute(
                "UPDATE chunks SET text = ?, content_hash = ? WHERE id = ?",
                (changed_text, changed_hash, chunk["chunk_id"]),
            )

    paraphrase = ask(client, "What attendance percentage is required?")
    assert paraphrase.status_code == 200
    assert paraphrase.json()["cache_hit"] is False
    assert paraphrase.json()["cache_hit_type"] is None
    assert len(fake_gemini) == 3


def test_document_update_reuses_unchanged_chunks_and_invalidates_only_affected_cache(
    client, fake_embedder, fake_gemini, upload_directory
):
    upload = upload_pdf(client, "college_policy.pdf", POLICY_PAGES)
    assert upload.status_code == 201
    document_id = upload.json()["document_id"]

    attendance_q = "What is the attendance requirement?"
    leave_q = "What is the leave policy?"
    library_q = "What is the library policy?"
    for question in (attendance_q, leave_q, library_q):
        assert ask(client, question).json()["cache_hit"] is False
    assert len(fake_gemini) == 3

    old_chunks = {
        chunk["chunk_index"]: chunk
        for chunk in database.get_document_chunks(document_id)
    }
    old_file = next(
        path for path in saved_files(upload_directory)
        if path.name == f"{document_id}.pdf"
    )
    old_file_bytes = old_file.read_bytes()
    updated_attendance = "The attendance requirement for semester exams is 80 percent."
    updated_pages = [updated_attendance, LEAVE_PAGE, LIBRARY_PAGE]

    response = replace_pdf(
        client,
        document_id,
        "college_policy_v2.pdf",
        updated_pages,
    )
    assert response.status_code == 200
    data = response.json()
    assert data["document_id"] == document_id
    assert data["original_filename"] == "college_policy_v2.pdf"
    assert data["page_count"] == 3
    assert data["chunk_count"] == 3
    assert data["reused_chunk_count"] == 2
    assert data["replaced_chunk_count"] == 1
    assert data["invalidated_cache_entries"] == 1
    assert data["extracted_text_preview"].startswith(updated_attendance)

    new_chunks = {
        chunk["chunk_index"]: chunk
        for chunk in database.get_document_chunks(document_id)
    }
    assert new_chunks[0]["chunk_id"] != old_chunks[0]["chunk_id"]
    assert new_chunks[0]["text"] == updated_attendance
    assert new_chunks[1]["chunk_id"] == old_chunks[1]["chunk_id"]
    assert new_chunks[2]["chunk_id"] == old_chunks[2]["chunk_id"]

    # The old PDF was replaced by the newly uploaded file.
    files = saved_files(upload_directory)
    assert len(files) == 1
    assert files[0].read_bytes() != old_file_bytes
    assert files[0].name != f"{document_id}.pdf"

    # Unaffected cached answers are still valid and hit without Gemini.
    assert ask(client, leave_q).json()["cache_hit"] is True
    assert ask(client, library_q).json()["cache_hit"] is True
    assert len(fake_gemini) == 3

    # The attendance answer used the changed chunk, so it was invalidated.
    assert (
        database.get_exact_cache_entry(rag.normalize_question(attendance_q), 1)
        is None
    )
    refreshed = ask(client, attendance_q)
    assert refreshed.status_code == 200
    assert refreshed.json()["cache_hit"] is False
    assert len(fake_gemini) == 4
    assert ask(client, attendance_q).json()["cache_hit"] is True
    assert len(fake_gemini) == 4

    dependencies = database.get_cache_dependencies(
        rag.normalize_question(attendance_q), 1
    )
    assert dependencies[0]["chunk_id"] == new_chunks[0]["chunk_id"]
    assert dependencies[0]["content_hash"] == new_chunks[0]["content_hash"]


def test_answer_depending_on_multiple_chunks_is_invalidated_if_any_chunk_changes(
    client, fake_embedder, fake_gemini
):
    upload = upload_pdf(client, "college_policy.pdf", POLICY_PAGES)
    assert upload.status_code == 201
    document_id = upload.json()["document_id"]
    question = "What is the attendance requirement?"
    first = ask(client, question, top_k=4)
    assert first.status_code == 200
    assert first.json()["cache_hit"] is False
    assert len(first.json()["sources"]) == 3
    assert len(database.get_cache_dependencies(rag.normalize_question(question), 4)) == 3

    updated_pages = [
        ATTENDANCE_PAGE,
        LEAVE_PAGE,
        "The library issues five books for 21 days.",
    ]
    response = replace_pdf(client, document_id, "updated.pdf", updated_pages)
    assert response.status_code == 200
    assert response.json()["reused_chunk_count"] == 2
    assert response.json()["replaced_chunk_count"] == 1
    assert response.json()["invalidated_cache_entries"] == 1

    # The answer used the changed library chunk as part of its context, so the
    # whole cached answer is invalidated even though the attendance chunk stayed.
    after_update = ask(client, question, top_k=4)
    assert after_update.json()["cache_hit"] is False
    assert len(fake_gemini) == 2


def test_updating_with_same_content_reuses_all_chunks_and_keeps_cache(
    client, fake_embedder, fake_gemini, upload_directory
):
    upload = upload_pdf(client, "college_policy.pdf", POLICY_PAGES)
    assert upload.status_code == 201
    document_id = upload.json()["document_id"]
    question = "What is the attendance requirement?"
    assert ask(client, question).json()["cache_hit"] is False
    old_chunk_ids = [
        chunk["chunk_id"] for chunk in database.get_document_chunks(document_id)
    ]

    response = replace_pdf(client, document_id, "college_policy.pdf", POLICY_PAGES)
    assert response.status_code == 200
    data = response.json()
    assert data["chunk_count"] == 3
    assert data["reused_chunk_count"] == 3
    assert data["replaced_chunk_count"] == 0
    assert data["invalidated_cache_entries"] == 0
    assert [
        chunk["chunk_id"] for chunk in database.get_document_chunks(document_id)
    ] == old_chunk_ids

    hit = ask(client, question)
    assert hit.json()["cache_hit"] is True
    assert hit.json()["cache_hit_type"] == "exact"
    assert len(fake_gemini) == 1
    assert len(saved_files(upload_directory)) == 1


def test_semantic_cache_entry_is_invalidated_when_its_chunk_changes(
    client, fake_embedder, fake_gemini
):
    upload = upload_pdf(client, "college_policy.pdf", POLICY_PAGES)
    assert upload.status_code == 201
    document_id = upload.json()["document_id"]
    original_question = "What is the attendance requirement?"
    assert ask(client, original_question).json()["cache_hit"] is False

    paraphrase = "What attendance percentage is required?"
    semantic_hit = ask(client, paraphrase)
    assert semantic_hit.json()["cache_hit"] is True
    assert semantic_hit.json()["cache_hit_type"] == "semantic"
    assert len(fake_gemini) == 1

    # Update only the attendance page, which invalidates the cached answer.
    updated_pages = [
        "The attendance requirement for semester exams is 80 percent.",
        LEAVE_PAGE,
        LIBRARY_PAGE,
    ]
    response = replace_pdf(client, document_id, "updated.pdf", updated_pages)
    assert response.status_code == 200
    assert response.json()["invalidated_cache_entries"] == 1

    after_update = ask(client, paraphrase)
    assert after_update.status_code == 200
    assert after_update.json()["cache_hit"] is False
    assert after_update.json()["cache_hit_type"] is None
    assert len(fake_gemini) == 2


def test_delete_document_invalidates_its_cache_and_cleans_up(
    client, fake_embedder, fake_gemini, upload_directory
):
    first = upload_pdf(client, "attendance.pdf", [ATTENDANCE_PAGE])
    second = upload_pdf(client, "library.pdf", [LIBRARY_PAGE])
    assert first.status_code == 201
    assert second.status_code == 201
    first_id = first.json()["document_id"]
    second_id = second.json()["document_id"]

    attendance_q = "What is the attendance requirement?"
    library_q = "What is the library policy?"
    assert ask(client, attendance_q).json()["cache_hit"] is False
    assert ask(client, library_q).json()["cache_hit"] is False
    assert len(fake_gemini) == 2

    first_chunks = database.get_document_chunks(first_id)
    first_chunk_ids = {int(chunk["chunk_id"]) for chunk in first_chunks}

    listing = client.get("/documents")
    assert listing.status_code == 200
    listed = listing.json()
    assert len(listed) == 2
    listed_by_id = {item["document_id"]: item for item in listed}
    assert listed_by_id[first_id]["original_filename"] == "attendance.pdf"
    assert listed_by_id[first_id]["chunk_count"] == 1
    assert listed_by_id[second_id]["chunk_count"] == 1
    assert set(listed_by_id[first_id]) == {
        "document_id",
        "original_filename",
        "page_count",
        "character_count",
        "uploaded_at",
        "chunk_count",
    }

    deleted = client.delete(f"/documents/{first_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {
        "document_id": first_id,
        "original_filename": "attendance.pdf",
        "deleted": True,
        "invalidated_cache_entries": 1,
    }

    assert database.get_document(first_id) is None
    assert database.get_document_chunks(first_id) == []
    assert database.get_exact_cache_entry(rag.normalize_question(attendance_q), 1) is None
    assert database.get_cache_dependencies(
        rag.normalize_question(attendance_q), 1
    ) == []
    assert database.get_exact_cache_entry(rag.normalize_question(library_q), 1) is not None

    # Only the deleted document's file and vectors are removed.
    files = saved_files(upload_directory)
    assert [path.name for path in files] == [f"{second_id}.pdf"]
    matches = database.get_chunks_by_ids(sorted(first_chunk_ids))
    assert matches == {}

    # The unaffected document's cached answer still hits without Gemini.
    still_cached = ask(client, library_q)
    assert still_cached.json()["cache_hit"] is True
    assert still_cached.json()["cache_hit_type"] == "exact"
    assert len(fake_gemini) == 2

    assert len(database.get_document_chunks(second_id)) == 1
    matches = vector_store.search_embeddings(
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        top_k=10,
    )
    indexed_chunk_ids = {int(chunk_id) for chunk_id, _score in matches}
    assert not (first_chunk_ids & indexed_chunk_ids)


def test_legacy_cache_entry_without_dependencies_is_invalidated(
    client, fake_embedder, fake_gemini
):
    assert upload_pdf(client, "college_policy.pdf", POLICY_PAGES).status_code == 201
    question = "What is the attendance requirement?"
    assert ask(client, question).json()["cache_hit"] is False
    assert len(fake_gemini) == 1

    cache_key = rag.normalize_question(question)
    with closing(database.get_connection()) as connection:
        with connection:
            connection.execute(
                """
                DELETE FROM cache_dependencies
                WHERE normalized_question = ? AND top_k = ?
                """,
                (cache_key, 1),
            )

    refreshed = ask(client, question)
    assert refreshed.status_code == 200
    assert refreshed.json()["cache_hit"] is False
    assert len(fake_gemini) == 2
    assert len(database.get_cache_dependencies(cache_key, 1)) == 1

    hit = ask(client, question)
    assert hit.json()["cache_hit"] is True
    assert len(fake_gemini) == 2


def test_update_errors_leave_the_existing_document_unchanged(
    client, fake_embedder, fake_gemini, upload_directory
):
    upload = upload_pdf(client, "college_policy.pdf", POLICY_PAGES)
    assert upload.status_code == 201
    document_id = upload.json()["document_id"]
    question = "What is the attendance requirement?"
    assert ask(client, question).json()["cache_hit"] is False

    original_document = database.get_document(document_id)
    original_chunks = database.get_document_chunks(document_id)
    original_file = upload_directory / f"{document_id}.pdf"
    original_bytes = original_file.read_bytes()

    # Missing document.
    missing = replace_pdf(client, "does-not-exist", "new.pdf", [ATTENDANCE_PAGE])
    assert missing.status_code == 404
    assert missing.json() == {"detail": "Document not found."}
    assert client.delete("/documents/does-not-exist").status_code == 404

    # Invalid replacements keep the existing file and metadata.
    non_pdf = client.put(
        f"/documents/{document_id}",
        files={"file": ("notes.txt", b"not a pdf", "text/plain")},
    )
    assert non_pdf.status_code == 415
    fake_pdf = client.put(
        f"/documents/{document_id}",
        files={"file": ("fake.pdf", b"not really a pdf", "application/pdf")},
    )
    assert fake_pdf.status_code == 400

    # Another document's exact PDF is still rejected as a duplicate.
    other = upload_pdf(client, "other.pdf", [LIBRARY_PAGE])
    assert other.status_code == 201
    duplicate = replace_pdf(client, document_id, "copy.pdf", [LIBRARY_PAGE])
    assert duplicate.status_code == 409
    assert duplicate.json() == {
        "detail": "This PDF has already been uploaded. Duplicate documents are not allowed."
    }

    assert database.get_document(document_id) == original_document
    assert database.get_document_chunks(document_id) == original_chunks
    assert original_file.read_bytes() == original_bytes
    assert database.get_exact_cache_entry(rag.normalize_question(question), 1) is not None
    assert len(fake_gemini) == 1


def test_update_vector_failure_rolls_back_database_and_cache(
    client, fake_embedder, fake_gemini, monkeypatch, upload_directory
):
    upload = upload_pdf(client, "college_policy.pdf", POLICY_PAGES)
    assert upload.status_code == 201
    document_id = upload.json()["document_id"]
    question = "What is the attendance requirement?"
    assert ask(client, question).json()["cache_hit"] is False

    original_document = database.get_document(document_id)
    original_chunks = database.get_document_chunks(document_id)
    original_file = upload_directory / f"{document_id}.pdf"
    original_bytes = original_file.read_bytes()

    def failing_update(*args, **kwargs):
        raise VectorStoreError("simulated vector update failure")

    monkeypatch.setattr(vector_store, "update_embeddings", failing_update)

    updated_pages = [
        "The attendance requirement for semester exams is 80 percent.",
        LEAVE_PAGE,
        LIBRARY_PAGE,
    ]
    response = replace_pdf(client, document_id, "updated.pdf", updated_pages)
    assert response.status_code == 500
    assert response.json() == {
        "detail": "The PDF could not be indexed for search. Please try again."
    }

    # The failed update changed nothing: old PDF, chunks, and cached answer stay.
    assert database.get_document(document_id) == original_document
    assert database.get_document_chunks(document_id) == original_chunks
    assert original_file.read_bytes() == original_bytes
    files = saved_files(upload_directory)
    assert [path.name for path in files] == [f"{document_id}.pdf"]
    assert database.get_exact_cache_entry(rag.normalize_question(question), 1) is not None
    assert len(fake_gemini) == 1
