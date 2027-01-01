"""Tests for Stage 2: PDF upload, validation, storage, and text extraction."""

import hashlib
from contextlib import closing

from pypdf import PdfReader

from app import database
from app.services import document_service
from tests.helpers import build_pdf, saved_files


def test_health_check_still_works(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_valid_multipage_pdf_is_extracted_and_saved(client, upload_directory):
    pdf_bytes = build_pdf(
        [
            "Attendance requirement: 75 percent.",
            "Leave policy: 10 days.",
            "Examination eligibility: 80 percent attendance.\n"
            + "Additional policy text. " * 20,
        ]
    )

    response = client.post(
        "/documents/upload",
        files={"file": ("college_policy.PDF", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    data = response.json()

    assert set(data) == {
        "document_id",
        "original_filename",
        "page_count",
        "extracted_character_count",
        "extracted_text_preview",
    }
    assert data["original_filename"] == "college_policy.PDF"
    assert data["page_count"] == 3

    files = saved_files(upload_directory)
    assert len(files) == 1
    saved_file = files[0]
    assert saved_file.name == f"{data['document_id']}.pdf"
    assert saved_file.read_bytes() == pdf_bytes

    # Compare the reported count with pypdf extracting every page of the saved file.
    reader = PdfReader(saved_file)
    page_character_counts = [len(page.extract_text() or "") for page in reader.pages]
    assert len(page_character_counts) == 3
    assert all(count > 0 for count in page_character_counts)
    assert data["extracted_character_count"] == sum(page_character_counts)

    preview = data["extracted_text_preview"]
    assert preview.startswith("Attendance requirement: 75 percent.")
    assert len(preview) == document_service.TEXT_PREVIEW_LENGTH


def test_original_filename_cannot_control_storage_path(client, upload_directory):
    pdf_bytes = build_pdf(["Safe storage test."])

    response = client.post(
        "/documents/upload",
        files={"file": ("../../attendance policy.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    data = response.json()
    assert data["original_filename"] == "attendance policy.pdf"

    files = saved_files(upload_directory)
    assert len(files) == 1
    saved_file = files[0]
    assert saved_file.name == f"{data['document_id']}.pdf"
    assert saved_file.resolve().parent == upload_directory.resolve()
    assert "attendance" not in saved_file.name
    assert saved_file.read_bytes() == pdf_bytes


def test_non_pdf_file_is_rejected(client, upload_directory):
    response = client.post(
        "/documents/upload",
        files={"file": ("notes.txt", b"plain text, not a PDF", "text/plain")},
    )

    assert response.status_code == 415
    assert response.json() == {"detail": "Only PDF files (.pdf) are accepted."}
    assert saved_files(upload_directory) == []


def test_pdf_extension_with_non_pdf_content_is_rejected(client, upload_directory):
    response = client.post(
        "/documents/upload",
        files={"file": ("fake.pdf", b"this is not a PDF", "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "The uploaded file is not a valid PDF."}
    assert saved_files(upload_directory) == []


def test_valid_pdf_content_with_non_pdf_media_type_is_rejected(client, upload_directory):
    response = client.post(
        "/documents/upload",
        files={"file": ("policy.pdf", build_pdf(["Hello"]), "text/plain")},
    )

    assert response.status_code == 415
    assert response.json() == {
        "detail": "Unsupported file type. Please upload a PDF file."
    }
    assert saved_files(upload_directory) == []


def test_empty_pdf_is_rejected(client, upload_directory):
    response = client.post(
        "/documents/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json() == {"detail": "The uploaded file is empty."}
    assert saved_files(upload_directory) == []


def test_corrupted_pdf_is_rejected(client, upload_directory):
    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "corrupted.pdf",
                b"%PDF-1.7\nthis is not a real PDF body",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert "corrupted" in response.json()["detail"].lower()
    assert saved_files(upload_directory) == []


def test_password_protected_pdf_is_rejected(client, upload_directory):
    encrypted_pdf = build_pdf(["Secret policy text."], password="student-password")

    response = client.post(
        "/documents/upload",
        files={"file": ("locked.pdf", encrypted_pdf, "application/pdf")},
    )

    assert response.status_code == 400
    assert "password-protected" in response.json()["detail"].lower()
    assert saved_files(upload_directory) == []


def test_pdf_over_size_limit_is_rejected(client, upload_directory):
    oversized_pdf = (
        b"%PDF-1.4\n" + b"A" * document_service.MAX_UPLOAD_SIZE_BYTES
    )

    response = client.post(
        "/documents/upload",
        files={"file": ("too_large.pdf", oversized_pdf, "application/pdf")},
    )

    assert response.status_code == 413
    assert "too large" in response.json()["detail"].lower()
    assert "10 MB" in response.json()["detail"]
    assert saved_files(upload_directory) == []


def test_missing_file_field_returns_validation_error(client):
    response = client.post("/documents/upload")

    assert response.status_code == 422


def test_duplicate_pdf_is_rejected_even_with_different_filename(
    client, upload_directory
):
    pdf_bytes = build_pdf(["Attendance requirement is 75 percent."])

    first = client.post(
        "/documents/upload",
        files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
    )
    assert first.status_code == 201
    document_id = first.json()["document_id"]

    second = client.post(
        "/documents/upload",
        files={"file": ("renamed_copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert second.status_code == 409
    assert second.json() == {"detail": document_service.DUPLICATE_PDF_MESSAGE}

    # The rejected duplicate left no extra file or database row behind.
    assert len(saved_files(upload_directory)) == 1
    with closing(database.get_connection()) as connection:
        document_count = connection.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0]
    assert document_count == 1
    stored = database.get_document_by_file_hash(
        hashlib.sha256(pdf_bytes).hexdigest()
    )
    assert stored is not None
    assert stored["document_id"] == document_id


def test_same_filename_with_different_pdf_content_is_allowed(
    client, upload_directory
):
    first = client.post(
        "/documents/upload",
        files={
            "file": (
                "policy.pdf",
                build_pdf(["Policy version one."]),
                "application/pdf",
            )
        },
    )
    second = client.post(
        "/documents/upload",
        files={
            "file": (
                "policy.pdf",
                build_pdf(["Policy version two."]),
                "application/pdf",
            )
        },
    )

    assert first.status_code == 201
    assert second.status_code == 201
    assert first.json()["document_id"] != second.json()["document_id"]
    assert len(saved_files(upload_directory)) == 2


def test_existing_document_without_file_hash_still_blocks_duplicate(
    client, upload_directory
):
    pdf_bytes = build_pdf(["Legacy stored document."])
    first = client.post(
        "/documents/upload",
        files={"file": ("legacy.pdf", pdf_bytes, "application/pdf")},
    )
    assert first.status_code == 201
    document_id = first.json()["document_id"]

    # Simulate a document row created before file hashes were stored.
    with closing(database.get_connection()) as connection:
        with connection:
            connection.execute(
                "UPDATE documents SET file_hash = NULL WHERE document_id = ?",
                (document_id,),
            )

    second = client.post(
        "/documents/upload",
        files={"file": ("legacy_copy.pdf", pdf_bytes, "application/pdf")},
    )

    assert second.status_code == 409
    assert second.json() == {"detail": document_service.DUPLICATE_PDF_MESSAGE}
    assert len(saved_files(upload_directory)) == 1
    stored = database.get_document(document_id)
    assert stored is not None
    assert stored["file_hash"] == hashlib.sha256(pdf_bytes).hexdigest()
