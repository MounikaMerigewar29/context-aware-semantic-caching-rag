"""Tests for Stage 2: PDF upload, validation, storage, and text extraction."""

from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader, PdfWriter

from app.main import app
from app.services import document_service


def _escape_pdf_text(text: str) -> str:
    """Escape characters that have special meaning inside a PDF string."""
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_pdf(pages: list[str], password: str | None = None) -> bytes:
    """Build a small real PDF with text on each page, optionally encrypted.

    The PDF is assembled directly in tests so the project does not need an
    extra PDF-generation library just for testing.
    """
    objects: list[bytes] = []

    # Object 1: document catalog, object 2: page tree, object 3: Helvetica font.
    page_object_numbers = [4 + 2 * index for index in range(len(pages))]
    kids = " ".join(f"{number} 0 R" for number in page_object_numbers)
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode()
    )
    objects.append(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    )

    # Every page has a page object and a content-stream object.
    for index, text in enumerate(pages):
        content_object_number = 5 + 2 * index

        commands = ["BT", "/F1 12 Tf", "72 720 Td", "14 TL"]
        for line in text.split("\n"):
            commands.append(f"({_escape_pdf_text(line)}) Tj")
            commands.append("T*")
        commands.append("ET")

        stream = "\n".join(commands).encode("latin-1")
        objects.append(
            (
                "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 3 0 R >> >> "
                f"/Contents {content_object_number} 0 R >>"
            ).encode()
        )
        objects.append(
            b"<< /Length "
            + str(len(stream)).encode()
            + b" >>\nstream\n"
            + stream
            + b"\nendstream"
        )

    pdf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]

    for object_number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{object_number} 0 obj\n".encode())
        pdf.extend(body + b"\n")
        pdf.extend(b"endobj\n")

    xref_position = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode())
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode())

    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_position}\n%%EOF\n"
    )
    pdf.extend(trailer.encode())

    raw_pdf = bytes(pdf)

    if password is not None:
        writer = PdfWriter(clone_from=BytesIO(raw_pdf))
        writer.encrypt(user_password=password, owner_password=password)
        encrypted = BytesIO()
        writer.write(encrypted)
        return encrypted.getvalue()

    return raw_pdf


def saved_files(upload_directory):
    """Return files in the upload directory, or an empty list if it is absent."""
    if not upload_directory.exists():
        return []
    return list(upload_directory.iterdir())


@pytest.fixture
def upload_directory(tmp_path, monkeypatch):
    """Redirect uploads to a temporary directory so tests leave no files behind."""
    directory = tmp_path / "uploads"
    monkeypatch.setattr(document_service, "UPLOAD_DIRECTORY", directory)
    return directory


@pytest.fixture
def client(upload_directory):
    """Create a test client that calls the FastAPI app without a network server."""
    with TestClient(app) as test_client:
        yield test_client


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
