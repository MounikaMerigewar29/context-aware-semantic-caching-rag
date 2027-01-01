"""PDF validation, storage, text extraction, and indexing.

This module contains the PDF-processing logic. Receiving the multipart upload
and converting errors into HTTP responses stays in ``app/routes/documents.py``.
After a valid PDF is saved, its text is handed to the indexing service, which
chunks and embeds it and stores it in SQLite and FAISS.
"""

import hashlib
import logging
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from pypdf import PdfReader
from pypdf.errors import FileNotDecryptedError

from app import database
from app.services.indexing_service import (
    IndexingError,
    index_document,
    remove_chunks_from_index,
    update_document as update_indexed_document,
)

logger = logging.getLogger(__name__)

# __file__ is C:\MP2\app\services\document_service.py.
# parents[0] is services, parents[1] is app, and parents[2] is the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIRECTORY = PROJECT_ROOT / "data" / "uploads"

MAX_UPLOAD_SIZE_MB = 10
MAX_UPLOAD_SIZE_BYTES = MAX_UPLOAD_SIZE_MB * 1024 * 1024
TEXT_PREVIEW_LENGTH = 300

PDF_SIGNATURE = b"%PDF-"

# Some clients send "application/octet-stream" for any binary file. In that
# case, the .pdf extension and the actual PDF bytes are still checked.
ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
}

PASSWORD_PROTECTED_MESSAGE = (
    "Password-protected PDFs are not supported. Please upload an unlocked PDF."
)
CORRUPTED_PDF_MESSAGE = "The PDF is corrupted or its text could not be extracted."
DUPLICATE_PDF_MESSAGE = (
    "This PDF has already been uploaded. Duplicate documents are not allowed."
)


class DocumentProcessingError(Exception):
    """A document problem with an HTTP status code and a client-safe message."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _get_display_filename(original_filename: str | None) -> str:
    """Return a filename for display only, without any folder components.

    The original filename is never used to build a storage path. This cleanup
    only prevents a client-supplied path such as ``../../notes.pdf`` from being
    echoed back or treated as a path in later code.
    """
    if not original_filename:
        return "uploaded.pdf"

    # Treat both slash styles as separators, even if the server runs on another OS.
    normalized_name = original_filename.replace("\\", "/").strip()
    filename = normalized_name.rsplit("/", 1)[-1].strip()
    return filename or "uploaded.pdf"


def extract_pdf_pages(pdf_bytes: bytes) -> list[str]:
    """Extract the text of every page in order.

    Each list item is one page's text; pages without extractable text become
    empty strings. Raises DocumentProcessingError for encrypted or corrupt PDFs.
    """
    try:
        reader = PdfReader(BytesIO(pdf_bytes))
    except FileNotDecryptedError as exc:
        raise DocumentProcessingError(400, PASSWORD_PROTECTED_MESSAGE) from exc
    except Exception as exc:
        # pypdf can raise several low-level error types for malformed files.
        # Any failure while opening the PDF means the file cannot be processed.
        raise DocumentProcessingError(400, CORRUPTED_PDF_MESSAGE) from exc

    # Check encryption before reading pages. Accessing pages in an encrypted
    # PDF without decrypting it first raises an error in pypdf.
    if reader.is_encrypted:
        raise DocumentProcessingError(400, PASSWORD_PROTECTED_MESSAGE)

    try:
        page_texts = []
        for page in reader.pages:
            # extract_text() returns None for a page with no extractable text.
            page_texts.append(page.extract_text() or "")
    except Exception as exc:
        raise DocumentProcessingError(400, CORRUPTED_PDF_MESSAGE) from exc

    return page_texts


def _summarize_pages(page_texts: list[str]) -> tuple[int, int, str]:
    """Return (page count, extracted character count, short preview)."""
    page_count = len(page_texts)

    # Count the characters extracted from each page. Synthetic separators added
    # below for the preview are not counted as extracted characters.
    character_count = sum(len(text) for text in page_texts)

    # The preview collapses whitespace so it is short and easy to read.
    combined_text = "\n".join(page_texts)
    preview = " ".join(combined_text.split())[:TEXT_PREVIEW_LENGTH]

    return page_count, character_count, preview


def _backfill_missing_document_hashes() -> None:
    """Record hashes for documents uploaded before duplicate checks existed."""
    try:
        missing_documents = database.list_documents_without_file_hash()
    except Exception:
        logger.exception("Could not list documents without a file hash")
        return

    for document in missing_documents:
        stored_path = UPLOAD_DIRECTORY / document["stored_filename"]
        if not stored_path.is_file():
            continue

        try:
            file_hash = hashlib.sha256(stored_path.read_bytes()).hexdigest()
            database.set_document_file_hash(document["document_id"], file_hash)
        except Exception:
            logger.exception(
                "Could not backfill file hash for document %s",
                document["document_id"],
            )


def _save_pdf(document_id: str, pdf_bytes: bytes) -> None:
    """Write a PDF to data/uploads using only the generated document ID."""
    destination = UPLOAD_DIRECTORY / f"{document_id}.pdf"
    file_created = False

    try:
        UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)

        # "xb" creates a new file and fails if it already exists, so an
        # existing upload can never be overwritten by mistake.
        with destination.open("xb") as output_file:
            file_created = True
            output_file.write(pdf_bytes)
    except OSError as exc:
        # Remove a partially written file, but only if this call created it.
        if file_created:
            try:
                destination.unlink(missing_ok=True)
            except OSError:
                pass
        raise DocumentProcessingError(
            500,
            "The PDF could not be saved on the server. Please try again.",
        ) from exc


def _prepare_pdf(
    pdf_bytes: bytes,
    original_filename: str | None,
    content_type: str | None,
    exclude_document_id: str | None = None,
) -> tuple[str, str, list[str], int, int, str]:
    """Validate, de-duplicate, and extract a PDF before it is saved."""
    display_filename = _get_display_filename(original_filename)

    # 1. Check the filename extension.
    if Path(display_filename).suffix.lower() != ".pdf":
        raise DocumentProcessingError(415, "Only PDF files (.pdf) are accepted.")

    # 2. Check the media type declared by the client. A missing type is allowed
    #    because the PDF signature check below is the reliable test.
    media_type = (content_type or "").split(";", 1)[0].strip().lower()
    if media_type and media_type not in ALLOWED_CONTENT_TYPES:
        raise DocumentProcessingError(
            415,
            "Unsupported file type. Please upload a PDF file.",
        )

    # 3. Reject an empty file.
    if not pdf_bytes:
        raise DocumentProcessingError(400, "The uploaded file is empty.")

    # 4. Enforce the size limit here as well as while the route reads the upload.
    #    This keeps the service safe if it is called from somewhere else later.
    if len(pdf_bytes) > MAX_UPLOAD_SIZE_BYTES:
        raise DocumentProcessingError(
            413,
            f"The uploaded PDF is too large. The maximum allowed size is {MAX_UPLOAD_SIZE_MB} MB.",
        )

    # 5. Check the file signature ("magic bytes"), not just the file extension.
    if not pdf_bytes.startswith(PDF_SIGNATURE):
        raise DocumentProcessingError(400, "The uploaded file is not a valid PDF.")

    # 6. Reject a PDF whose exact bytes were already uploaded and indexed.
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()
    try:
        existing_document = None
        # Do not create the database just to check for duplicates on the very
        # first upload; it is created later when the document is indexed.
        if database.DATABASE_PATH.exists():
            _backfill_missing_document_hashes()
            existing_document = database.get_document_by_file_hash(
                file_hash,
                exclude_document_id=exclude_document_id,
            )
    except Exception as exc:
        logger.exception("Duplicate document check failed")
        raise DocumentProcessingError(
            500,
            "The PDF could not be checked for duplicates. Please try again.",
        ) from exc

    if existing_document is not None:
        raise DocumentProcessingError(409, DUPLICATE_PDF_MESSAGE)

    # 7. Read every page and build the small summary returned to the client.
    page_texts = extract_pdf_pages(pdf_bytes)
    page_count, character_count, preview = _summarize_pages(page_texts)

    return (
        display_filename,
        file_hash,
        page_texts,
        page_count,
        character_count,
        preview,
    )


def _delete_stored_file(stored_filename: str) -> None:
    """Delete one previously stored PDF, ignoring file-system errors."""
    if not stored_filename or Path(stored_filename).name != stored_filename:
        logger.error("Refusing to delete an unsafe stored filename: %r", stored_filename)
        return
    path = UPLOAD_DIRECTORY / stored_filename
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not delete stored PDF %s", stored_filename)


def save_and_extract_pdf(
    pdf_bytes: bytes,
    original_filename: str | None,
    content_type: str | None,
) -> dict[str, str | int]:
    """Validate a PDF, store it under a new UUID, and index its text.

    Validation and text extraction happen before saving, so an invalid,
    corrupted, or password-protected file is not left in data/uploads.
    If chunking or embedding the text for search fails afterwards, the saved
    file is removed again so a failed upload leaves nothing behind.
    """
    (
        display_filename,
        file_hash,
        page_texts,
        page_count,
        character_count,
        preview,
    ) = _prepare_pdf(pdf_bytes, original_filename, content_type)

    # Save the file under a server-generated ID, never the original filename.
    document_id = str(uuid4())
    stored_filename = f"{document_id}.pdf"
    _save_pdf(document_id, pdf_bytes)

    # Chunk, embed, and store the text in SQLite and FAISS.
    try:
        index_document(
            document_id=document_id,
            original_filename=display_filename,
            stored_filename=stored_filename,
            page_count=page_count,
            character_count=character_count,
            page_texts=page_texts,
            file_hash=file_hash,
        )
    except IndexingError as exc:
        logger.exception("Indexing failed for document %s", document_id)
        # Indexing failed, so remove the PDF that was just saved. The indexing
        # service has already rolled back any partial database changes.
        try:
            (UPLOAD_DIRECTORY / stored_filename).unlink(missing_ok=True)
        except OSError:
            logger.exception("Could not remove %s after indexing failed", stored_filename)
        raise DocumentProcessingError(
            500,
            "The PDF could not be indexed for search. Please try again.",
        ) from exc

    return {
        "document_id": document_id,
        "original_filename": display_filename,
        "page_count": page_count,
        "extracted_character_count": character_count,
        "extracted_text_preview": preview,
    }


def list_stored_documents() -> list[dict[str, str | int]]:
    """Return all uploaded documents with their current chunk counts."""
    try:
        return database.list_documents()
    except Exception as exc:
        logger.exception("Listing documents failed")
        raise DocumentProcessingError(
            500,
            "The uploaded documents could not be listed. Please try again.",
        ) from exc


def update_pdf(
    document_id: str,
    pdf_bytes: bytes,
    original_filename: str | None,
    content_type: str | None,
) -> dict[str, str | int]:
    """Validate and replace an existing document's PDF and indexed chunks."""
    try:
        existing_document = database.get_document(document_id)
    except Exception as exc:
        logger.exception("Reading document %s failed", document_id)
        raise DocumentProcessingError(
            500,
            "The document could not be read. Please try again.",
        ) from exc
    if existing_document is None:
        raise DocumentProcessingError(404, "Document not found.")

    (
        display_filename,
        file_hash,
        page_texts,
        page_count,
        character_count,
        preview,
    ) = _prepare_pdf(
        pdf_bytes,
        original_filename,
        content_type,
        exclude_document_id=document_id,
    )

    # Keep the old file untouched until the new content has been indexed.
    new_storage_id = str(uuid4())
    new_stored_filename = f"{new_storage_id}.pdf"
    _save_pdf(new_storage_id, pdf_bytes)

    try:
        stats = update_indexed_document(
            document_id=document_id,
            original_filename=display_filename,
            stored_filename=new_stored_filename,
            page_count=page_count,
            character_count=character_count,
            page_texts=page_texts,
            file_hash=file_hash,
        )
    except IndexingError as exc:
        logger.exception("Updating indexed document %s failed", document_id)
        _delete_stored_file(new_stored_filename)
        raise DocumentProcessingError(
            500,
            "The PDF could not be indexed for search. Please try again.",
        ) from exc

    old_stored_filename = str(existing_document["stored_filename"])
    if old_stored_filename != new_stored_filename:
        _delete_stored_file(old_stored_filename)

    return {
        "document_id": document_id,
        "original_filename": display_filename,
        "page_count": page_count,
        "extracted_character_count": character_count,
        "extracted_text_preview": preview,
        "chunk_count": stats["chunk_count"],
        "reused_chunk_count": stats["reused_chunk_count"],
        "replaced_chunk_count": stats["replaced_chunk_count"],
        "invalidated_cache_entries": stats["invalidated_cache_entries"],
    }


def delete_pdf(document_id: str) -> dict[str, str | int | bool]:
    """Delete a document, its indexed chunks, its file, and affected cache entries."""
    try:
        existing_document = database.get_document(document_id)
    except Exception as exc:
        logger.exception("Reading document %s failed", document_id)
        raise DocumentProcessingError(
            500,
            "The document could not be read. Please try again.",
        ) from exc
    if existing_document is None:
        raise DocumentProcessingError(404, "Document not found.")

    try:
        chunks = database.get_document_chunks(document_id)
    except Exception as exc:
        logger.exception("Reading chunks for document %s failed", document_id)
        raise DocumentProcessingError(
            500,
            "The document could not be deleted. Please try again.",
        ) from exc
    chunk_ids = [int(chunk["chunk_id"]) for chunk in chunks]

    try:
        invalidated_count = database.delete_document(document_id)
    except Exception as exc:
        logger.exception("Deleting document %s failed", document_id)
        raise DocumentProcessingError(
            500,
            "The document could not be deleted. Please try again.",
        ) from exc

    # The database rows are gone, so leftover FAISS vectors are ignored by
    # search. Removing them is best-effort cleanup.
    try:
        remove_chunks_from_index(chunk_ids)
    except IndexingError:
        logger.exception("Could not remove document %s vectors from FAISS", document_id)

    _delete_stored_file(str(existing_document["stored_filename"]))

    return {
        "document_id": document_id,
        "original_filename": str(existing_document["original_filename"]),
        "deleted": True,
        "invalidated_cache_entries": invalidated_count,
    }
