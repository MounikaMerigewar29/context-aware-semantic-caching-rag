"""HTTP routes for PDF document uploads, listing, updates, and deletion."""

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from pydantic import BaseModel

from app.services.document_service import (
    MAX_UPLOAD_SIZE_BYTES,
    MAX_UPLOAD_SIZE_MB,
    DocumentProcessingError,
    delete_pdf,
    list_stored_documents,
    save_and_extract_pdf,
    update_pdf,
)

router = APIRouter(prefix="/documents", tags=["Documents"])

READ_CHUNK_SIZE_BYTES = 1024 * 1024  # Read the upload 1 MB at a time.


class DocumentUploadResponse(BaseModel):
    """Summary returned after a PDF has been uploaded and processed."""

    document_id: str
    original_filename: str
    page_count: int
    extracted_character_count: int
    extracted_text_preview: str


class DocumentSummary(BaseModel):
    """Stored document metadata returned by GET /documents."""

    document_id: str
    original_filename: str
    page_count: int
    character_count: int
    uploaded_at: str
    chunk_count: int


class DocumentUpdateResponse(BaseModel):
    """Summary returned after replacing an existing document's PDF."""

    document_id: str
    original_filename: str
    page_count: int
    extracted_character_count: int
    extracted_text_preview: str
    chunk_count: int
    reused_chunk_count: int
    replaced_chunk_count: int
    invalidated_cache_entries: int


class DocumentDeleteResponse(BaseModel):
    """Summary returned after deleting a document."""

    document_id: str
    original_filename: str
    deleted: bool
    invalidated_cache_entries: int


async def _read_within_limit(upload: UploadFile) -> bytes:
    """Read an uploaded file in chunks and reject it if it exceeds the limit."""
    chunks: list[bytes] = []
    total_bytes = 0

    while True:
        chunk = await upload.read(READ_CHUNK_SIZE_BYTES)
        if not chunk:
            break

        total_bytes += len(chunk)
        if total_bytes > MAX_UPLOAD_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=(
                    "The uploaded PDF is too large. "
                    f"The maximum allowed size is {MAX_UPLOAD_SIZE_MB} MB."
                ),
            )
        chunks.append(chunk)

    return b"".join(chunks)


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload a PDF and extract its text summary",
)
async def upload_document(file: UploadFile = File(...)) -> DocumentUploadResponse:
    """Receive a PDF upload, delegate processing, and return a short summary."""
    try:
        # The route handles the upload stream; the service handles PDF logic.
        pdf_bytes = await _read_within_limit(file)
        result = save_and_extract_pdf(
            pdf_bytes=pdf_bytes,
            original_filename=file.filename,
            content_type=file.content_type,
        )
    except DocumentProcessingError as exc:
        # Turn a service-level problem into the matching HTTP error response.
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    finally:
        # Always release the temporary upload file, including on error.
        await file.close()

    return DocumentUploadResponse(**result)


@router.get(
    "",
    response_model=list[DocumentSummary],
    summary="List uploaded documents with chunk counts",
)
def list_documents() -> list[DocumentSummary]:
    """Return stored documents so their IDs can be used for update or delete."""
    try:
        documents = list_stored_documents()
    except DocumentProcessingError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return [DocumentSummary(**document) for document in documents]


@router.put(
    "/{document_id}",
    response_model=DocumentUpdateResponse,
    summary="Replace an existing PDF and re-index its changed chunks",
)
async def replace_document(
    document_id: str,
    file: UploadFile = File(...),
) -> DocumentUpdateResponse:
    """Replace a document's PDF, keeping unchanged chunks and valid caches."""
    try:
        pdf_bytes = await _read_within_limit(file)
        result = update_pdf(
            document_id=document_id,
            pdf_bytes=pdf_bytes,
            original_filename=file.filename,
            content_type=file.content_type,
        )
    except DocumentProcessingError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    finally:
        await file.close()

    return DocumentUpdateResponse(**result)


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete a PDF and invalidate cache entries that depend on it",
)
def delete_document(document_id: str) -> DocumentDeleteResponse:
    """Delete a document and only the cached answers that depend on its chunks."""
    try:
        result = delete_pdf(document_id)
    except DocumentProcessingError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return DocumentDeleteResponse(**result)
