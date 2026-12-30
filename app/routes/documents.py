"""HTTP routes for PDF document uploads."""

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from pydantic import BaseModel

from app.services.document_service import (
    MAX_UPLOAD_SIZE_BYTES,
    MAX_UPLOAD_SIZE_MB,
    DocumentProcessingError,
    save_and_extract_pdf,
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
