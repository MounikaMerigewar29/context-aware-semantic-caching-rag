"""HTTP route for question answering with context-aware semantic caching."""

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from app.services import rag

router = APIRouter(prefix="/questions", tags=["Questions"])


class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=rag.DEFAULT_TOP_K, ge=1, le=rag.MAX_TOP_K)

    @field_validator("question")
    @classmethod
    def strip_and_validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must not be blank")
        return cleaned


class SourceReference(BaseModel):
    source_number: int
    document_id: str
    original_filename: str
    page_number: int
    chunk_index: int
    similarity_score: float


class TokenUsage(BaseModel):
    input_tokens: int | None
    output_tokens: int | None
    total_tokens: int | None


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceReference]
    model: str | None
    usage: TokenUsage | None
    cache_hit: bool
    cache_hit_type: Literal["exact", "semantic"] | None = None
    cache_similarity: float | None = None


@router.post(
    "/ask",
    response_model=AskResponse,
    summary="Ask a question about the uploaded documents",
)
def ask_question(request: QuestionRequest) -> AskResponse:
    """Retrieve relevant chunks, ask Gemini, and return sources."""
    try:
        result = rag.answer_question(request.question, top_k=request.top_k)
    except rag.RagError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return AskResponse(**result)
