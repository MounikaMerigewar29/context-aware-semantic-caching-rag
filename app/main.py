"""FastAPI application entry point.

Stage 2 provides the health check and PDF upload/text-extraction endpoints.
Retrieval, semantic caching, and invalidation will be added in later stages.
"""

from fastapi import FastAPI

from app.routes import documents

app = FastAPI(
    title="Context-Aware Semantic Caching for RAG Applications",
    description=(
        "A document question-answering API that will reuse valid cached "
        "answers and invalidate answers when their source chunks change."
    ),
    version="0.2.0",
)

# Attach the document routes (POST /documents/upload) to the application.
app.include_router(documents.router)


@app.get("/health", tags=["System"], summary="Check whether the API is running")
def health_check() -> dict[str, str]:
    """Return a simple status so clients can verify that the server is up."""
    return {"status": "ok"}
