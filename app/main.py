"""FastAPI application entry point.

Stages 1-8 provide the health check, PDF upload/extraction, document indexing,
document listing/update/delete, basic RAG question answering, exact and
semantic caching, context-aware validation and invalidation of cached answers
when their source chunks change, and an evaluation harness for comparing cache
variants.
"""

from fastapi import FastAPI

from app.routes import documents, questions

app = FastAPI(
    title="Context-Aware Semantic Caching for RAG Applications",
    description=(
        "A document question-answering API that reuses valid cached answers "
        "and invalidates answers when their source chunks change."
    ),
    version="0.8.0",
)

# Attach the document and question routes to the application.
app.include_router(documents.router)
app.include_router(questions.router)


@app.get("/health", tags=["System"], summary="Check whether the API is running")
def health_check() -> dict[str, str]:
    """Return a simple status so clients can verify that the server is up."""
    return {"status": "ok"}
