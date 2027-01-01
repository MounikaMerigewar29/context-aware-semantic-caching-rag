"""FastAPI application entry point.

Stages 1-6 provide the health check, PDF upload/extraction, document indexing,
basic RAG question answering, an exact-match answer cache, and a conventional
semantic cache based on question similarity. Context-aware invalidation will be
added in a later stage.
"""

from fastapi import FastAPI

from app.routes import documents, questions

app = FastAPI(
    title="Context-Aware Semantic Caching for RAG Applications",
    description=(
        "A document question-answering API that will reuse valid cached "
        "answers and invalidate answers when their source chunks change."
    ),
    version="0.6.0",
)

# Attach the document routes (POST /documents/upload) and question route
# (POST /questions/ask) to the application.
app.include_router(documents.router)
app.include_router(questions.router)


@app.get("/health", tags=["System"], summary="Check whether the API is running")
def health_check() -> dict[str, str]:
    """Return a simple status so clients can verify that the server is up."""
    return {"status": "ok"}
