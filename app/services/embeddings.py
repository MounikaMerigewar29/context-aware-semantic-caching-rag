"""Sentence Transformer embeddings for document chunks and search queries."""

from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    # Imported only for type checkers. The real import happens inside
    # get_embedding_model() so the application starts quickly.
    from sentence_transformers import SentenceTransformer

# The same small model handles chunks (during upload) and queries (during
# search), so both are mapped into the same 384-dimensional vector space.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedding_model() -> "SentenceTransformer":
    """Load the embedding model once and reuse it for later calls."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Return one L2-normalized embedding per text as a float32 array.

    Because vectors have unit length, the inner product of two vectors is
    their cosine similarity. That lets FAISS compare them with a plain
    inner-product index.
    """
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    model = get_embedding_model()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


def embed_query(query: str) -> np.ndarray:
    """Embed a single search query into a 1-D vector."""
    return embed_texts([query])[0]
