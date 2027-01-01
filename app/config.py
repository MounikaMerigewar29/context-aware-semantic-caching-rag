"""Shared paths and settings loaded from the local ``.env`` file.

The storage paths and embedding model still match the names in ``.env.example``
as fixed constants in their own modules. Gemini settings (Stage 4), the
semantic-cache threshold (Stage 6), and the evaluation cache mode (Stage 8) are
read from ``.env``.
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# __file__ is C:\MP2\app\config.py.
# parents[0] is app and parents[1] is the project root (C:\MP2).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = PROJECT_ROOT / "data"

# Load the local .env file when it exists. Variables already set in the real
# environment take priority, and .env is ignored by Git.
load_dotenv(PROJECT_ROOT / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip()

DEFAULT_SEMANTIC_CACHE_THRESHOLD = 0.85


def _read_semantic_cache_threshold() -> float:
    """Read a cosine threshold between 0 and 1, falling back to 0.85."""
    raw_value = os.getenv("SEMANTIC_CACHE_THRESHOLD", "").strip()
    if not raw_value:
        return DEFAULT_SEMANTIC_CACHE_THRESHOLD

    try:
        value = float(raw_value)
    except ValueError:
        logger.warning(
            "SEMANTIC_CACHE_THRESHOLD=%r is not a number; using %.2f",
            raw_value,
            DEFAULT_SEMANTIC_CACHE_THRESHOLD,
        )
        return DEFAULT_SEMANTIC_CACHE_THRESHOLD

    if not 0.0 <= value <= 1.0:
        logger.warning(
            "SEMANTIC_CACHE_THRESHOLD=%r must be between 0 and 1; using %.2f",
            raw_value,
            DEFAULT_SEMANTIC_CACHE_THRESHOLD,
        )
        return DEFAULT_SEMANTIC_CACHE_THRESHOLD

    return value


SEMANTIC_CACHE_THRESHOLD = _read_semantic_cache_threshold()

DEFAULT_CACHE_MODE = "context_aware"
CACHE_MODES = ("off", "exact", "semantic", "context_aware")


def _read_cache_mode() -> str:
    """Read the cache variant used by the app or the evaluation harness."""
    raw_value = os.getenv("CACHE_MODE", "").strip().lower()
    if not raw_value:
        return DEFAULT_CACHE_MODE
    if raw_value not in CACHE_MODES:
        logger.warning(
            "CACHE_MODE=%r is not supported; using %s",
            raw_value,
            DEFAULT_CACHE_MODE,
        )
        return DEFAULT_CACHE_MODE
    return raw_value


CACHE_MODE = _read_cache_mode()
