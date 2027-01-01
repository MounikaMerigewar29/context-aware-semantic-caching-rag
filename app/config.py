"""Shared paths and Gemini settings loaded from the local ``.env`` file.

The storage paths and embedding model still match the names in ``.env.example``
as fixed constants in their own modules. Stage 4 reads the Gemini settings from
``.env`` so the API key stays out of the source code and out of Git.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# __file__ is C:\MP2\app\config.py.
# parents[0] is app and parents[1] is the project root (C:\MP2).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = PROJECT_ROOT / "data"

# Load the local .env file when it exists. Variables already set in the real
# environment take priority, and .env is ignored by Git.
load_dotenv(PROJECT_ROOT / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "").strip()
