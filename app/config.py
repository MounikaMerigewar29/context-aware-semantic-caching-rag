"""Shared filesystem locations used by the application.

The values are fixed constants for the current stage. They match the names in
``.env.example``; loading a local ``.env`` file is left for a later stage.
"""

from pathlib import Path

# __file__ is C:\MP2\app\config.py.
# parents[0] is app and parents[1] is the project root (C:\MP2).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = PROJECT_ROOT / "data"
