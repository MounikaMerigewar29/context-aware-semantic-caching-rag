"""Shared pytest fixtures.

Every test gets its own temporary upload folder, SQLite database, and FAISS
index file. The real ``data/`` folder is never modified by the test suite.
"""

import pytest
from fastapi.testclient import TestClient

from app import database
from app.main import app
from app.services import document_service, vector_store


@pytest.fixture
def upload_directory(tmp_path):
    """Temporary replacement for data/uploads."""
    return tmp_path / "uploads"


@pytest.fixture
def database_path(tmp_path):
    """Temporary replacement for data/app.db."""
    return tmp_path / "app.db"


@pytest.fixture
def faiss_index_path(tmp_path):
    """Temporary replacement for data/faiss.index."""
    return tmp_path / "faiss.index"


@pytest.fixture(autouse=True)
def isolate_storage(upload_directory, database_path, faiss_index_path, monkeypatch):
    """Point all storage modules at this test's temporary directory."""
    monkeypatch.setattr(document_service, "UPLOAD_DIRECTORY", upload_directory)
    monkeypatch.setattr(database, "DATABASE_PATH", database_path)
    monkeypatch.setattr(vector_store, "FAISS_INDEX_PATH", faiss_index_path)


@pytest.fixture
def client(isolate_storage):
    """Create a test client that calls the FastAPI app without a network server."""
    with TestClient(app) as test_client:
        yield test_client
