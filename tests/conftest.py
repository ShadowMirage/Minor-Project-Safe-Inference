import pytest
import os
import tempfile

TEST_DB_DIR = tempfile.mkdtemp(prefix="safeinference-tests-")
os.environ["SAFEINFERENCE_DATABASE_PATH"] = os.path.join(TEST_DB_DIR, "runtime_test.db")

from app.database import init_db
from app.models.model_loader import load_model

@pytest.fixture(scope="session", autouse=True)
def setup_application():
    """Automatically initialize the SQLite schema and load the ML model before any tests run."""
    init_db()
    load_model()
