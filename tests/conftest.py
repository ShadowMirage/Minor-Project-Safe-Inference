import pytest
from app.database import init_db
from app.models.model_loader import load_model

@pytest.fixture(scope="session", autouse=True)
def setup_application():
    """Automatically initialize the SQLite schema and load the ML model before any tests run."""
    init_db()
    load_model()
