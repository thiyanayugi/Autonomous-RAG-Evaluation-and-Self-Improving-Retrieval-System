"""Shared pytest fixtures."""
import os
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

# Use in-memory SQLite for tests
TEST_DB_URL = "sqlite:///:memory:"

# Ensure env vars are set before importing app modules
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key-placeholder")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379/0")
os.environ.setdefault("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")
os.environ.setdefault("DATABASE_URL", TEST_DB_URL)


@pytest.fixture(scope="session")
def db_engine():
    from src.storage.database import Base
    engine = create_engine(TEST_DB_URL, connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def db_session(db_engine) -> Generator[Session, None, None]:
    connection = db_engine.connect()
    transaction = connection.begin()
    TestSession = sessionmaker(bind=connection)
    session = TestSession()
    yield session
    session.close()
    transaction.rollback()
    connection.close()


@pytest.fixture
def client(db_session):
    from src.main import app
    from src.storage.database import get_db

    app.dependency_overrides[get_db] = lambda: db_session
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def sample_eval_run(db_session):
    """Create a sample EvalRun with dataset records for tests."""
    import uuid
    from src.storage.models import DatasetRecord, EvalRun

    run = EvalRun(
        id=str(uuid.uuid4()),
        doc_path="/tmp/test_docs",
        status="completed",
        iteration=1,
        rag_config={"chunk_size": 512, "top_k": 5},
        avg_precision=0.62,
        avg_faithfulness=0.71,
        avg_relevance=0.68,
    )
    db_session.add(run)

    records = [
        DatasetRecord(
            id=str(uuid.uuid4()),
            run_id=run.id,
            question=f"What is test question {i}?",
            answer=f"Test answer {i}.",
            source_chunk_ids=[f"chunk_{i}", f"chunk_{i+1}"],
            query_type="simple",
        )
        for i in range(5)
    ]
    db_session.add_all(records)
    db_session.flush()
    return run, records
