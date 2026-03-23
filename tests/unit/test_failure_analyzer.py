"""Unit tests for the Failure Analyzer service."""
import uuid
from unittest.mock import MagicMock

import pytest

from src.core.constants import (
    FAILURE_CHUNKING,
    FAILURE_HALLUCINATION,
    FAILURE_RANKING,
    FAILURE_RETRIEVAL,
)
from src.failure_analyzer.service import FailureAnalyzerService
from src.storage.models import EvalResult, EvalRun


def _make_result(
    run_id: str,
    precision: float = 0.8,
    faith: float = 0.8,
    relevance: float = 0.8,
) -> EvalResult:
    r = EvalResult(
        id=str(uuid.uuid4()),
        run_id=run_id,
        dataset_record_id=str(uuid.uuid4()),
        question="test?",
        retrieved_chunk_ids=[],
        answer="answer",
        precision_at_k=precision,
        faithfulness_score=faith,
        relevance_score=relevance,
    )
    return r


def _mock_db(run: EvalRun, results: list[EvalResult]) -> MagicMock:
    db = MagicMock()
    db.get.return_value = run
    db.query.return_value.filter.return_value.all.return_value = results
    return db


class TestFailureAnalyzerService:
    def test_detects_retrieval_failure(self):
        run_id = str(uuid.uuid4())
        run = EvalRun(id=run_id, status="completed")
        results = [_make_result(run_id, precision=0.20) for _ in range(5)]
        db = _mock_db(run, results)

        service = FailureAnalyzerService(db)
        report = service.analyze_run(run_id)

        cluster_types = [c.cluster_type for c in report.clusters]
        assert FAILURE_RETRIEVAL in cluster_types

    def test_detects_hallucination(self):
        run_id = str(uuid.uuid4())
        run = EvalRun(id=run_id, status="completed")
        # Retrieval ok, faithfulness low, relevance high → hallucination
        results = [_make_result(run_id, precision=0.8, faith=0.30, relevance=0.90) for _ in range(5)]
        db = _mock_db(run, results)

        service = FailureAnalyzerService(db)
        report = service.analyze_run(run_id)

        cluster_types = [c.cluster_type for c in report.clusters]
        assert FAILURE_HALLUCINATION in cluster_types

    def test_detects_ranking_issue(self):
        run_id = str(uuid.uuid4())
        run = EvalRun(id=run_id, status="completed")
        # Good precision, low faithfulness → ranking
        results = [_make_result(run_id, precision=0.7, faith=0.35, relevance=0.5) for _ in range(5)]
        db = _mock_db(run, results)

        service = FailureAnalyzerService(db)
        report = service.analyze_run(run_id)

        cluster_types = [c.cluster_type for c in report.clusters]
        assert FAILURE_RANKING in cluster_types or FAILURE_HALLUCINATION in cluster_types

    def test_no_failures_for_good_results(self):
        run_id = str(uuid.uuid4())
        run = EvalRun(id=run_id, status="completed")
        results = [_make_result(run_id, precision=0.90, faith=0.85, relevance=0.88) for _ in range(5)]
        db = _mock_db(run, results)

        service = FailureAnalyzerService(db)
        report = service.analyze_run(run_id)

        assert len(report.clusters) == 0
        assert report.dominant_failure is None

    def test_dominant_failure_is_most_frequent(self):
        run_id = str(uuid.uuid4())
        run = EvalRun(id=run_id, status="completed")
        # 4 retrieval failures, 1 hallucination
        results = [_make_result(run_id, precision=0.10) for _ in range(4)] + [
            _make_result(run_id, precision=0.8, faith=0.30, relevance=0.95)
        ]
        db = _mock_db(run, results)

        service = FailureAnalyzerService(db)
        report = service.analyze_run(run_id)

        assert report.dominant_failure == FAILURE_RETRIEVAL

    def test_run_not_found_raises(self):
        db = MagicMock()
        db.get.return_value = None

        service = FailureAnalyzerService(db)
        from src.core.exceptions import RecordNotFoundError
        with pytest.raises(RecordNotFoundError):
            service.analyze_run("nonexistent-id")
