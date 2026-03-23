"""Integration tests for FastAPI endpoints."""
import uuid
from unittest.mock import patch

import pytest

from src.storage.models import DatasetRecord, EvalResult, EvalRun


class TestHealthEndpoint:
    def test_health_ok(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


class TestDatasetGeneratorEndpoint:
    def test_generate_dataset_returns_202(self, client):
        with patch("src.tasks.dataset_tasks.generate_dataset_task.delay") as mock_task:
            mock_task.return_value.id = "task-123"
            resp = client.post(
                "/api/v1/generate-dataset",
                json={
                    "doc_path": "/tmp/docs",
                    "num_questions": 10,
                },
            )
        assert resp.status_code == 202
        data = resp.json()
        assert "run_id" in data
        assert data["task_id"] == "task-123"

    def test_generate_dataset_status(self, client):
        with patch("src.tasks.dataset_tasks.generate_dataset_task.AsyncResult") as mock_ar:
            mock_result = mock_ar.return_value
            mock_result.state = "PENDING"
            mock_result.successful.return_value = False
            mock_result.failed.return_value = False
            resp = client.get("/api/v1/generate-dataset/task-abc/status")
        assert resp.status_code == 200


class TestEvaluationEndpoint:
    def test_evaluate_queues_task(self, client, sample_eval_run, db_session):
        run, _ = sample_eval_run

        with patch("src.tasks.evaluation_tasks.run_evaluation_task.delay") as mock_task:
            mock_task.return_value.id = "eval-task-1"
            resp = client.post(
                "/api/v1/evaluate",
                json={"run_id": run.id},
            )
        assert resp.status_code == 202
        assert resp.json()["run_id"] == run.id

    def test_evaluate_returns_404_for_missing_run(self, client):
        with patch("src.tasks.evaluation_tasks.run_evaluation_task.delay"):
            resp = client.post(
                "/api/v1/evaluate",
                json={"run_id": "nonexistent-run-id"},
            )
        assert resp.status_code == 404

    def test_evaluate_summary(self, client, sample_eval_run, db_session):
        run, records = sample_eval_run
        # Add eval results
        for rec in records:
            res = EvalResult(
                id=str(uuid.uuid4()),
                run_id=run.id,
                dataset_record_id=rec.id,
                question=rec.question,
                retrieved_chunk_ids=["chunk_0"],
                answer="Test answer.",
                precision_at_k=0.8,
                faithfulness_score=0.75,
                relevance_score=0.82,
            )
            db_session.add(res)
        db_session.flush()

        resp = client.get(f"/api/v1/evaluate/{run.id}/summary")
        assert resp.status_code == 200
        data = resp.json()
        assert data["run_id"] == run.id
        assert data["num_evaluated"] == len(records)


class TestInlineEvaluation:
    def test_inline_eval_returns_metric_scores(self, client):
        sample = {
            "question": "What is Python?",
            "ground_truth_answer": "A programming language.",
            "source_chunk_ids": ["chunk_0"],
            "retrieved_chunk_ids": ["chunk_0"],
            "generated_answer": "Python is a programming language.",
            "context": "Python is a high-level programming language.",
        }

        with patch("src.evaluation.llm_judge.judge_faithfulness") as mock_faith, \
             patch("src.evaluation.llm_judge.judge_relevance") as mock_rel:
            from src.evaluation.llm_judge import JudgeScore
            mock_faith.return_value = JudgeScore(score=0.9, reasoning="Grounded")
            mock_rel.return_value = JudgeScore(score=0.85, reasoning="Relevant")

            resp = client.post(
                "/api/v1/evaluate/inline",
                json={"samples": [sample]},
            )

        assert resp.status_code == 200
        data = resp.json()
        assert "precision_at_k" in data
        assert "faithfulness" in data
        assert "answer_relevance" in data


class TestFailureAnalyzerEndpoint:
    def test_analyze_returns_report(self, client, sample_eval_run, db_session):
        run, records = sample_eval_run
        # Add some eval results with failures
        for rec in records[:3]:
            res = EvalResult(
                id=str(uuid.uuid4()),
                run_id=run.id,
                dataset_record_id=rec.id,
                question=rec.question,
                retrieved_chunk_ids=[],
                answer="answer",
                precision_at_k=0.1,   # Retrieval failure
                faithfulness_score=0.8,
                relevance_score=0.8,
            )
            db_session.add(res)
        db_session.flush()

        resp = client.get(f"/api/v1/analyze/{run.id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["run_id"] == run.id
        assert "clusters" in data


class TestOptimizerEndpoint:
    def test_optimize_returns_suggestions(self, client, sample_eval_run, db_session):
        run, _ = sample_eval_run
        run.failure_summary = {
            "clusters": [
                {
                    "cluster_type": "retrieval_failure",
                    "frequency": 3,
                    "frequency_pct": 60.0,
                    "affected_query_ids": ["x", "y", "z"],
                    "metric_evidence": {},
                }
            ]
        }
        db_session.flush()

        resp = client.post("/api/v1/optimize", json={"run_id": run.id})
        assert resp.status_code == 200
        data = resp.json()
        assert data["run_id"] == run.id
        assert len(data["suggestions"]) > 0

    def test_optimize_404_missing_run(self, client):
        resp = client.post("/api/v1/optimize", json={"run_id": "missing-id"})
        assert resp.status_code == 404


class TestReportEndpoint:
    def test_report_returns_structure(self, client):
        resp = client.get("/api/v1/report")
        assert resp.status_code == 200
        data = resp.json()
        assert "total_runs" in data
        assert "runs" in data
        assert "metric_trends" in data
        assert "failure_distribution" in data
        assert "top_recommendations" in data
