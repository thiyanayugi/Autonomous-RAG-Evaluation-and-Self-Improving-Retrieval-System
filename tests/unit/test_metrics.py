"""Unit tests for evaluation metrics."""
import pytest

from src.evaluation.metrics.precision import RetrievalPrecisionK


class TestRetrievalPrecisionK:
    def test_perfect_precision(self):
        metric = RetrievalPrecisionK()
        result = metric.compute(
            retrieved_chunk_ids=["a", "b", "c"],
            source_chunk_ids=["a", "b", "c"],
        )
        assert result.score == 1.0
        assert result.name == "retrieval_precision_at_k"

    def test_zero_precision(self):
        metric = RetrievalPrecisionK()
        result = metric.compute(
            retrieved_chunk_ids=["x", "y", "z"],
            source_chunk_ids=["a", "b", "c"],
        )
        assert result.score == 0.0

    def test_partial_precision(self):
        metric = RetrievalPrecisionK()
        result = metric.compute(
            retrieved_chunk_ids=["a", "x", "y"],   # 1 of 3 relevant
            source_chunk_ids=["a", "b", "c"],
        )
        assert abs(result.score - 1 / 3) < 1e-9

    def test_precision_with_k_override(self):
        metric = RetrievalPrecisionK(k=2)
        result = metric.compute(
            retrieved_chunk_ids=["a", "x", "b"],   # top-2: ["a","x"] → 1 hit
            source_chunk_ids=["a", "b"],
        )
        assert result.score == 0.5

    def test_empty_retrieved(self):
        metric = RetrievalPrecisionK()
        result = metric.compute(
            retrieved_chunk_ids=[],
            source_chunk_ids=["a"],
        )
        assert result.score == 0.0

    def test_details_populated(self):
        metric = RetrievalPrecisionK()
        result = metric.compute(
            retrieved_chunk_ids=["a", "b"],
            source_chunk_ids=["a"],
        )
        assert result.details is not None
        assert result.details["hits"] == 1
        assert result.details["k"] == 2

    def test_order_matters(self):
        """Top-k is applied to the ORDER of retrieved chunks."""
        metric = RetrievalPrecisionK(k=1)
        result_good = metric.compute(
            retrieved_chunk_ids=["a", "b"],   # top-1 = "a" (relevant)
            source_chunk_ids=["a"],
        )
        result_bad = metric.compute(
            retrieved_chunk_ids=["x", "a"],   # top-1 = "x" (irrelevant)
            source_chunk_ids=["a"],
        )
        assert result_good.score == 1.0
        assert result_bad.score == 0.0
