"""Retrieval Precision@K metric — no LLM required."""
from __future__ import annotations

from src.evaluation.metrics.base import BaseMetric, MetricResult


class RetrievalPrecisionK(BaseMetric):
    """
    Precision@K: fraction of retrieved chunks that are relevant
    (i.e., appear in ground-truth source_chunk_ids).

    precision@k = |retrieved ∩ relevant| / k
    """

    def __init__(self, k: int | None = None) -> None:
        self._k = k  # None → use length of retrieved list

    @property
    def name(self) -> str:
        return "retrieval_precision_at_k"

    def compute(
        self,
        retrieved_chunk_ids: list[str],
        source_chunk_ids: list[str],
        **kwargs,
    ) -> MetricResult:
        k = self._k or len(retrieved_chunk_ids)
        if k == 0:
            return MetricResult(name=self.name, score=0.0, details={"k": 0, "hits": 0})

        relevant = set(source_chunk_ids)
        top_k = retrieved_chunk_ids[:k]
        hits = sum(1 for cid in top_k if cid in relevant)
        score = hits / k

        return MetricResult(
            name=self.name,
            score=score,
            details={
                "k": k,
                "hits": hits,
                "retrieved": top_k,
                "relevant": list(relevant),
            },
        )
