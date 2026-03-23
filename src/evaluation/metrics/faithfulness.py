"""Faithfulness metric using LLM-as-judge."""
from __future__ import annotations

from src.evaluation.llm_judge import judge_faithfulness
from src.evaluation.metrics.base import BaseMetric, MetricResult


class FaithfulnessMetric(BaseMetric):
    """
    Checks whether the generated answer is fully grounded in retrieved context.
    Uses Claude as a judge via structured tool use.
    """

    @property
    def name(self) -> str:
        return "faithfulness"

    def compute(
        self,
        question: str,
        context: str,
        answer: str,
        **kwargs,
    ) -> MetricResult:
        result = judge_faithfulness(question=question, context=context, answer=answer)
        return MetricResult(
            name=self.name,
            score=result.score,
            details={
                "reasoning": result.reasoning,
                "unsupported_claims": result.extra.get("unsupported_claims", [])
                if result.extra
                else [],
            },
        )
