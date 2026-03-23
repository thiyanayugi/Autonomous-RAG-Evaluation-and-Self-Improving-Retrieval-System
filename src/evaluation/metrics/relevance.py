"""Answer Relevance metric using LLM-as-judge."""
from __future__ import annotations

from src.evaluation.llm_judge import judge_relevance
from src.evaluation.metrics.base import BaseMetric, MetricResult


class AnswerRelevanceMetric(BaseMetric):
    """
    Measures whether the generated answer directly and completely
    addresses the question.
    Uses Claude as a judge via structured tool use.
    """

    @property
    def name(self) -> str:
        return "answer_relevance"

    def compute(
        self,
        question: str,
        answer: str,
        **kwargs,
    ) -> MetricResult:
        result = judge_relevance(question=question, answer=answer)
        return MetricResult(
            name=self.name,
            score=result.score,
            details={"reasoning": result.reasoning},
        )
