"""Pydantic schemas for the Evaluation API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class InlineQASample(BaseModel):
    question: str
    ground_truth_answer: str
    source_chunk_ids: list[str]
    retrieved_chunk_ids: list[str]
    generated_answer: str
    context: str


class EvaluationRequest(BaseModel):
    run_id: str = Field(..., description="Existing EvalRun ID with a dataset")
    pipeline_endpoint: str | None = Field(
        None,
        description="External RAG endpoint URL. If None, uses internal LlamaIndex pipeline.",
    )
    top_k: int | None = Field(None, description="Override retrieval top_k")


class InlineEvaluationRequest(BaseModel):
    """Evaluate a list of QA samples directly — no DB required."""
    samples: list[InlineQASample]


class MetricScores(BaseModel):
    precision_at_k: float
    faithfulness: float
    answer_relevance: float


class EvaluationResponse(BaseModel):
    run_id: str
    task_id: str
    status: str = "queued"


class EvaluationResultItem(BaseModel):
    dataset_record_id: str
    question: str
    precision_at_k: float
    faithfulness_score: float
    relevance_score: float
    failure_cluster: str | None = None
    judge_details: dict | None = None


class EvaluationSummary(BaseModel):
    run_id: str
    status: str
    avg_precision: float | None
    avg_faithfulness: float | None
    avg_relevance: float | None
    num_evaluated: int
    results: list[EvaluationResultItem]
