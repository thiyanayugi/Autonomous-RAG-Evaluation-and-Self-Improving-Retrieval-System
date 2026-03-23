"""Pydantic schemas for the Report API."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class RunSummary(BaseModel):
    run_id: str
    created_at: datetime
    status: str
    iteration: int
    avg_precision: float | None
    avg_faithfulness: float | None
    avg_relevance: float | None
    dominant_failure: str | None
    num_suggestions: int


class MetricTrends(BaseModel):
    run_ids: list[str]
    precision: list[float | None]
    faithfulness: list[float | None]
    relevance: list[float | None]
    iterations: list[int]


class FailureDistribution(BaseModel):
    cluster_type: str
    total_affected: int
    runs_present: int


class ReportResponse(BaseModel):
    total_runs: int
    runs: list[RunSummary]
    metric_trends: MetricTrends
    failure_distribution: list[FailureDistribution]
    top_recommendations: list[dict]
