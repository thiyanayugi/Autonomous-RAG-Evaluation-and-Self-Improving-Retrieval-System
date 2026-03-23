"""Pydantic schemas for the Failure Analyzer."""
from pydantic import BaseModel


class FailureCluster(BaseModel):
    cluster_type: str
    affected_query_ids: list[str]
    metric_evidence: dict
    frequency: int
    frequency_pct: float


class FailureReport(BaseModel):
    run_id: str
    total_evaluated: int
    clusters: list[FailureCluster]
    dominant_failure: str | None = None
    summary: str


class AnalyzeRequest(BaseModel):
    run_id: str
