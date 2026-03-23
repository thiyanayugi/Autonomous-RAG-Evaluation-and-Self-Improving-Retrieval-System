"""Pydantic schemas for the Optimizer API."""
from pydantic import BaseModel


class OptimizationSuggestion(BaseModel):
    title: str
    description: str
    config_change: dict
    priority: str           # high | medium | low
    estimated_impact: str   # e.g. "+8-15% Precision@K"
    addresses: str          # failure cluster type


class OptimizeRequest(BaseModel):
    run_id: str


class OptimizeResponse(BaseModel):
    run_id: str
    suggestions: list[OptimizationSuggestion]
    current_config: dict | None = None
    recommended_config: dict | None = None
