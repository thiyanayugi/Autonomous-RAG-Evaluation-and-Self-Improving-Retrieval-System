"""Pydantic schemas for the Dataset Generator API."""
from typing import Literal

from pydantic import BaseModel, Field


class DatasetRequest(BaseModel):
    doc_path: str = Field(..., description="Path to directory containing source documents")
    num_questions: int = Field(50, ge=1, le=1000, description="Total QA pairs to generate")
    chunk_size: int | None = Field(None, description="Override default chunk size (tokens)")
    chunk_overlap: int | None = Field(None, description="Override default chunk overlap (tokens)")


class QAPair(BaseModel):
    question: str
    answer: str
    source_chunk_ids: list[str]
    query_type: Literal["simple", "multi_hop", "adversarial"]


class DatasetResponse(BaseModel):
    run_id: str
    task_id: str
    status: str = "queued"
    message: str = "Dataset generation queued"


class DatasetStatusResponse(BaseModel):
    task_id: str
    status: str
    num_generated: int | None = None
    run_id: str | None = None
    error: str | None = None
