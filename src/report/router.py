"""Report and Run-Loop API routes."""
import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from src.report.schemas import ReportResponse
from src.storage.database import get_db

router = APIRouter()


@router.get("/report", response_model=ReportResponse)
def get_report(limit: int = Query(50, ge=1, le=500), db: Session = Depends(get_db)):
    """Return aggregated report across all evaluation runs."""
    from src.report.service import ReportService

    service = ReportService(db)
    return service.build_report(limit=limit)


@router.post("/run-loop", status_code=202)
def run_loop(
    doc_path: str,
    num_questions: int = Query(50, ge=1, le=1000),
    max_iterations: int = Query(3, ge=1, le=10),
    pipeline_endpoint: str | None = None,
    db: Session = Depends(get_db),
):
    """
    Queue a full eval loop (generate → evaluate → analyze → suggest → loop).
    Returns task_id to poll for progress.
    """
    from src.storage.models import EvalRun
    from src.tasks.evaluation_tasks import run_full_loop_task

    run_id = str(uuid.uuid4())
    run = EvalRun(id=run_id, doc_path=doc_path, status="pending", iteration=1)
    db.add(run)
    db.commit()

    task = run_full_loop_task.delay(
        run_id=run_id,
        doc_path=doc_path,
        num_questions=num_questions,
        max_iterations=max_iterations,
        pipeline_endpoint=pipeline_endpoint,
    )
    return {"run_id": run_id, "task_id": task.id, "status": "queued"}


@router.get("/run-loop/{task_id}/status")
def get_loop_status(task_id: str):
    """Poll the status of a run-loop task."""
    from src.tasks.evaluation_tasks import run_full_loop_task

    result = run_full_loop_task.AsyncResult(task_id)
    if result.successful():
        state = result.result
        return {
            "task_id": task_id,
            "status": "completed",
            "run_id": state.get("run_id"),
            "iterations": state.get("iteration"),
            "avg_precision": state.get("avg_precision"),
            "avg_faithfulness": state.get("avg_faithfulness"),
            "avg_relevance": state.get("avg_relevance"),
        }
    if result.failed():
        return {"task_id": task_id, "status": "failed", "error": str(result.result)}
    return {"task_id": task_id, "status": result.state.lower()}
