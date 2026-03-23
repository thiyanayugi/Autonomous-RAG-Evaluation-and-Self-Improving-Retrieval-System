"""Dataset Generator API routes."""
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from src.dataset_generator.schemas import DatasetRequest, DatasetResponse, DatasetStatusResponse
from src.storage.database import get_db
from src.storage.models import EvalRun

router = APIRouter()


@router.post("/generate-dataset", response_model=DatasetResponse, status_code=202)
def generate_dataset(request: DatasetRequest, db: Session = Depends(get_db)):
    """
    Queue a dataset generation job.
    Returns a task_id to poll for status.
    """
    from src.tasks.dataset_tasks import generate_dataset_task

    run_id = str(uuid.uuid4())

    # Create EvalRun record immediately so task can reference it
    run = EvalRun(
        id=run_id,
        doc_path=request.doc_path,
        status="pending",
        rag_config={
            "chunk_size": request.chunk_size,
            "chunk_overlap": request.chunk_overlap,
            "num_questions": request.num_questions,
        },
    )
    db.add(run)
    db.commit()

    task = generate_dataset_task.delay(
        run_id=run_id,
        doc_path=request.doc_path,
        num_questions=request.num_questions,
        chunk_size=request.chunk_size,
        chunk_overlap=request.chunk_overlap,
    )

    return DatasetResponse(run_id=run_id, task_id=task.id)


@router.get("/generate-dataset/{task_id}/status", response_model=DatasetStatusResponse)
def get_dataset_status(task_id: str):
    """Poll the status of a dataset generation task."""
    from src.tasks.dataset_tasks import generate_dataset_task

    result = generate_dataset_task.AsyncResult(task_id)
    status = result.state.lower()

    if result.successful():
        return DatasetStatusResponse(
            task_id=task_id,
            status="completed",
            num_generated=result.result.get("num_generated"),
            run_id=result.result.get("run_id"),
        )
    if result.failed():
        return DatasetStatusResponse(
            task_id=task_id,
            status="failed",
            error=str(result.result),
        )

    return DatasetStatusResponse(task_id=task_id, status=status)
