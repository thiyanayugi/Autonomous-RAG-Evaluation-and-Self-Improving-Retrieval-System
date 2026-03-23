"""Failure Analyzer API routes."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from src.failure_analyzer.schemas import AnalyzeRequest, FailureReport
from src.storage.database import get_db

router = APIRouter()


@router.post("/analyze", response_model=FailureReport)
def analyze_failures(request: AnalyzeRequest, db: Session = Depends(get_db)):
    """
    Analyze evaluation results for a run and cluster failures.
    Synchronous — suitable for moderate dataset sizes.
    """
    from src.failure_analyzer.service import FailureAnalyzerService
    from src.core.exceptions import RecordNotFoundError

    try:
        service = FailureAnalyzerService(db)
        return service.analyze_run(request.run_id)
    except RecordNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/analyze/{run_id}", response_model=FailureReport)
def get_failure_report(run_id: str, db: Session = Depends(get_db)):
    """
    Re-analyze and return the failure report for an existing run.
    """
    from src.failure_analyzer.service import FailureAnalyzerService
    from src.core.exceptions import RecordNotFoundError

    try:
        service = FailureAnalyzerService(db)
        return service.analyze_run(run_id)
    except RecordNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
