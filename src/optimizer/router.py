"""Optimizer API routes."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from src.optimizer.schemas import OptimizeRequest, OptimizeResponse
from src.storage.database import get_db

router = APIRouter()


@router.post("/optimize", response_model=OptimizeResponse)
def optimize(request: OptimizeRequest, db: Session = Depends(get_db)):
    """
    Generate optimization suggestions for a completed evaluation run.
    Runs failure analysis if not already performed.
    """
    from src.optimizer.service import OptimizerService
    from src.core.exceptions import RecordNotFoundError

    try:
        service = OptimizerService(db)
        return service.suggest(request.run_id)
    except RecordNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/optimize/{run_id}", response_model=OptimizeResponse)
def get_suggestions(run_id: str, db: Session = Depends(get_db)):
    """Return cached or freshly computed optimization suggestions for a run."""
    from src.optimizer.service import OptimizerService
    from src.core.exceptions import RecordNotFoundError

    try:
        service = OptimizerService(db)
        return service.suggest(run_id)
    except RecordNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
