"""Evaluation API routes."""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from src.evaluation.schemas import (
    EvaluationRequest,
    EvaluationResponse,
    EvaluationSummary,
    InlineEvaluationRequest,
    MetricScores,
)
from src.storage.database import get_db
from src.storage.models import EvalResult, EvalRun

router = APIRouter()


@router.post("/evaluate", response_model=EvaluationResponse, status_code=202)
def evaluate(request: EvaluationRequest, db: Session = Depends(get_db)):
    """
    Queue an evaluation job for an existing run's dataset.
    Returns task_id to poll for status.
    """
    from src.tasks.evaluation_tasks import run_evaluation_task

    run = db.get(EvalRun, request.run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"EvalRun {request.run_id} not found")

    task = run_evaluation_task.delay(
        run_id=request.run_id,
        pipeline_endpoint=request.pipeline_endpoint,
        top_k=request.top_k,
    )
    return EvaluationResponse(run_id=request.run_id, task_id=task.id)


@router.post("/evaluate/inline", response_model=MetricScores)
def evaluate_inline(request: InlineEvaluationRequest):
    """
    Evaluate a list of QA samples directly without queuing.
    Useful for quick ad-hoc testing from the CLI or dashboard.
    """
    from src.evaluation.metrics import (
        AnswerRelevanceMetric,
        FaithfulnessMetric,
        RetrievalPrecisionK,
    )

    precision_m = RetrievalPrecisionK()
    faith_m = FaithfulnessMetric()
    rel_m = AnswerRelevanceMetric()

    p_scores, f_scores, r_scores = [], [], []
    for s in request.samples:
        p_scores.append(
            precision_m.compute(
                retrieved_chunk_ids=s.retrieved_chunk_ids,
                source_chunk_ids=s.source_chunk_ids,
            ).score
        )
        f_scores.append(
            faith_m.compute(
                question=s.question,
                context=s.context,
                answer=s.generated_answer,
            ).score
        )
        r_scores.append(
            rel_m.compute(
                question=s.question,
                answer=s.generated_answer,
            ).score
        )

    avg = lambda lst: sum(lst) / len(lst) if lst else 0.0
    return MetricScores(
        precision_at_k=avg(p_scores),
        faithfulness=avg(f_scores),
        answer_relevance=avg(r_scores),
    )


@router.get("/evaluate/{run_id}/summary", response_model=EvaluationSummary)
def get_evaluation_summary(run_id: str, db: Session = Depends(get_db)):
    """Return evaluation results for a completed run."""
    from src.evaluation.schemas import EvaluationResultItem

    run = db.get(EvalRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"EvalRun {run_id} not found")

    results = db.query(EvalResult).filter(EvalResult.run_id == run_id).all()
    items = [
        EvaluationResultItem(
            dataset_record_id=r.dataset_record_id,
            question=r.question,
            precision_at_k=r.precision_at_k or 0.0,
            faithfulness_score=r.faithfulness_score or 0.0,
            relevance_score=r.relevance_score or 0.0,
            failure_cluster=r.failure_cluster,
            judge_details=r.judge_details,
        )
        for r in results
    ]

    return EvaluationSummary(
        run_id=run_id,
        status=run.status,
        avg_precision=run.avg_precision,
        avg_faithfulness=run.avg_faithfulness,
        avg_relevance=run.avg_relevance,
        num_evaluated=len(items),
        results=items,
    )
