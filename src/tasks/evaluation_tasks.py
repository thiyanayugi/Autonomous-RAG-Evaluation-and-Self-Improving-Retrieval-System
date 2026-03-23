"""Celery tasks for evaluation runs."""
from celery.utils.log import get_task_logger

from src.tasks.celery_app import celery_app

logger = get_task_logger(__name__)


@celery_app.task(bind=True, max_retries=2, queue="evaluation", name="src.tasks.evaluation_tasks.run_evaluation")
def run_evaluation_task(
    self,
    run_id: str,
    pipeline_endpoint: str | None = None,
    top_k: int | None = None,
) -> dict:
    """
    Celery task: run evaluation for all dataset records in a run.
    Uses internal RAG pipeline if pipeline_endpoint is None.
    Returns dict with aggregate metric scores.
    """
    try:
        from src.evaluation.service import EvaluationService
        from src.storage.database import get_db_session

        logger.info(f"Starting evaluation for run {run_id}")

        with get_db_session() as db:
            service = EvaluationService(db)
            result = service.evaluate_run(
                run_id=run_id,
                pipeline_endpoint=pipeline_endpoint,
                top_k=top_k,
            )

        logger.info(f"Evaluation complete: {result}")
        return result

    except Exception as exc:
        logger.error(f"Evaluation failed: {exc}")
        raise self.retry(exc=exc, countdown=30)


@celery_app.task(bind=True, max_retries=1, queue="evaluation", name="src.tasks.evaluation_tasks.run_full_loop")
def run_full_loop_task(
    self,
    run_id: str,
    doc_path: str,
    num_questions: int = 50,
    max_iterations: int | None = None,
    pipeline_endpoint: str | None = None,
) -> dict:
    """
    Celery task: execute the full LangGraph eval loop.
    Returns final state with metrics and suggestions.
    """
    try:
        from src.orchestrator.eval_loop import run_eval_loop

        logger.info(f"Starting full eval loop for run {run_id}")
        result = run_eval_loop(
            run_id=run_id,
            doc_path=doc_path,
            num_questions=num_questions,
            max_iterations=max_iterations,
            pipeline_endpoint=pipeline_endpoint,
        )
        logger.info(f"Full loop complete: {result}")
        return result

    except Exception as exc:
        logger.error(f"Full loop failed: {exc}")
        raise self.retry(exc=exc, countdown=60)
