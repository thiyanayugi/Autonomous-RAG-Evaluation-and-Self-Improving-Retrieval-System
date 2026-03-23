"""Celery tasks for dataset generation."""
from celery.utils.log import get_task_logger

from src.tasks.celery_app import celery_app

logger = get_task_logger(__name__)


@celery_app.task(bind=True, max_retries=2, queue="dataset", name="src.tasks.dataset_tasks.generate_dataset")
def generate_dataset_task(
    self,
    run_id: str,
    doc_path: str,
    num_questions: int = 50,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> dict:
    """
    Celery task: load documents, generate QA pairs, persist to DB.
    Returns dict with run_id and num_generated.
    """
    try:
        from src.dataset_generator.service import DatasetGeneratorService
        from src.storage.database import get_db_session

        logger.info(f"Starting dataset generation for run {run_id}")

        with get_db_session() as db:
            service = DatasetGeneratorService(db)
            result = service.generate_and_persist(
                run_id=run_id,
                doc_path=doc_path,
                num_questions=num_questions,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

        logger.info(f"Dataset generation complete: {result}")
        return result

    except Exception as exc:
        logger.error(f"Dataset generation failed: {exc}")
        raise self.retry(exc=exc, countdown=30)
