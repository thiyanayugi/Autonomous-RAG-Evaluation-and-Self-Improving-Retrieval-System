"""Celery application configuration."""
from celery import Celery

from src.core.config import get_settings


def create_celery_app() -> Celery:
    settings = get_settings()
    app = Celery(
        "evalrag",
        broker=settings.redis_url,
        backend=settings.celery_result_backend,
        include=[
            "src.tasks.dataset_tasks",
            "src.tasks.evaluation_tasks",
        ],
    )
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        result_expires=3600,
        task_track_started=True,
        worker_prefetch_multiplier=1,
        task_routes={
            "src.tasks.dataset_tasks.*": {"queue": "dataset"},
            "src.tasks.evaluation_tasks.*": {"queue": "evaluation"},
        },
    )
    return app


celery_app = create_celery_app()
