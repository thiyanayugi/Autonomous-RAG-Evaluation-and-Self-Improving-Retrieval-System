"""EvalRAG FastAPI application entry point."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.core.config import get_settings
from src.core.logging import configure_logging, get_logger
from src.storage.database import init_db

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(debug=settings.debug)
    init_db()
    logger.info("evalrag.startup", debug=settings.debug)
    yield
    logger.info("evalrag.shutdown")


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="EvalRAG",
        description="Autonomous RAG Evaluation & Self-Improving Retrieval System",
        version="0.1.0",
        debug=settings.debug,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register routers
    from src.dataset_generator.router import router as dataset_router
    from src.evaluation.router import router as eval_router
    from src.failure_analyzer.router import router as analyzer_router
    from src.optimizer.router import router as optimizer_router
    from src.report.router import router as report_router

    app.include_router(dataset_router, prefix="/api/v1", tags=["Dataset Generator"])
    app.include_router(eval_router, prefix="/api/v1", tags=["Evaluation"])
    app.include_router(analyzer_router, prefix="/api/v1", tags=["Failure Analyzer"])
    app.include_router(optimizer_router, prefix="/api/v1", tags=["Optimizer"])
    app.include_router(report_router, prefix="/api/v1", tags=["Report"])

    @app.get("/health", tags=["Health"])
    async def health():
        return {"status": "ok", "service": "evalrag"}

    return app


app = create_app()
