"""Application configuration via Pydantic BaseSettings."""
from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Anthropic
    anthropic_api_key: str = Field(..., description="Anthropic API key")
    judge_model: str = "claude-haiku-4-5-20251001"
    generation_model: str = "claude-sonnet-4-6"

    # Redis
    redis_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # Database
    database_url: str = "sqlite:///./evalrag.db"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = False

    # Embedding
    embedding_model: str = "BAAI/bge-small-en-v1.5"

    # Evaluation thresholds
    threshold_precision: float = 0.70
    threshold_faithfulness: float = 0.75
    threshold_relevance: float = 0.75
    max_eval_iterations: int = 5

    # RAG defaults
    default_chunk_size: int = 512
    default_chunk_overlap: int = 50
    default_top_k: int = 5


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
