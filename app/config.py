# app/config.py

from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional


class Settings(BaseSettings):
    """Application settings loaded from .env file."""

    # ── API Keys ──────────────────────────────────────────────────────────────
    GROQ_API_KEY: str
    SEMANTIC_SCHOLAR_API_KEY: Optional[str] = None
    LANGSMITH_API_KEY: Optional[str] = None
    LANGSMITH_PROJECT: str = "research-agent-dev"
    LANGSMITH_TRACING_V2: bool = False

    # ── LLM Configuration ─────────────────────────────────────────────────────
    LLM_MODEL_NAME: str = "qwen-2.5-32b-instruct"
    LLM_TEMPERATURE: float = 0.1
    LLM_TOP_P: float = 0.95
    LLM_MAX_TOKENS: int = 2048
    LLM_TIMEOUT: int = 60

    # ── Context Window Configuration ──────────────────────────────────────────
    CONTEXT_WINDOW: int = 131072
    RESERVED_CONTEXT_TOKENS: int = 2600
    PAPER_CONTEXT_RATIO: float = 0.40
    TOKENS_PER_PAPER: int = 350

    # ── App ───────────────────────────────────────────────────────────────────
    APP_NAME: str = "Self-Initiated Research Agent"
    DEBUG: bool = False

    # ── Agent loop ────────────────────────────────────────────────────────────
    MAX_ITERATIONS: int = 5

    # ── Checkpointing ─────────────────────────────────────────────────────────
    CHECKPOINT_DB_PATH: str = "research_agent.db"

    # ── API Server ────────────────────────────────────────────────────────────
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # ── Derived properties ────────────────────────────────────────────────────
    @property
    def available_context_for_papers(self) -> int:
        available = self.CONTEXT_WINDOW - self.RESERVED_CONTEXT_TOKENS
        return int(available * self.PAPER_CONTEXT_RATIO)

    @property
    def max_papers_per_iteration(self) -> int:
        return self.available_context_for_papers // self.TOKENS_PER_PAPER

    # snake_case accessor used by builder.py
    @property
    def checkpoint_db_path(self) -> str:
        return self.CHECKPOINT_DB_PATH

    @property
    def max_iterations(self) -> int:
        return self.MAX_ITERATIONS

    model_config = SettingsConfigDict(
        env_file=".env",
        case_sensitive=True,
        extra="ignore",
    )


# Global singleton
settings = Settings()
