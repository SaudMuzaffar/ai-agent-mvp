"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


MIN_TEMP_EXCLUSIVE = 0.0
MAX_TEMP_INCLUSIVE = 1.0


class Settings(BaseSettings):
    """Strongly-typed settings, populated from the process environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    minimax_api_key: str = Field(default="", description="MiniMax platform API key.")
    minimax_base_url: str = Field(
        default="https://api.minimax.io/v1",
        description="OpenAI-compatible base URL for MiniMax.",
    )

    llm_model: str = Field(default="MiniMax-M2.5", description="MiniMax model name.")
    llm_temperature: float = Field(
        default=0.7,
        description="Sampling temperature. MiniMax accepts (0.0, 1.0].",
    )

    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@db:5432/agentdb",
        description="Async SQLAlchemy DSN for the application database.",
    )

    log_level: str = Field(default="INFO", description="Python logging level.")

    @field_validator("llm_temperature")
    @classmethod
    def _clamp_temperature(cls, value: float) -> float:
        """Clamp the temperature into MiniMax's valid (0, 1] range."""
        if value <= MIN_TEMP_EXCLUSIVE:
            return 0.01
        if value > MAX_TEMP_INCLUSIVE:
            return MAX_TEMP_INCLUSIVE
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
