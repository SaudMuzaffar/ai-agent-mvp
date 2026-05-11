"""FastAPI application entry point."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Response
from sqlalchemy import text

from src.config import get_settings
from src.database import dispose_engine, get_engine
from src.llm_provider import MiniMaxProvider
from src.logging_setup import configure_logging, get_logger
from src.routers import admin, chat
from src.schemas import HealthResponse


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Configure logging, build the LLM provider, and clean up on shutdown."""
    settings = get_settings()
    configure_logging(settings.log_level)
    log = get_logger("startup")
    log.info(
        "app.starting",
        model=settings.llm_model,
        temperature=settings.llm_temperature,
    )
    app.state.llm_provider = MiniMaxProvider()
    try:
        yield
    finally:
        await dispose_engine()
        log.info("app.stopped")


app = FastAPI(
    title="AI Agent MVP",
    description="A small FastAPI agent backend that calls MiniMax via the OpenAI-compatible API.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(chat.router)
app.include_router(admin.router)


@app.get("/health", response_model=HealthResponse)
async def health(response: Response) -> HealthResponse:
    """Liveness + database connectivity probe."""
    try:
        async with get_engine().connect() as conn:
            await conn.execute(text("SELECT 1"))
        return HealthResponse(status="ok", database="connected")
    except Exception:
        response.status_code = 503
        return HealthResponse(status="degraded", database="disconnected")
