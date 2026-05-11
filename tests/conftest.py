"""Pytest fixtures: isolated test database and a mocked LLM provider."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import asyncpg
import pytest
import pytest_asyncio
from asgi_lifespan import LifespanManager
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

os.environ.setdefault("MINIMAX_API_KEY", "test-key")
os.environ.setdefault("LLM_MODEL", "MiniMax-M2.5")
os.environ.setdefault("LOG_LEVEL", "WARNING")

from src import database as db_module
from src.database import Base, get_db
from src.llm_provider import CompletionResult
from src.main import app
from src.routers.chat import get_llm_provider

DEFAULT_DSN = "postgresql+asyncpg://postgres:postgres@db:5432/agentdb"
TEST_DB_NAME = "agentdb_test"


def _build_test_dsn() -> str:
    base = os.environ.get("DATABASE_URL", DEFAULT_DSN)
    if "/" not in base.rsplit("@", 1)[-1]:
        return base
    head, _, _ = base.rpartition("/")
    return f"{head}/{TEST_DB_NAME}"


def _build_admin_dsn() -> str:
    base = os.environ.get("DATABASE_URL", DEFAULT_DSN)
    head, _, _ = base.rpartition("/")
    return f"{head}/postgres"


def _to_asyncpg_dsn(dsn: str) -> str:
    return dsn.replace("postgresql+asyncpg://", "postgresql://", 1)


@pytest_asyncio.fixture(scope="session", autouse=True)
async def _prepare_test_database() -> AsyncIterator[None]:
    """Ensure the test database exists with required extensions and tables."""
    admin_dsn = _to_asyncpg_dsn(_build_admin_dsn())
    conn = await asyncpg.connect(admin_dsn)
    try:
        exists = await conn.fetchval(
            "SELECT 1 FROM pg_database WHERE datname = $1", TEST_DB_NAME
        )
        if not exists:
            await conn.execute(f'CREATE DATABASE "{TEST_DB_NAME}"')
    finally:
        await conn.close()

    setup_conn = await asyncpg.connect(_to_asyncpg_dsn(_build_test_dsn()))
    try:
        await setup_conn.execute('CREATE EXTENSION IF NOT EXISTS "uuid-ossp"')
    finally:
        await setup_conn.close()

    engine = create_async_engine(_build_test_dsn())
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    await engine.dispose()
    yield


@pytest_asyncio.fixture()
async def test_engine() -> AsyncIterator[Any]:
    """Yield a fresh engine bound to the test database."""
    engine = create_async_engine(_build_test_dsn())
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture()
async def db_session(test_engine: Any) -> AsyncIterator[AsyncSession]:
    """Yield a session and truncate runs after each test."""
    factory = async_sessionmaker(bind=test_engine, expire_on_commit=False)
    async with factory() as session:
        yield session
    async with test_engine.begin() as conn:
        from sqlalchemy import text

        await conn.execute(text("TRUNCATE TABLE agent_runs"))


@pytest.fixture()
def mock_llm() -> AsyncMock:
    """Return an AsyncMock standing in for MiniMaxProvider.chat_completion."""
    mock = AsyncMock()
    mock.chat_completion = AsyncMock(
        return_value=CompletionResult(
            content="Hello from the mocked LLM.",
            tool_calls=[],
            usage={"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
        )
    )
    return mock


@pytest_asyncio.fixture()
async def client(
    test_engine: Any, mock_llm: AsyncMock
) -> AsyncIterator[AsyncClient]:
    """Yield an httpx AsyncClient bound to the FastAPI app with overrides applied."""
    factory = async_sessionmaker(bind=test_engine, expire_on_commit=False)

    async def _override_get_db() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    def _override_provider() -> AsyncMock:
        return mock_llm

    db_module._engine = test_engine
    db_module._session_factory = factory

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_llm_provider] = _override_provider

    transport = ASGITransport(app=app)
    async with LifespanManager(app):
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac

    app.dependency_overrides.clear()
    async with test_engine.begin() as conn:
        from sqlalchemy import text

        await conn.execute(text("TRUNCATE TABLE agent_runs"))
