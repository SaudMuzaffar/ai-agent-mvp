"""GET /api/v1/admin/runs and /api/v1/admin/runs/{run_id} — inspection endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.database import get_db
from src.models import AgentRun
from src.schemas import AgentRunOut

router = APIRouter(prefix="/api/v1/admin", tags=["admin"])


@router.get("/runs", response_model=list[AgentRunOut])
async def list_runs(
    limit: int = Query(20, ge=1, le=100),
    status: str | None = Query(None),
    conversation_id: uuid.UUID | None = Query(None),
    session: AsyncSession = Depends(get_db),
) -> list[AgentRun]:
    """Return the most recent runs, newest first, with optional filters."""
    stmt = select(AgentRun).order_by(AgentRun.created_at.desc()).limit(limit)
    if status is not None:
        stmt = stmt.where(AgentRun.status == status)
    if conversation_id is not None:
        stmt = stmt.where(AgentRun.conversation_id == conversation_id)
    result = await session.execute(stmt)
    return list(result.scalars().all())


@router.get("/runs/{run_id}", response_model=AgentRunOut)
async def get_run(
    run_id: uuid.UUID,
    session: AsyncSession = Depends(get_db),
) -> AgentRun:
    """Return one run by id, or 404 if no such run exists."""
    stmt = select(AgentRun).where(AgentRun.id == run_id)
    result = await session.execute(stmt)
    run = result.scalar_one_or_none()
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    return run
