"""POST /api/v1/chat — single agent turn over HTTP."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from src.agent import AgentError, run_agent
from src.database import get_db
from src.llm_provider import MiniMaxProvider
from src.schemas import ChatRequest, ChatResponse, ToolCallRecord

router = APIRouter(prefix="/api/v1", tags=["chat"])

REQUEST_TIMEOUT_SECONDS = 30.0


def get_llm_provider(request: Request) -> MiniMaxProvider:
    """Return the singleton LLM provider stored on app state."""
    return request.app.state.llm_provider


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    session: AsyncSession = Depends(get_db),
    provider: MiniMaxProvider = Depends(get_llm_provider),
) -> ChatResponse:
    """Run one agent turn and return its result."""
    try:
        result = await asyncio.wait_for(
            run_agent(
                session=session,
                provider=provider,
                user_message=payload.message,
                conversation_id=payload.conversation_id,
            ),
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except AgentError as exc:
        raise HTTPException(
            status_code=500,
            detail={"detail": str(exc), "run_id": str(exc.run_id)},
        ) from exc
    except asyncio.TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail={"detail": "Agent timed out"},
        ) from exc

    return ChatResponse(
        run_id=result.run_id,
        conversation_id=result.conversation_id,
        response=result.response,
        model=result.model,
        duration_ms=result.duration_ms,
        tool_calls=[ToolCallRecord(**tc) for tc in result.tool_calls],
    )
