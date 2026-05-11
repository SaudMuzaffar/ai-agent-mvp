"""Tests for POST /api/v1/chat."""

from __future__ import annotations

import uuid
from unittest.mock import AsyncMock

import pytest
from httpx import AsyncClient
from openai import APIConnectionError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.llm_provider import CompletionResult
from src.models import AgentRun


@pytest.mark.asyncio
async def test_chat_success(
    client: AsyncClient, db_session: AsyncSession, mock_llm: AsyncMock
) -> None:
    """Happy path: LLM returns content, DB has a success row, response shape is right."""
    mock_llm.chat_completion.return_value = CompletionResult(
        content="Tokyo time is 12:34.",
        tool_calls=[],
        usage={"prompt_tokens": 4, "completion_tokens": 5, "total_tokens": 9},
    )

    response = await client.post("/api/v1/chat", json={"message": "What time is it?"})
    assert response.status_code == 200

    body = response.json()
    assert body["response"] == "Tokyo time is 12:34."
    assert body["model"] == "MiniMax-M2.5"
    assert "run_id" in body
    assert "conversation_id" in body
    assert body["tool_calls"] == []
    assert body["duration_ms"] >= 0

    run_id = uuid.UUID(body["run_id"])
    row = (await db_session.execute(select(AgentRun).where(AgentRun.id == run_id))).scalar_one()
    assert row.status == "success"
    assert row.agent_response == "Tokyo time is 12:34."
    assert row.user_input == "What time is it?"


@pytest.mark.asyncio
async def test_chat_invalid_input(client: AsyncClient) -> None:
    """Missing required field returns 422 from pydantic validation."""
    response = await client.post("/api/v1/chat", json={})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_chat_llm_failure(
    client: AsyncClient, db_session: AsyncSession, mock_llm: AsyncMock
) -> None:
    """When the LLM repeatedly raises a retryable error, status is retry_exhausted and we 500."""
    mock_llm.chat_completion.side_effect = APIConnectionError(request=None)  # type: ignore[arg-type]

    response = await client.post("/api/v1/chat", json={"message": "ping"})
    assert response.status_code == 500

    detail = response.json()["detail"]
    assert "run_id" in detail
    run_id = uuid.UUID(detail["run_id"])

    row = (await db_session.execute(select(AgentRun).where(AgentRun.id == run_id))).scalar_one()
    assert row.status == "retry_exhausted"
    assert row.error_message is not None


@pytest.mark.asyncio
async def test_chat_existing_conversation_id_loads_history(
    client: AsyncClient, db_session: AsyncSession, mock_llm: AsyncMock
) -> None:
    """A second call with the same conversation_id should pass prior turns to the LLM."""
    first = await client.post("/api/v1/chat", json={"message": "Hi"})
    assert first.status_code == 200
    convo_id = first.json()["conversation_id"]

    mock_llm.chat_completion.reset_mock()
    second = await client.post(
        "/api/v1/chat",
        json={"message": "Again", "conversation_id": convo_id},
    )
    assert second.status_code == 200

    sent_messages = mock_llm.chat_completion.call_args.kwargs["messages"]
    user_messages = [m for m in sent_messages if m["role"] == "user"]
    assert any(m["content"] == "Hi" for m in user_messages)
    assert any(m["content"] == "Again" for m in user_messages)
