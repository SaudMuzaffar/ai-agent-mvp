"""Pydantic schemas for the public HTTP API."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    """Inbound payload for POST /api/v1/chat."""

    message: str = Field(..., min_length=1, max_length=8000)
    conversation_id: uuid.UUID | None = None


class ToolCallRecord(BaseModel):
    """A single tool invocation made by the agent during one run."""

    name: str
    args: dict[str, Any]
    result: str


class ChatResponse(BaseModel):
    """Successful response from POST /api/v1/chat."""

    run_id: uuid.UUID
    conversation_id: uuid.UUID
    response: str
    model: str
    duration_ms: int
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)


class ChatErrorResponse(BaseModel):
    """Error envelope returned with non-2xx chat responses."""

    detail: str
    run_id: uuid.UUID | None = None


class AgentRunOut(BaseModel):
    """Serialized view of one persisted agent run for admin endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    conversation_id: uuid.UUID
    user_input: str
    agent_response: str | None
    model: str
    status: str
    error_message: str | None
    duration_ms: int | None
    token_usage: dict[str, Any] | None
    tool_calls: list[dict[str, Any]] | None
    created_at: datetime


class HealthResponse(BaseModel):
    """Payload for GET /health."""

    status: str
    database: str
