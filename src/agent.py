"""Agent orchestration: load history, call LLM, run tools, persist result."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.config import get_settings
from src.llm_provider import CompletionResult, MiniMaxProvider
from src.logging_setup import get_logger
from src.models import AgentRun
from src.tools import TOOL_SPECS, run_tool

logger = get_logger(__name__)

SYSTEM_PROMPT = (
    "You are a concise, helpful AI assistant. "
    "When asked about time, use the get_current_time tool. "
    "When asked to do math, use the calculate tool. "
    "Otherwise respond normally."
)

HISTORY_LIMIT = 10
MAX_TOOL_ROUNDS = 1

RETRYABLE_ERRORS = (
    APITimeoutError,
    RateLimitError,
    APIConnectionError,
    InternalServerError,
)


@dataclass
class AgentResult:
    """Outcome of one agent invocation."""

    run_id: uuid.UUID
    conversation_id: uuid.UUID
    response: str
    model: str
    duration_ms: int
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class AgentError(Exception):
    """Raised when the agent failed end-to-end after logging the failure."""

    def __init__(self, message: str, run_id: uuid.UUID, status: str) -> None:
        super().__init__(message)
        self.run_id = run_id
        self.status = status


async def _load_history(
    session: AsyncSession, conversation_id: uuid.UUID
) -> list[dict[str, str]]:
    """Load the most recent turns for a conversation as chat messages."""
    stmt = (
        select(AgentRun)
        .where(AgentRun.conversation_id == conversation_id)
        .where(AgentRun.status == "success")
        .order_by(AgentRun.created_at.desc())
        .limit(HISTORY_LIMIT)
    )
    result = await session.execute(stmt)
    rows = list(result.scalars().all())
    rows.reverse()

    messages: list[dict[str, str]] = []
    for row in rows:
        messages.append({"role": "user", "content": row.user_input})
        if row.agent_response:
            messages.append({"role": "assistant", "content": row.agent_response})
    return messages


async def _call_llm_with_retry(
    provider: MiniMaxProvider,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    model: str,
    temperature: float,
) -> CompletionResult:
    """Run one chat_completion through a tenacity retry policy."""
    retrying = AsyncRetrying(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        retry=retry_if_exception_type(RETRYABLE_ERRORS),
    )
    async for attempt in retrying:
        with attempt:
            return await provider.chat_completion(
                messages=messages,
                tools=tools,
                model=model,
                temperature=temperature,
            )
    raise RuntimeError("unreachable")


def _build_tool_message(call_id: str, name: str, result: str) -> dict[str, Any]:
    """Build the OpenAI-format `tool` role message that returns a tool result."""
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "name": name,
        "content": result,
    }


def _build_assistant_tool_call_message(
    calls: list[dict[str, Any]],
) -> dict[str, Any]:
    """Rebuild the assistant message that issued the tool calls."""
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call["id"],
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": call["arguments"],
                },
            }
            for call in calls
        ],
    }


async def run_agent(
    session: AsyncSession,
    provider: MiniMaxProvider,
    user_message: str,
    conversation_id: uuid.UUID | None,
) -> AgentResult:
    """Run one full agent turn and persist the result to the database."""
    settings = get_settings()
    convo_id = conversation_id or uuid.uuid4()
    run = AgentRun(
        id=uuid.uuid4(),
        conversation_id=convo_id,
        user_input=user_message,
        model=settings.llm_model,
        status="pending",
        tool_calls=[],
    )
    started = time.perf_counter()

    log = logger.bind(run_id=str(run.id), conversation_id=str(convo_id))
    log.info("agent.request_received")

    try:
        history = await _load_history(session, convo_id)
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_message})

        log.info("agent.llm_call_started", model=settings.llm_model, messages=len(messages))
        completion = await _call_llm_with_retry(
            provider=provider,
            messages=messages,
            tools=TOOL_SPECS,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
        )

        tool_records: list[dict[str, Any]] = []
        final_content = completion.content
        final_usage = completion.usage

        if completion.tool_calls and MAX_TOOL_ROUNDS >= 1:
            messages.append(_build_assistant_tool_call_message(completion.tool_calls))
            for call in completion.tool_calls:
                try:
                    args = json.loads(call["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                log.info("agent.tool_call", tool=call["name"], args=args)
                tool_result = run_tool(call["name"], args)
                tool_records.append(
                    {"name": call["name"], "args": args, "result": tool_result}
                )
                messages.append(_build_tool_message(call["id"], call["name"], tool_result))

            log.info("agent.llm_call_followup")
            completion = await _call_llm_with_retry(
                provider=provider,
                messages=messages,
                tools=None,
                model=settings.llm_model,
                temperature=settings.llm_temperature,
            )
            final_content = completion.content or final_content
            if completion.usage:
                final_usage = {
                    k: final_usage.get(k, 0) + completion.usage.get(k, 0)
                    for k in {"prompt_tokens", "completion_tokens", "total_tokens"}
                }

        duration_ms = int((time.perf_counter() - started) * 1000)
        run.agent_response = final_content
        run.status = "success"
        run.duration_ms = duration_ms
        run.token_usage = final_usage or None
        run.tool_calls = tool_records or None
        session.add(run)
        await session.flush()

        log.info(
            "agent.request_completed",
            status="success",
            duration_ms=duration_ms,
            tool_calls=len(tool_records),
        )

        return AgentResult(
            run_id=run.id,
            conversation_id=convo_id,
            response=final_content,
            model=settings.llm_model,
            duration_ms=duration_ms,
            tool_calls=tool_records,
        )

    except RetryError as exc:
        await _persist_failure(session, run, started, "retry_exhausted", str(exc.last_attempt.exception()))
        log.error("agent.retry_exhausted", error=str(exc.last_attempt.exception()))
        raise AgentError("LLM retries exhausted", run.id, "retry_exhausted") from exc
    except RETRYABLE_ERRORS as exc:
        await _persist_failure(session, run, started, "retry_exhausted", str(exc))
        log.error("agent.retry_exhausted", error=str(exc))
        raise AgentError("LLM retries exhausted", run.id, "retry_exhausted") from exc
    except Exception as exc:
        await _persist_failure(session, run, started, "failed", str(exc))
        log.error("agent.failed", error=str(exc))
        raise AgentError(str(exc), run.id, "failed") from exc


async def _persist_failure(
    session: AsyncSession,
    run: AgentRun,
    started: float,
    status: str,
    error_message: str,
) -> None:
    """Write a failed run to the DB and commit before the exception propagates."""
    run.status = status
    run.error_message = error_message
    run.duration_ms = int((time.perf_counter() - started) * 1000)
    session.add(run)
    await session.commit()
