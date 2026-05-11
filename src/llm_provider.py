"""LLM provider abstraction.

A single class, single method, intentionally minimal. To swap in another
provider later (native OpenAI, an Anthropic-compatible gateway, a local
model), implement the same `chat_completion` shape and switch the binding
in `agent.py`. No factory, no registry, no plugin system.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from openai import AsyncOpenAI

from src.config import get_settings

_THINK_TAG_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_think_tags(text: str) -> str:
    """Remove <think>...</think> reasoning blocks from MiniMax M2.x output."""
    return _THINK_TAG_PATTERN.sub("", text).strip()


@dataclass
class CompletionResult:
    """Normalized result returned by any provider's chat_completion."""

    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)


class MiniMaxProvider:
    """Calls MiniMax via its OpenAI-compatible REST endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        settings = get_settings()
        self._client = AsyncOpenAI(
            api_key=api_key or settings.minimax_api_key,
            base_url=base_url or settings.minimax_base_url,
            timeout=timeout,
        )

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        model: str,
        temperature: float,
    ) -> CompletionResult:
        """Send one chat completion request to MiniMax."""
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = await self._client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        raw_content = choice.message.content or ""
        content = _strip_think_tags(raw_content)

        tool_calls: list[dict[str, Any]] = []
        for call in choice.message.tool_calls or []:
            tool_calls.append(
                {
                    "id": call.id,
                    "name": call.function.name,
                    "arguments": call.function.arguments,
                }
            )

        usage: dict[str, int] = {}
        if response.usage is not None:
            usage = {
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens,
            }

        return CompletionResult(content=content, tool_calls=tool_calls, usage=usage)


# TODO: To add a native OpenAI or Anthropic-compatible provider, create a class
# with the same `chat_completion` signature and swap the instantiation in agent.py.
