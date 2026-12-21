"""Chat models for the example agent, using the OpenAI-compatible chat completions API.

The same client works with OpenAI and with local servers that implement the API, such as
Ollama (`LLM_BASE_URL=http://localhost:11434/v1`). `ScriptedLLM` replays fixed tool calls
for tests and demos without a model.
"""

import json
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class AssistantTurn:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLM(Protocol):
    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn: ...


class OpenAICompatibleLLM:
    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None, client: Any = None):
        self.model = model
        if client is None:
            from openai import OpenAI

            # Local servers ignore the key, but the client requires one.
            client = OpenAI(base_url=base_url, api_key=api_key or ("unused" if base_url else None))
        self._client = client

    @classmethod
    def from_env(cls, model: str | None = None, base_url: str | None = None) -> "OpenAICompatibleLLM":
        model = model or os.environ.get("LLM_MODEL")
        if not model:
            raise ValueError("Set LLM_MODEL (e.g. gpt-4.1-mini, or qwen2.5:7b with Ollama) or pass --model.")
        return cls(
            model,
            base_url=base_url or os.environ.get("LLM_BASE_URL"),
            api_key=os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY"),
        )

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        response = self._client.chat.completions.create(
            model=self.model, messages=messages, tools=tools or None, temperature=0
        )
        message = response.choices[0].message
        calls = []
        for call in message.tool_calls or []:
            try:
                arguments = json.loads(call.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {"_invalid_json": call.function.arguments}
            calls.append(ToolCall(call.id, call.function.name, arguments if isinstance(arguments, dict) else {}))
        usage = response.usage
        return AssistantTurn(
            content=message.content,
            tool_calls=calls,
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
        )


ScriptStep = str | Sequence[tuple[str, dict[str, Any]]]


class ScriptedLLM:
    """Returns one step per call: a list of `(tool, arguments)` calls, or a final message."""

    def __init__(self, steps: Sequence[ScriptStep]):
        self.steps = list(steps)
        self.calls = 0
        self.requests: list[list[dict[str, Any]]] = []  # the messages of each call

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        self.requests.append([dict(m) for m in messages])
        if self.calls >= len(self.steps):
            return AssistantTurn(content="Script finished.")
        step = self.steps[self.calls]
        self.calls += 1
        if isinstance(step, str):
            return AssistantTurn(content=step)
        return AssistantTurn(
            content=None,
            tool_calls=[ToolCall(f"call_{self.calls}_{i}", name, dict(args)) for i, (name, args) in enumerate(step)],
        )
