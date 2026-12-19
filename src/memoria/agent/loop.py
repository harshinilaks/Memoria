"""Tool-calling loop for the example coding agent.

Memory is optional so the same agent can run without it, as a baseline.
"""

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from mcp import Client

from memoria.agent.llm import LLM, ToolCall
from memoria.agent.workspace import Workspace, WorkspaceError

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a coding agent working in a Python repository. Use the tools to \
inspect and change files and to run the tests. Make the smallest change that completes the \
task, and run the tests before you finish. Finish with a one-paragraph summary."""

MEMORY_PROMPT = """

You have persistent memory shared with your earlier and later sessions:
1. First, call `recall` with the task to load what earlier sessions learned. Follow it.
2. Before your summary, call `remember` once for each durable lesson a future session \
would need: conventions, decisions and why, verified facts about the code, gotchas. Do not \
store task progress. If `remember` reports a contradiction with an outdated memory, call \
`supersede_memory` on the outdated one."""


@dataclass
class ToolEvent:
    name: str
    arguments: dict[str, Any]
    output: str
    is_error: bool
    seconds: float = 0.0


@dataclass
class AgentResult:
    final_message: str | None
    steps: int
    finished: bool
    events: list[ToolEvent] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0


def mcp_tool_schema(tool: Any) -> dict[str, Any]:
    """An MCP tool definition as an OpenAI function-calling tool."""
    return {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description or "", "parameters": tool.input_schema},
    }


class CodingAgent:
    def __init__(
        self,
        llm: LLM,
        workspace: Workspace,
        memory: Client | None = None,
        max_steps: int = 25,
        on_event: Callable[[ToolEvent], None] | None = None,
    ):
        self.llm = llm
        self.workspace = workspace
        self.memory = memory
        self.max_steps = max_steps
        self.on_event = on_event

    async def run(self, task: str) -> AgentResult:
        started = time.perf_counter()
        tools = Workspace.tool_schemas()
        memory_tools: set[str] = set()
        if self.memory is not None:
            listed = (await self.memory.list_tools()).tools
            tools += [mcp_tool_schema(t) for t in listed]
            memory_tools = {t.name for t in listed}
        system = SYSTEM_PROMPT + (MEMORY_PROMPT if self.memory is not None else "")
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": task}]
        result = AgentResult(final_message=None, steps=0, finished=False)

        while result.steps < self.max_steps:
            turn = self.llm.complete(messages, tools)
            result.steps += 1
            result.prompt_tokens += turn.prompt_tokens
            result.completion_tokens += turn.completion_tokens
            message: dict[str, Any] = {"role": "assistant", "content": turn.content}
            if turn.tool_calls:
                message["tool_calls"] = [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                    for c in turn.tool_calls
                ]
            messages.append(message)
            if not turn.tool_calls:
                result.final_message, result.finished = turn.content, True
                break
            for call in turn.tool_calls:
                call_started = time.perf_counter()
                event = await self._execute(call, memory_tools)
                event.seconds = time.perf_counter() - call_started
                result.events.append(event)
                if self.on_event:
                    self.on_event(event)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": event.output})

        result.seconds = time.perf_counter() - started
        return result

    async def _execute(self, call: ToolCall, memory_tools: set[str]) -> ToolEvent:
        try:
            if call.name in Workspace.TOOL_NAMES:
                return ToolEvent(call.name, call.arguments, self.workspace.call(call.name, call.arguments), False)
            if call.name in memory_tools and self.memory is not None:
                response = await self.memory.call_tool(call.name, call.arguments)
                text = "\n".join(getattr(block, "text", "") for block in response.content)
                return ToolEvent(call.name, call.arguments, text, response.is_error)
            return ToolEvent(call.name, call.arguments, f"Error: unknown tool {call.name}", True)
        except (WorkspaceError, KeyError, TypeError) as exc:
            return ToolEvent(call.name, call.arguments, f"Error: {exc}", True)
