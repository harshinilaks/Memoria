"""Turn an agent session into transcript events for the Memoria API."""

import json
from typing import Any

from memoria.agent.loop import AgentResult
from memoria.integrations.client import MemoriaClient

MAX_EVENT_CHARS = 20_000


def _clip(text: str) -> str:
    return text if len(text) <= MAX_EVENT_CHARS else text[:MAX_EVENT_CHARS] + "\n... (truncated)"


def transcript_events(task: str, result: AgentResult) -> list[dict[str, Any]]:
    """The task, each tool call with its arguments and output, and the final message."""
    events: list[dict[str, Any]] = [{"kind": "task", "content": _clip(task)}]
    for event in result.events:
        arguments = json.dumps(event.arguments, ensure_ascii=False)
        events.append({
            "kind": "tool",
            "name": event.name,
            "content": _clip(f"{arguments}\n{event.output}"),
            "is_error": event.is_error,
            "metadata": {"seconds": round(event.seconds, 4)},
        })
    final = result.final_message or "(stopped: step limit reached)"
    events.append({"kind": "message", "content": _clip(final), "metadata": {"steps": result.steps}})
    return events


async def record_transcript(
    api: MemoriaClient,
    task: str,
    result: AgentResult,
    *,
    session_id: str,
    agent_id: str,
    repository_id: str | None,
) -> None:
    events = transcript_events(task, result)
    for start in range(0, len(events), 500):
        await api.append_transcript(
            session_id=session_id,
            agent_id=agent_id,
            repository_id=repository_id,
            events=events[start : start + 500],
        )
