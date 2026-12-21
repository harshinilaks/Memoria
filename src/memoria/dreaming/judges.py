"""Judges review a session transcript against the current memories."""

import json
import re
from typing import Any

from memoria.agent.llm import LLM
from memoria.dreaming.dreamer import ACTIONS, Proposal

MAX_EVENT_CHARS = 1500
MAX_TRANSCRIPT_CHARS = 24_000

JUDGE_PROMPT = """You maintain the long-term memory of a coding agent. You are given the \
transcript of one of its sessions (tasks, tool calls, tool output such as test results) and \
the memories currently stored for the repository.

Check the memories against what the transcript shows actually happened. Propose a change \
only when the transcript gives concrete evidence:
- supersede: a memory is wrong or outdated; give the corrected content.
- create: the session established a durable lesson a future session would need (a \
convention, a gotcha, a verified fact about the code) that no memory holds. Never store \
task progress.
- verify: the transcript confirms a memory (e.g. a test passed because of it).
- archive: a memory is wrong and there is nothing to replace it with.

Answer with JSON only: {"proposals": [{"action": "...", "memory_id": "... (not for create)", \
"content": "... (supersede/create)", "memory_type": "fact|decision|observation|hypothesis", \
"evidence": "the transcript event (#seq) and what it shows", "reason": "..."}]}. \
Return {"proposals": []} if nothing needs to change."""


def render_events(events: list[dict[str, Any]], limit: int = MAX_TRANSCRIPT_CHARS) -> str:
    lines = []
    for e in events:
        label = e["kind"] + (f" {e['name']}" if e.get("name") else "") + (" ERROR" if e.get("is_error") else "")
        content = e["content"] if len(e["content"]) <= MAX_EVENT_CHARS else e["content"][:MAX_EVENT_CHARS] + " ..."
        lines.append(f"#{e['seq']} [{label}] {content}")
    text = "\n".join(lines)
    return text if len(text) <= limit else text[-limit:]


def render_memories(memories: list[dict[str, Any]]) -> str:
    return "\n".join(
        f"- {m['id']} [{m['memory_type']}{', verified' if m.get('verified_at') else ''}] {m['content']}"
        for m in memories
    ) or "(none)"


def parse_proposals(text: str | None) -> list[Proposal]:
    """Proposals from a model's answer; anything malformed is dropped."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    proposals = []
    for item in data.get("proposals", []) if isinstance(data, dict) else []:
        if not isinstance(item, dict) or item.get("action") not in ACTIONS:
            continue
        proposals.append(Proposal(
            action=item["action"],
            reason=str(item.get("reason") or ""),
            memory_id=item.get("memory_id") or None,
            content=item.get("content") or None,
            memory_type=item.get("memory_type") if item.get("memory_type") in
            ("fact", "decision", "observation", "hypothesis") else "fact",
            evidence=item.get("evidence") or None,
        ))
    return proposals


class LLMJudge:
    def __init__(self, llm: LLM, name: str = "llm"):
        self.llm = llm
        self.name = name

    def review(self, events: list[dict[str, Any]], memories: list[dict[str, Any]]) -> list[Proposal]:
        messages = [
            {"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": f"Memories:\n{render_memories(memories)}\n\nTranscript:\n{render_events(events)}"},
        ]
        return parse_proposals(self.llm.complete(messages, []).content)
