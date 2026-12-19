"""Coding-agent benchmark: multi-session scenarios run with and without Memoria.

For each scenario, condition and repeat, every session runs as a new agent session (its
own MCP server and session ID) on the same working copy, in a fresh repository scope.
After each session, hidden checks decide success and the visible tests are run again.

Recorded per session: success, steps, tokens, wall time, memory-tool calls and latency,
and for each `recall`, how many recalled memories carry a needed lesson (precision),
how many needed lessons were recalled (lesson recall) and whether an outdated lesson was
recalled (stale).

`SimulatedAgent` is a deterministic stand-in for a model, for CI and for checking the
harness: it writes a correct solution when it knows every lesson the task needs and a
plausible wrong one otherwise, and it only knows what the task and `recall` tell it.
It never reads the code, so it measures whether memory delivers the lessons, not how
well a model rediscovers them.
"""

import json
import re
import shutil
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Callable, Sequence
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from typing import Any

from mcp import Client

from memoria.agent.llm import LLM, AssistantTurn, ToolCall
from memoria.agent.loop import AgentResult, CodingAgent, ToolEvent
from memoria.agent.workspace import Workspace
from memoria.benchmarks.metrics import latency_summary, mean
from memoria.benchmarks.scenarios import Scenario, SessionSpec, knows
from memoria.integrations.client import MemoriaClient
from memoria.retrieval.tokens import CharacterTokenCounter, TokenCounter

MEMORY_TOOLS = {"remember", "recall", "search_memories", "supersede_memory", "forget_memory", "memory_history"}
CONDITIONS = ("memory", "no-memory")
AGENT_ID = "memoria-bench"

# (repository_id, session_id) -> an MCP client connected to a new memory server
MemoryConnector = Callable[[str, str], AbstractAsyncContextManager[Client]]
# (scenario, session index) -> the model for that session
LLMFactory = Callable[[Scenario, int], LLM]


class SimulatedAgent:
    """Deterministic agent for one session. Token counts are estimated from the messages
    and tool definitions it is sent, as an API would bill them."""

    def __init__(self, scenario: Scenario, session: int, counter: TokenCounter | None = None):
        self.scenario = scenario
        self.spec = scenario.sessions[session]
        self.counter = counter or CharacterTokenCounter()
        self.stage = "start"
        self.pending: list[ToolCall] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> AssistantTurn:
        turn = self._next(messages, {t["function"]["name"] for t in tools})
        turn.prompt_tokens = self.counter.count(json.dumps(messages) + json.dumps(tools))
        turn.completion_tokens = self.counter.count(
            turn.content or json.dumps([[c.name, c.arguments] for c in turn.tool_calls])
        )
        return turn

    def _calls(self, *calls: tuple[str, dict[str, Any]]) -> AssistantTurn:
        return AssistantTurn(None, [ToolCall(f"sim_{self.stage}_{i}", n, a) for i, (n, a) in enumerate(calls)])

    def _next(self, messages: list[dict[str, Any]], tools: set[str]) -> AssistantTurn:
        memory = "recall" in tools
        if self.stage == "start":
            self.stage = "recalled"
            if memory:
                return self._calls(("recall", {"query": self.spec.task}))
        if self.stage == "recalled":
            self.stage = "written"
            recalled = "\n".join(_tool_outputs(messages, "recall"))
            ready = all(knows(self.scenario, n, self.spec.task, recalled) for n in self.spec.needs)
            files = self.spec.reference if ready or self.spec.naive is None else self.spec.naive
            return self._calls(*(("write_file", {"path": p, "content": c}) for p, c in files.items()))
        if self.stage == "written":
            self.stage = "tested"
            return self._calls(("run_tests", {}))
        lessons = [self.scenario.lesson(n) for n in self.spec.teaches] if memory else []
        if self.stage == "tested":
            self.stage = "searched"
            searches = [l for l in lessons if l.replaces]
            if searches:
                return self._calls(*(
                    ("search_memories", {"query": self.scenario.lesson(l.replaces).text}) for l in searches
                ))
        if self.stage == "searched":
            self.stage = "remembered"
            found = "\n".join(_tool_outputs(messages, "search_memories"))
            calls = []
            for lesson in lessons:
                old = lesson.replaces and _find_memory_id(found, self.scenario.lesson(lesson.replaces).pattern)
                if old:
                    calls.append(("supersede_memory", {"memory_id": old, "new_content": lesson.text}))
                else:
                    calls.append(("remember", {"content": lesson.text, "memory_type": lesson.memory_type}))
            if calls:
                return self._calls(*calls)
        return AssistantTurn("Done: wrote the change and ran the tests.")


def _tool_outputs(messages: list[dict[str, Any]], name: str) -> list[str]:
    ids = {
        call["id"]
        for m in messages
        if m["role"] == "assistant"
        for call in m.get("tool_calls") or []
        if call["function"]["name"] == name
    }
    return [m["content"] for m in messages if m["role"] == "tool" and m["tool_call_id"] in ids]


def _find_memory_id(search_output: str, pattern: str) -> str | None:
    for line in search_output.splitlines():
        match = re.match(r"- ([0-9a-f-]{36}) \[\w+\] (.*)", line)
        if match and re.search(pattern, match.group(2), re.IGNORECASE):
            return match.group(1)
    return None


def simulated_llm(counter: TokenCounter | None = None) -> LLMFactory:
    return lambda scenario, session: SimulatedAgent(scenario, session, counter)


def write_files(root: Path, files: dict[str, str]) -> None:
    for path, content in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(content)


def run_hidden_check(workspace: Path, check: str, timeout: float = 120) -> tuple[bool, str]:
    """Run `check` against a copy of the workspace, so the agent never sees it."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "repo"
        shutil.copytree(workspace, repo, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        (repo / "_hidden_checks").mkdir()
        (repo / "_hidden_checks" / "test_hidden.py").write_text(check)
        try:
            result = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "_hidden_checks/test_hidden.py"],
                cwd=repo, capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return False, "hidden checks timed out"
        return result.returncode == 0, (result.stdout + result.stderr)[-2000:]


def recalled_lines(output: str) -> list[str]:
    return [line for line in output.splitlines() if line.startswith("- [")]


def session_metrics(
    scenario: Scenario,
    index: int,
    result: AgentResult,
    success: bool,
    visible_tests: bool,
    counter: TokenCounter,
) -> dict[str, Any]:
    spec: SessionSpec = scenario.sessions[index]
    needed = [scenario.lesson(n) for n in spec.needs]
    # Lessons made outdated by a lesson taught in an earlier session.
    taught_before = {n for s in scenario.sessions[:index] for n in s.teaches}
    outdated = [l for l in scenario.lessons if any(scenario.lesson(t).replaces == l.name for t in taught_before)]

    recalls = [e for e in result.events if e.name == "recall" and not e.is_error]
    recall_text = "\n".join(e.output for e in recalls)
    lines = [line for e in recalls for line in recalled_lines(e.output)]
    memory_events = [e for e in result.events if e.name in MEMORY_TOOLS]
    return {
        "scenario": scenario.name,
        "session": index + 1,
        "depends_on_memory": bool(spec.needs),
        "success": success,
        "visible_tests_pass": visible_tests,
        "finished": result.finished,
        "steps": result.steps,
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "seconds": result.seconds,
        "tool_calls": len(result.events),
        "tool_errors": sum(e.is_error for e in result.events),
        "memory_calls": {name: sum(e.name == name for e in memory_events) for name in sorted({e.name for e in memory_events})},
        "memory_seconds": [e.seconds for e in memory_events],
        "recalled_memories": len(lines),
        "recalled_tokens": counter.count(recall_text) if recall_text else 0,
        "recall_precision": (
            sum(any(l.found_in(line) for l in needed) for line in lines) / len(lines) if needed and lines else None
        ),
        "lesson_recall": (
            sum(l.found_in(recall_text) for l in needed) / len(needed) if needed and recalls else (0.0 if needed else None)
        ),
        "stale_recalled": any(l.found_in(recall_text) for l in outdated) if outdated and recalls else None,
        "stored": [e.arguments.get("content") or e.arguments.get("new_content") for e in memory_events
                   if e.name in ("remember", "supersede_memory") and not e.is_error],
        "final_message": result.final_message,
    }


async def seed_memories(api: MemoriaClient, scenario: Scenario, repository_id: str) -> None:
    for content in scenario.distractors:
        await api.create(content=content, memory_type="fact", agent_id=AGENT_ID, session_id="bench-seed",
                         repository_id=repository_id)
    for content in scenario.other_repository:
        await api.create(content=content, memory_type="fact", agent_id=AGENT_ID, session_id="bench-seed",
                         repository_id=f"{repository_id}-other")


async def run_scenario(
    scenario: Scenario,
    condition: str,
    llm_factory: LLMFactory,
    connect: MemoryConnector | None,
    repository_id: str,
    max_steps: int = 25,
    counter: TokenCounter | None = None,
    on_event: Callable[[ToolEvent], None] | None = None,
) -> list[dict[str, Any]]:
    counter = counter or CharacterTokenCounter()
    sessions = []
    with tempfile.TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        write_files(workspace, scenario.files)
        for index, spec in enumerate(scenario.sessions):
            llm = llm_factory(scenario, index)
            session_id = f"{repository_id}/s{index + 1}"
            if condition == "memory":
                assert connect is not None
                async with connect(repository_id, session_id) as memory:
                    result = await CodingAgent(llm, Workspace(workspace), memory, max_steps, on_event).run(spec.task)
            else:
                result = await CodingAgent(llm, Workspace(workspace), None, max_steps, on_event).run(spec.task)
            success, _ = run_hidden_check(workspace, spec.check)
            visible = Workspace(workspace).run_tests().startswith("Exit code 0")
            sessions.append(session_metrics(scenario, index, result, success, visible, counter) | {
                "condition": condition
            })
    return sessions


def summarize(sessions: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def values(key: str, subset: Sequence[dict[str, Any]] = sessions) -> list[float]:
        return [float(s[key]) for s in subset if s[key] is not None]

    dependent = [s for s in sessions if s["depends_on_memory"]]
    runs: dict[tuple[str, int], list[bool]] = {}
    for s in sessions:
        runs.setdefault((s["scenario"], s["repeat"]), []).append(s["success"])
    return {
        "sessions": len(sessions),
        "success_rate": mean(values("success")),
        "dependent_success_rate": mean(values("success", dependent)),
        "scenario_success_rate": mean([float(all(r)) for r in runs.values()]),
        "visible_tests_pass_rate": mean(values("visible_tests_pass")),
        "mean_steps": mean(values("steps")),
        "mean_prompt_tokens": mean(values("prompt_tokens")),
        "mean_completion_tokens": mean(values("completion_tokens")),
        "mean_seconds": mean(values("seconds")),
        "recall_precision": mean(values("recall_precision", dependent)),
        "lesson_recall": mean(values("lesson_recall", dependent)),
        "stale_recall_rate": mean(values("stale_recalled")),
        "mean_recalled_tokens": mean(values("recalled_tokens", dependent)),
        "memory_tool_latency": latency_summary([t for s in sessions for t in s["memory_seconds"]]),
    }


async def run_agent_benchmark(
    scenarios: Sequence[Scenario],
    llm_factory: LLMFactory,
    connect: MemoryConnector | None,
    api: MemoriaClient | None,
    conditions: Sequence[str] = CONDITIONS,
    repeats: int = 1,
    max_steps: int = 25,
    counter: TokenCounter | None = None,
    run_id: str | None = None,
    on_session: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """`connect` and `api` are only needed for the `memory` condition."""
    run_id = run_id or uuid.uuid4().hex[:8]
    sessions: list[dict[str, Any]] = []
    for scenario in scenarios:
        for condition in conditions:
            for repeat in range(1, repeats + 1):
                repository_id = f"bench/{run_id}/{scenario.name}/{condition}/{repeat}"
                if condition == "memory":
                    assert api is not None, "the memory condition needs the Memoria API"
                    await seed_memories(api, scenario, repository_id)
                for session in await run_scenario(
                    scenario, condition, llm_factory, connect, repository_id, max_steps, counter
                ):
                    session["repeat"] = repeat
                    sessions.append(session)
                    if on_session:
                        on_session(session)
    return {
        "benchmark": "agent",
        "settings": {
            "run_id": run_id,
            "scenarios": [s.name for s in scenarios],
            "conditions": list(conditions),
            "repeats": repeats,
            "max_steps": max_steps,
            "token_counter": (counter or CharacterTokenCounter()).name,
        },
        "conditions": {c: summarize([s for s in sessions if s["condition"] == c]) for c in conditions},
        "sessions": sessions,
    }
