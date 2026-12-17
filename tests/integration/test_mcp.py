import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import anyio
import httpx
import pytest
from fastapi.testclient import TestClient
from mcp import Client, StdioServerParameters

from memoria.agent.llm import ScriptedLLM
from memoria.agent.loop import CodingAgent
from memoria.agent.workspace import Workspace
from memoria.integrations.client import MemoriaClient
from memoria.integrations.mcp_server import ServerConfig, build_server
from memoria.main import app

REPO = "acme/shop"


def session(session_id: str, repository_id: str = REPO) -> Callable[[], Client]:
    """A new MCP server and client for one agent session, sharing only the API."""

    def connect() -> Client:
        transport = httpx.ASGITransport(app=app)
        config = ServerConfig(api_url="http://memoria", session_id=session_id, repository_id=repository_id)
        return Client(build_server(MemoriaClient("http://memoria", transport=transport), config))

    return connect


def run(test: Callable[[], Awaitable[Any]]) -> Any:
    return anyio.run(test)


def text(result: Any) -> str:
    return "\n".join(block.text for block in result.content)


@pytest.fixture()
def mcp(client: TestClient) -> Callable[[], Client]:
    return session("session-1")


def test_lists_memory_tools(mcp: Callable[[], Client]) -> None:
    async def scenario() -> dict[str, set[str]]:
        async with mcp() as c:
            return {t.name: set(t.input_schema["properties"]) for t in (await c.list_tools()).tools}

    tools = run(scenario)
    assert set(tools) == {
        "remember", "recall", "search_memories", "supersede_memory", "forget_memory", "memory_history"
    }
    assert not any("repository_id" in params for params in tools.values())


def test_remember_stores_with_session_and_repository(mcp: Callable[[], Client], client: TestClient) -> None:
    async def scenario() -> str:
        async with mcp() as c:
            return text(await c.call_tool("remember", {"content": "Prices are integer cents", "memory_type": "fact"}))

    output = run(scenario)
    assert output.startswith("Stored memory ")
    memory = client.get(f"/api/v1/memories/{output.split()[2].rstrip('.')}").json()
    assert memory["session_id"] == "session-1"
    assert memory["repository_id"] == REPO
    assert memory["agent_id"] == "mcp-agent"


def test_remember_reports_duplicates_and_conflicts(mcp: Callable[[], Client]) -> None:
    async def scenario() -> tuple[str, str]:
        async with mcp() as c:
            await c.call_tool("remember", {"content": "The API listens on port 8000"})
            duplicate = text(await c.call_tool("remember", {"content": "The API listens on port 8000"}))
            conflict = text(await c.call_tool("remember", {"content": "The API listens on port 9000"}))
            return duplicate, conflict

    duplicate, conflict = run(scenario)
    assert duplicate.startswith("Already known: merged into memory")
    assert "Possible contradictions" in conflict
    assert "port 8000" in conflict and "different_numbers" in conflict


def test_recall_in_a_later_session(client: TestClient) -> None:
    async def scenario() -> tuple[str, str]:
        async with session("session-1")() as c:
            await c.call_tool("remember", {"content": "Deploys run through the release workflow"})
        async with session("session-2")() as c:
            found = text(await c.call_tool("recall", {"query": "how do deploys run?"}))
        async with session("session-3", "other/repo")() as c:
            other_repo = text(await c.call_tool("recall", {"query": "deploys"}))
        return found, other_repo

    found, other_repo = run(scenario)
    assert found == "- [fact] Deploys run through the release workflow"
    assert other_repo == "No relevant memories."


def test_recall_respects_token_budget(mcp: Callable[[], Client]) -> None:
    async def scenario() -> str:
        async with mcp() as c:
            for i in range(5):
                await c.call_tool("remember", {"content": f"Service {i} owns queue number {i} for billing events"})
            return text(await c.call_tool("recall", {"query": "billing queue", "token_budget": 30}))

    lines = run(scenario).splitlines()
    assert 1 <= len(lines) < 5


def test_search_supersede_history_and_forget(mcp: Callable[[], Client]) -> None:
    async def scenario() -> dict[str, str]:
        async with mcp() as c:
            await c.call_tool("remember", {"content": "CI runs on Jenkins"})
            found = text(await c.call_tool("search_memories", {"query": "which CI runs"}))
            old_id = found.split()[1]
            superseded = text(await c.call_tool(
                "supersede_memory", {"memory_id": old_id, "new_content": "CI runs on GitHub Actions"}
            ))
            new_id = superseded.split()[-1].rstrip(".")
            history = text(await c.call_tool("memory_history", {"memory_id": new_id}))
            recalled = text(await c.call_tool("recall", {"query": "CI"}))
            forgotten = text(await c.call_tool("forget_memory", {"memory_id": new_id}))
            after = text(await c.call_tool("search_memories", {"query": "CI runs"}))
            return locals()

    r = run(scenario)
    assert "[fact] CI runs on Jenkins" in r["found"]
    assert r["superseded"].startswith(f"Memory {r['old_id']} superseded by ")
    assert "Older versions:" in r["history"] and "superseded" in r["history"]
    assert r["recalled"] == "- [fact] CI runs on GitHub Actions"
    assert r["forgotten"] == f"Archived memory {r['new_id']}."
    assert r["after"] == "No matching memories."


def test_api_errors_become_tool_errors(mcp: Callable[[], Client]) -> None:
    async def scenario() -> list[Any]:
        async with mcp() as c:
            return [
                await c.call_tool("forget_memory", {"memory_id": "00000000-0000-0000-0000-000000000000"}),
                await c.call_tool("search_memories", {"strategy": "hybrid"}),
            ]

    missing, no_query = run(scenario)
    assert missing.is_error and "404" in text(missing)
    assert no_query.is_error and "422" in text(no_query)


def test_coding_agent_reuses_memory_across_sessions(client: TestClient, tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("hello")
    lesson = "Run the test suite with python -m pytest from the repository root"

    async def scenario() -> tuple[Any, Any]:
        async with session("agent-1")() as memory:
            first = await CodingAgent(ScriptedLLM([
                [("recall", {"query": "fix the tests"})],
                [("read_file", {"path": "notes.txt"})],
                [("remember", {"content": lesson, "memory_type": "fact"})],
                "done",
            ]), Workspace(tmp_path), memory).run("fix the tests")
        async with session("agent-2")() as memory:
            second = await CodingAgent(ScriptedLLM([
                [("recall", {"query": "how do I run the test suite?"})],
                "done",
            ]), Workspace(tmp_path), memory).run("add a test")
        return first, second

    first, second = run(scenario)
    assert first.finished and second.finished
    assert [e.name for e in first.events] == ["recall", "read_file", "remember"]
    assert first.events[0].output == "No relevant memories."
    assert first.events[1].output == "hello"
    assert second.events[0].output == f"- [fact] {lesson}"


def test_stdio_server_reports_unreachable_api() -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "memoria.integrations.mcp_server"],
        env={"MEMORIA_API_URL": "http://127.0.0.1:9"},
    )

    async def scenario() -> tuple[int, Any]:
        async with Client(params) as c:
            tools = (await c.list_tools()).tools
            return len(tools), await c.call_tool("recall", {"query": "anything"})

    count, result = run(scenario)
    assert count == 6
    assert result.is_error and "Cannot reach the Memoria API" in text(result)
