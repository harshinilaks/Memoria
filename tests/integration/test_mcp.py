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
        "remember", "recall", "search_memories", "supersede_memory", "forget_memory", "memory_history",
        "verify_memory", "search_transcripts",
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
    assert count == 8
    assert result.is_error and "Cannot reach the Memoria API" in text(result)


def test_verify_memory_and_search_transcripts(mcp: Callable[[], Client], client: TestClient) -> None:
    client.post("/api/v1/transcripts/events", json={
        "session_id": "earlier", "agent_id": "a", "repository_id": REPO,
        "events": [{"kind": "tool", "name": "run_tests", "content": "FAILED: totals must be in integer cents"}],
    })
    client.post("/api/v1/transcripts/events", json={
        "session_id": "elsewhere", "agent_id": "a", "repository_id": "other/repo",
        "events": [{"kind": "tool", "name": "run_tests", "content": "integer cents everywhere"}],
    })

    async def scenario() -> dict[str, str]:
        async with mcp() as c:
            stored = text(await c.call_tool("remember", {"content": "Totals use integer cents", "memory_type": "hypothesis"}))
            memory_id = stored.split()[2].rstrip(".")
            verified = text(await c.call_tool("verify_memory", {"memory_id": memory_id, "evidence": "test_totals passed"}))
            found = text(await c.call_tool("search_memories", {"query": "integer cents totals"}))
            transcripts = text(await c.call_tool("search_transcripts", {"query": "integer cents"}))
            nothing = text(await c.call_tool("search_transcripts", {"query": "kubernetes"}))
            return locals()

    r = run(scenario)
    assert r["verified"] == f"Verified memory {r['memory_id']} (fact)."
    assert "[fact] Totals use integer cents" in r["found"] and "verified" in r["found"]
    assert r["transcripts"].startswith("- session earlier #1 [tool run_tests]")
    assert "elsewhere" not in r["transcripts"]
    assert r["nothing"] == "No matching transcript events."


def test_core_memory_reaches_the_agent_without_a_tool_call(client: TestClient, tmp_path: Path) -> None:
    pinned = client.post("/api/v1/memories", json={
        "content": "Run tests with make test", "memory_type": "fact", "agent_id": "a", "session_id": "s", "repository_id": REPO,
    }).json()
    client.patch(f"/api/v1/memories/{pinned['id']}", json={"core": True})
    llm = ScriptedLLM(["done"])

    async def scenario() -> tuple[Any, str]:
        async with session("s2")() as memory:
            resource = await memory.read_resource("memoria://core")
            result = await CodingAgent(llm, Workspace(tmp_path), memory).run("task")
        return result, resource.contents[0].text

    result, resource = run(scenario)
    assert resource == "- [fact] Run tests with make test"
    assert result.core == resource
    assert "Core memory" in llm.requests[0][0]["content"] and resource in llm.requests[0][0]["content"]


def test_recall_cutoff_is_configurable(client: TestClient) -> None:
    for content in ["Refunds go through the refunds service", "The logo is blue and the font is Inter"]:
        client.post("/api/v1/memories", json={
            "content": content, "memory_type": "fact", "agent_id": "a", "session_id": "s", "repository_id": REPO,
        })

    def connect(gap: float | None) -> Client:
        config = ServerConfig(api_url="http://memoria", session_id="s", repository_id=REPO, recall_similarity_gap=gap)
        api = MemoriaClient("http://memoria", transport=httpx.ASGITransport(app=app))
        return Client(build_server(api, config))

    async def scenario() -> tuple[str, str]:
        async with connect(None) as c:
            everything = text(await c.call_tool("recall", {"query": "refunds service"}))
        async with connect(0.05) as c:
            cut = text(await c.call_tool("recall", {"query": "refunds service"}))
        return everything, cut

    everything, cut = run(scenario)
    assert "logo" in everything and "logo" not in cut and "Refunds" in cut


def test_server_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MEMORIA_RECALL_SIMILARITY_GAP", "off")
    monkeypatch.setenv("MEMORIA_RECALL_MIN_SIMILARITY", "0.4")
    monkeypatch.setenv("MEMORIA_CORE_TOKEN_BUDGET", "150")
    config = ServerConfig.from_env()
    assert config.recall_similarity_gap is None
    assert config.recall_min_similarity == 0.4
    assert config.core_token_budget == 150
    monkeypatch.delenv("MEMORIA_RECALL_SIMILARITY_GAP")
    assert ServerConfig.from_env().recall_similarity_gap == 0.1


def test_keyword_and_temporal_search(mcp: Callable[[], Client]) -> None:
    async def scenario() -> dict[str, str]:
        async with mcp() as c:
            for i in range(8):
                await c.call_tool("remember", {"content": f"general note {i} about the billing service"})
            await c.call_tool("remember", {"content": "ERR_QUOTA_7 means the tenant hit its daily cap"})
            keyword = text(await c.call_tool(
                "search_memories", {"query": "ERR_QUOTA_7", "top_k": 1, "keyword": True}
            ))
            recalled = text(await c.call_tool("recall", {"query": "ERR_QUOTA_7", "keyword": True}))
            temporal = text(await c.call_tool(
                "search_memories", {"query": "billing notes from this week", "temporal": True}
            ))
            return locals()

    r = run(scenario)
    assert "ERR_QUOTA_7" in r["keyword"] and "ERR_QUOTA_7" in r["recalled"]
    assert "billing service" in r["temporal"]
