"""MCP server exposing Memoria as memory tools for agents.

It is a thin client of the REST API: namespace scoping, deduplication, contradiction
detection and context-budget selection all happen in the API. Each server process is one
agent session, scoped to one repository (`MEMORIA_REPOSITORY_ID`) so a model cannot read or
write another repository's memories by passing a different ID. MCP clients start it over
stdio, for example:

    MEMORIA_API_URL=http://localhost:8000 MEMORIA_REPOSITORY_ID=acme/shop memoria-mcp
"""

import logging
import os
import uuid
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Optional

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import Field

from memoria.integrations.client import MemoriaAPIError, MemoriaClient

MemoryTypeName = Literal["fact", "decision", "observation", "hypothesis"]
StrategyName = Literal["hybrid", "similarity", "recency"]

INSTRUCTIONS = """Memoria is persistent memory shared across your sessions.
- At the start of a task, call `recall` with the task description.
- When you learn something a future session would need (a convention, a decision and its
  reason, a verified fact about the code, a gotcha), call `remember`. Store durable
  knowledge, not task progress. Use `hypothesis` for anything unverified.
- If `remember` reports a contradiction and the older memory is wrong, call
  `supersede_memory` on it. Use `forget_memory` for memories that are simply wrong.
- `recall` returns a context block without IDs; use `search_memories` to get IDs."""


@dataclass
class ServerConfig:
    api_url: str = "http://localhost:8000"
    agent_id: str = "mcp-agent"
    session_id: str = field(default_factory=lambda: f"mcp-{uuid.uuid4().hex[:12]}")
    repository_id: Optional[str] = None
    token_budget: int = 2000

    @classmethod
    def from_env(cls) -> "ServerConfig":
        config = cls(
            api_url=os.environ.get("MEMORIA_API_URL", cls.api_url),
            agent_id=os.environ.get("MEMORIA_AGENT_ID", cls.agent_id),
            repository_id=os.environ.get("MEMORIA_REPOSITORY_ID") or None,
            token_budget=int(os.environ.get("MEMORIA_TOKEN_BUDGET", cls.token_budget)),
        )
        if session_id := os.environ.get("MEMORIA_SESSION_ID"):
            config.session_id = session_id
        return config


def build_server(client: MemoriaClient, config: ServerConfig) -> MCPServer:
    server = MCPServer("memoria", instructions=INSTRUCTIONS)

    async def call(method: Any, *args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return await method(*args, **kwargs)
        except MemoriaAPIError as exc:
            raise ToolError(str(exc)) from exc

    @server.tool()
    async def remember(
        content: Annotated[str, Field(description="One self-contained piece of knowledge.")],
        memory_type: Annotated[
            MemoryTypeName,
            Field(description="fact: verified; decision: a choice and why; observation: something seen; hypothesis: unverified."),
        ] = "fact",
        importance: Annotated[Optional[float], Field(ge=0, le=1, description="0-1; defaults by type.")] = None,
        source: Annotated[Optional[str], Field(description="Where it came from, e.g. read_file:app.py.")] = None,
    ) -> str:
        """Store a memory for future sessions. Near-duplicates are merged into the existing
        memory; possible contradictions are reported but not changed."""
        body = {
            "content": content,
            "memory_type": memory_type,
            "agent_id": config.agent_id,
            "session_id": config.session_id,
            "repository_id": config.repository_id,
            "importance_score": importance,
            "source": source,
        }
        memory = await call(client.create, **{k: v for k, v in body.items() if v is not None})
        if memory["deduplicated"]:
            lines = [f"Already known: merged into memory {memory['id']} (reinforcement count {memory['reinforcement_count']})."]
        else:
            lines = [f"Stored memory {memory['id']}."]
        if memory["conflicts"]:
            lines.append("Possible contradictions (unchanged; supersede the outdated one if needed):")
            lines += [
                f"- {c['memory']['id']} [{c['memory']['memory_type']}] {c['memory']['content']} "
                f"({', '.join(c['reasons'])}; similarity {c['similarity']:.2f})"
                for c in memory["conflicts"]
            ]
        return "\n".join(lines)

    @server.tool()
    async def recall(
        query: Annotated[str, Field(description="What you need to know, e.g. the task description.")],
        token_budget: Annotated[Optional[int], Field(ge=1, le=100_000, description="Maximum tokens to return.")] = None,
        strategy: StrategyName = "hybrid",
    ) -> str:
        """Relevant memories from earlier sessions as a context block that fits the token
        budget, with near-repeats left out."""
        body = {
            "query": query,
            "token_budget": token_budget or config.token_budget,
            "strategy": strategy,
            "repository_id": config.repository_id,
        }
        result = await call(client.context, **{k: v for k, v in body.items() if v is not None})
        return result["context"] or "No relevant memories."

    @server.tool()
    async def search_memories(
        query: Annotated[Optional[str], Field(description="Required unless strategy is recency.")] = None,
        top_k: Annotated[int, Field(ge=1, le=50)] = 5,
        strategy: StrategyName = "hybrid",
        memory_type: Optional[MemoryTypeName] = None,
    ) -> str:
        """Ranked memories with their IDs, for superseding or forgetting them."""
        body = {
            "query": query,
            "top_k": top_k,
            "strategy": strategy,
            "memory_type": memory_type,
            "repository_id": config.repository_id,
        }
        result = await call(client.search, **{k: v for k, v in body.items() if v is not None})
        if not result["results"]:
            return "No matching memories."
        return "\n".join(
            f"- {r['memory']['id']} [{r['memory']['memory_type']}] {r['memory']['content']} (score {r['score']:.2f})"
            for r in result["results"]
        )

    @server.tool()
    async def supersede_memory(
        memory_id: str,
        new_content: Annotated[str, Field(description="The corrected memory.")],
        memory_type: Annotated[Optional[MemoryTypeName], Field(description="Defaults to the old memory's type.")] = None,
    ) -> str:
        """Replace an outdated memory with a corrected one. The old one is kept in history
        but no longer recalled."""
        body = {"content": new_content, "agent_id": config.agent_id, "session_id": config.session_id}
        if memory_type:
            body["memory_type"] = memory_type
        result = await call(client.supersede, memory_id, **body)
        return f"Memory {result['superseded']['id']} superseded by {result['replacement']['id']}."

    @server.tool()
    async def forget_memory(memory_id: str) -> str:
        """Archive a memory that is wrong or no longer useful. It is hidden, not deleted."""
        await call(client.archive, memory_id)
        return f"Archived memory {memory_id}."

    @server.tool()
    async def memory_history(memory_id: str) -> str:
        """The versions of a memory: what it replaced and what replaced it."""
        result = await call(client.history, memory_id)

        def line(m: dict[str, Any]) -> str:
            return f"- {m['id']} ({m['status']}, {m['updated_at'][:10]}) {m['content']}"

        lines = ["Current:", line(result["memory"])]
        if result["newer"]:
            lines += ["Newer versions:", *map(line, result["newer"])]
        if result["older"]:
            lines += ["Older versions:", *map(line, result["older"])]
        return "\n".join(lines)

    return server


def main() -> None:
    # stderr is shown by MCP clients; keep per-request logs out of it.
    for name in ("httpx", "mcp"):
        logging.getLogger(name).setLevel(logging.WARNING)
    config = ServerConfig.from_env()
    build_server(MemoriaClient(config.api_url), config).run("stdio")


if __name__ == "__main__":
    main()
