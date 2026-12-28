"""MCP server exposing Memoria as memory tools for agents.

It is a thin client of the REST API: namespace scoping, deduplication, contradiction
detection and context-budget selection all happen in the API. The repository's core
memory is fetched once at startup and included in the server instructions (and is
readable as the `memoria://core` resource), so it reaches the agent without a tool call. Each server process is one
agent session, scoped to one repository (`MEMORIA_REPOSITORY_ID`) so a model cannot read or
write another repository's memories by passing a different ID. MCP clients start it over
stdio, for example:

    MEMORIA_API_URL=http://localhost:8000 MEMORIA_REPOSITORY_ID=acme/shop memoria-mcp
"""

import asyncio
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
KEYWORD = Field(description="Also match exact words, e.g. a function name or error code.")
TEMPORAL = Field(description="Favour memories from a time the query names, e.g. 'last week', 'in March'.")

INSTRUCTIONS = """Memoria is persistent memory shared across your sessions.
- At the start of a task, call `recall` with the task description.
- When you learn something a future session would need (a convention, a decision and its
  reason, a verified fact about the code, a gotcha), call `remember`. Store durable
  knowledge, not task progress. Use `hypothesis` for anything unverified.
- If `remember` reports a contradiction and the older memory is wrong, call
  `supersede_memory` on it. Use `forget_memory` for memories that are simply wrong.
- `recall` returns a context block without IDs; use `search_memories` to get IDs.
- When you confirm a memory (e.g. a test passes because of it), call `verify_memory` with
  the evidence. `search_transcripts` finds what happened in earlier sessions; use it to
  check a memory you doubt before relying on it."""

CORE_HEADER = "Core memory for this repository (most-used knowledge, loaded at session start):"


@dataclass
class ServerConfig:
    api_url: str = "http://localhost:8000"
    agent_id: str = "mcp-agent"
    session_id: str = field(default_factory=lambda: f"mcp-{uuid.uuid4().hex[:12]}")
    repository_id: Optional[str] = None
    token_budget: int = 2000
    # Relevance cutoff for `recall`: drop memories whose similarity is more than this below
    # the best match's (see the retrieval benchmark), and/or below an absolute minimum.
    recall_similarity_gap: Optional[float] = 0.1
    recall_min_similarity: Optional[float] = None
    core_token_budget: Optional[int] = None  # None: the API's CORE_TOKEN_BUDGET

    @classmethod
    def from_env(cls) -> "ServerConfig":
        def optional_float(name: str, default: Optional[float]) -> Optional[float]:
            value = os.environ.get(name)
            if value is None:
                return default
            return None if value.strip().lower() in ("", "none", "off") else float(value)

        core_budget = os.environ.get("MEMORIA_CORE_TOKEN_BUDGET")
        config = cls(
            api_url=os.environ.get("MEMORIA_API_URL", cls.api_url),
            agent_id=os.environ.get("MEMORIA_AGENT_ID", cls.agent_id),
            repository_id=os.environ.get("MEMORIA_REPOSITORY_ID") or None,
            token_budget=int(os.environ.get("MEMORIA_TOKEN_BUDGET", cls.token_budget)),
            recall_similarity_gap=optional_float("MEMORIA_RECALL_SIMILARITY_GAP", cls.recall_similarity_gap),
            recall_min_similarity=optional_float("MEMORIA_RECALL_MIN_SIMILARITY", cls.recall_min_similarity),
            core_token_budget=int(core_budget) if core_budget else None,
        )
        if session_id := os.environ.get("MEMORIA_SESSION_ID"):
            config.session_id = session_id
        return config


async def fetch_core(client: MemoriaClient, config: ServerConfig) -> str:
    """The repository's core memory block, or "" if there is none or the API is down."""
    try:
        result = await client.core(config.repository_id, config.core_token_budget)
    except MemoriaAPIError:
        return ""
    return result["context"]


def build_server(client: MemoriaClient, config: ServerConfig, core: str = "") -> MCPServer:
    instructions = INSTRUCTIONS + (f"\n\n{CORE_HEADER}\n{core}" if core else "")
    server = MCPServer("memoria", instructions=instructions)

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
        keyword: Annotated[bool, KEYWORD] = False,
    ) -> str:
        """Relevant memories from earlier sessions as a context block that fits the token
        budget, with near-repeats left out."""
        body = {
            "query": query,
            "keyword": keyword if strategy != "recency" else None,
            "token_budget": token_budget or config.token_budget,
            "strategy": strategy,
            "repository_id": config.repository_id,
            "similarity_gap": config.recall_similarity_gap,
            "min_similarity": config.recall_min_similarity,
        }
        result = await call(client.context, **{k: v for k, v in body.items() if v is not None})
        return result["context"] or "No relevant memories."

    @server.tool()
    async def search_memories(
        query: Annotated[Optional[str], Field(description="Required unless strategy is recency.")] = None,
        top_k: Annotated[int, Field(ge=1, le=50)] = 5,
        strategy: StrategyName = "hybrid",
        memory_type: Optional[MemoryTypeName] = None,
        keyword: Annotated[bool, KEYWORD] = False,
        temporal: Annotated[bool, TEMPORAL] = False,
    ) -> str:
        """Ranked memories with their IDs, for superseding or forgetting them."""
        body = {
            "query": query,
            "keyword": keyword if strategy != "recency" else None,
            "temporal": temporal,
            "top_k": top_k,
            "strategy": strategy,
            "memory_type": memory_type,
            "repository_id": config.repository_id,
        }
        result = await call(client.search, **{k: v for k, v in body.items() if v is not None})
        if not result["results"]:
            return "No matching memories."
        return "\n".join(
            f"- {r['memory']['id']} [{r['memory']['memory_type']}] {r['memory']['content']} "
            f"(score {r['score']:.2f}{', verified' if r['memory']['verified_at'] else ''})"
            for r in result["results"]
        )

    @server.tool()
    async def supersede_memory(
        memory_id: str,
        new_content: Annotated[str, Field(description="The corrected memory.")],
        memory_type: Annotated[Optional[MemoryTypeName], Field(description="Defaults to the old memory's type.")] = None,
        evidence: Annotated[
            Optional[str], Field(description="How you know the correction is right, e.g. a test result.")
        ] = None,
    ) -> str:
        """Replace an outdated memory with a corrected one. The old one is kept in history
        but no longer recalled. Giving evidence marks the correction as verified."""
        body: dict[str, Any] = {"content": new_content, "agent_id": config.agent_id, "session_id": config.session_id}
        if memory_type:
            body["memory_type"] = memory_type
        if evidence:
            body |= {"evidence": evidence, "verified": True}
        result = await call(client.supersede, memory_id, **body)
        return f"Memory {result['superseded']['id']} superseded by {result['replacement']['id']}."

    @server.tool()
    async def verify_memory(
        memory_id: str,
        evidence: Annotated[str, Field(description="How it was confirmed, e.g. 'test_tax passed in this session'.")],
    ) -> str:
        """Record that a memory was confirmed. A verified hypothesis becomes a fact, and
        verified memories are shown as such when recalled."""
        memory = await call(client.verify, memory_id, evidence=evidence)
        return f"Verified memory {memory['id']} ({memory['memory_type']})."

    @server.tool()
    async def search_transcripts(
        query: Annotated[str, Field(description="Words to look for in earlier sessions' tool calls and output.")],
        limit: Annotated[int, Field(ge=1, le=20)] = 5,
    ) -> str:
        """Search what actually happened in earlier sessions of this repository: tasks,
        tool calls, test output. Use it to check a memory against the record."""
        body = {"query": query, "limit": limit, "repository_id": config.repository_id}
        result = await call(client.search_transcripts, **{k: v for k, v in body.items() if v is not None})
        if not result["results"]:
            return "No matching transcript events."
        lines = []
        for hit in result["results"]:
            event = hit["event"]
            label = event["kind"] + (f" {event['name']}" if event["name"] else "")
            error = " (error)" if event["is_error"] else ""
            snippet = " ".join(hit["snippet"].split())
            lines.append(f"- session {event['session_id']} #{event['seq']} [{label}{error}] {snippet}")
        return "\n".join(lines)

    @server.resource("memoria://core", name="core-memory", mime_type="text/plain")
    async def core_memory() -> str:
        """The repository's core memory: its most-used knowledge, within a token budget."""
        return await fetch_core(client, config)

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
    core = asyncio.run(_startup_core(config))
    build_server(MemoriaClient(config.api_url), config, core).run("stdio")


async def _startup_core(config: ServerConfig) -> str:
    # A separate client: an httpx client cannot be reused across event loops.
    client = MemoriaClient(config.api_url)
    try:
        return await fetch_core(client, config)
    finally:
        await client.aclose()


if __name__ == "__main__":
    main()
