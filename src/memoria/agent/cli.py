"""Run the example coding agent on a repository, with Memoria as its memory.

    memoria-agent --workspace path/to/repo --repository-id acme/shop "Add a tax helper"

Each run is a new session: it starts its own `memoria-mcp` server over stdio, so the only
thing shared with earlier runs is what is stored in Memoria.
"""

import argparse
import asyncio
import os
import sys
import uuid
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import Client, StdioServerParameters

from memoria.agent.llm import LLM, OpenAICompatibleLLM
from memoria.agent.loop import AgentResult, CodingAgent, ToolEvent
from memoria.agent.transcript import record_transcript
from memoria.agent.workspace import Workspace
from memoria.integrations.client import MemoriaAPIError, MemoriaClient


def memory_server(api_url: str, repository_id: str | None, session_id: str, agent_id: str) -> StdioServerParameters:
    env = {"MEMORIA_API_URL": api_url, "MEMORIA_SESSION_ID": session_id, "MEMORIA_AGENT_ID": agent_id}
    if repository_id:
        env["MEMORIA_REPOSITORY_ID"] = repository_id
    return StdioServerParameters(command=sys.executable, args=["-m", "memoria.integrations.mcp_server"], env=env)


def print_event(event: ToolEvent) -> None:
    arguments = ", ".join(f"{k}={str(v)[:60]!r}" for k, v in event.arguments.items() if k != "content")
    first_line = event.output.strip().splitlines()[0] if event.output.strip() else ""
    marker = "!" if event.is_error else "→"
    print(f"  {event.name}({arguments}) {marker} {first_line[:100]}")


async def run_session(
    llm: LLM,
    workspace: Path,
    task: str,
    *,
    api_url: str | None = None,
    repository_id: str | None = None,
    session_id: str | None = None,
    agent_id: str = "memoria-agent",
    use_memory: bool = True,
    verbose: bool = True,
    record: bool = True,
) -> AgentResult:
    """With memory, the session's transcript is stored in Memoria afterwards (`record`)."""
    api_url = api_url or os.environ.get("MEMORIA_API_URL", "http://localhost:8000")
    session_id = session_id or f"agent-{uuid.uuid4().hex[:12]}"
    async with AsyncExitStack() as stack:
        memory = None
        if use_memory:
            params = memory_server(api_url, repository_id, session_id, agent_id)
            memory = await stack.enter_async_context(Client(params))
        agent = CodingAgent(llm, Workspace(workspace), memory, on_event=print_event if verbose else None)
        result = await agent.run(task)
    if use_memory and record:
        api = MemoriaClient(api_url)
        try:
            await record_transcript(
                api, task, result, session_id=session_id, agent_id=agent_id, repository_id=repository_id
            )
        except MemoriaAPIError as exc:
            print(f"Could not store the transcript: {exc}", file=sys.stderr)
        finally:
            await api.aclose()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("task")
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--repository-id", help="Memoria repository scope (default: workspace folder name).")
    parser.add_argument("--model", help="Chat model (default: $LLM_MODEL).")
    parser.add_argument("--base-url", help="OpenAI-compatible API URL (default: $LLM_BASE_URL, else OpenAI).")
    parser.add_argument("--no-memory", action="store_true", help="Run without Memoria (baseline).")
    args = parser.parse_args()

    llm = OpenAICompatibleLLM.from_env(args.model, args.base_url)
    result = asyncio.run(
        run_session(
            llm,
            args.workspace,
            args.task,
            repository_id=args.repository_id or args.workspace.resolve().name,
            use_memory=not args.no_memory,
        )
    )
    print(f"\n{result.final_message or '(stopped: step limit reached)'}")
    print(f"\n{result.steps} steps, {result.prompt_tokens + result.completion_tokens} tokens, {result.seconds:.1f}s")


if __name__ == "__main__":
    main()
