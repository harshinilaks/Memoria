"""Run Memoria's benchmarks and write JSON results and a Markdown report.

    memoria-bench retrieval                       # labelled retrieval set, every strategy
    memoria-bench agent                           # coding scenarios, simulated agent
    LLM_MODEL=gpt-4.1-mini OPENAI_API_KEY=... memoria-bench agent --agent llm --repeats 3
    memoria-bench longmemeval --limit 50          # LongMemEval_S retrieval (downloads the data)
    OPENAI_API_KEY=... memoria-bench longmemeval --reader gpt-4o-mini   # plus QA accuracy

Both run the API in-process against DATABASE_URL in a fresh namespace, deleted afterwards
(--keep to inspect it). `agent --api-url` instead uses a running API with one stdio
`memoria-mcp` server per session, as a real agent would.
"""

import argparse
import asyncio
import logging
import os
import sys
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx

from memoria.benchmarks.report import MARKDOWN, write_result
from memoria.benchmarks.runinfo import run_info


@contextmanager
def in_process_api(namespace: str, embedder: str | None, token_counter: str | None) -> Iterator[Any]:
    """The FastAPI app scoped to `namespace`, with optional embedder/token-counter overrides."""
    from memoria.api.dependencies import get_namespace
    from memoria.core.config import settings
    from memoria.main import app
    from memoria.retrieval.embeddings import (
        build_embedding_provider,
        get_embedding_provider,
    )
    from memoria.retrieval.tokens import build_token_counter, get_token_counter

    logging.getLogger("memoria").setLevel(logging.WARNING)  # per-request logs would drown the report
    app.dependency_overrides[get_namespace] = lambda: namespace
    if embedder:
        provider = build_embedding_provider(embedder, settings.embedding_model, settings.embedding_cache_dir)
        app.dependency_overrides[get_embedding_provider] = lambda: provider
    if token_counter:
        counter = build_token_counter(token_counter, settings.token_encoding)
        app.dependency_overrides[get_token_counter] = lambda: counter
    try:
        yield app
    finally:
        app.dependency_overrides.clear()


def delete_namespace(namespace: str) -> int:
    from sqlalchemy import text

    from memoria.database.session import SessionLocal

    with SessionLocal() as db:
        deleted = db.execute(text("DELETE FROM memories WHERE namespace = :ns"), {"ns": namespace}).rowcount
        db.execute(text("DELETE FROM transcript_events WHERE namespace = :ns"), {"ns": namespace})
        db.commit()
    return deleted


def run_retrieval(args: argparse.Namespace) -> dict[str, Any]:
    from fastapi.testclient import TestClient

    from memoria.benchmarks.retrieval import RetrievalDataset, run_retrieval_benchmark
    from memoria.database.session import SessionLocal

    namespace = f"bench-{uuid.uuid4().hex[:8]}"
    try:
        with in_process_api(namespace, args.embedder, args.token_counter) as app, TestClient(app) as http, SessionLocal() as db:
            result = run_retrieval_benchmark(
                http, db, RetrievalDataset.load(args.dataset), k=args.k, token_budget=args.token_budget,
                filler=args.filler, repeats=args.repeats, seed=args.seed,
            )
    finally:
        if not args.keep:
            delete_namespace(namespace)
    result["run"] = run_info(namespace=namespace, embedder=result["settings"]["embedder"],
                             token_counter=result["settings"]["token_counter"])
    return result


def run_longmemeval(args: argparse.Namespace) -> dict[str, Any]:
    from fastapi.testclient import TestClient

    from memoria.benchmarks import longmemeval as lme
    from memoria.core.config import settings
    from memoria.database.session import SessionLocal
    from memoria.retrieval.embeddings import build_embedding_provider, get_embedding_provider

    entries = lme.sample(lme.load_dataset(args.variant, args.dataset), args.limit, args.seed)
    provider_name = args.embedder or settings.embedding_provider
    provider = build_embedding_provider(provider_name, settings.embedding_model, settings.embedding_cache_dir)
    cache_path = None if provider_name == "hash" else lme.data_dir() / f"embeddings-{provider.model_name.replace('/', '_')}.npz"
    embedder = lme.CachedEmbedder(provider, cache_path)
    reader = judge = None
    if args.reader:
        base_url = args.base_url or os.environ.get("LLM_BASE_URL")
        reader = lme.openai_chat(args.reader, base_url)
        judge = lme.openai_chat(args.judge, args.judge_base_url)
    saved = [0]

    def after_question() -> None:
        saved[0] += 1
        if saved[0] % 25 == 0:
            embedder.save()

    def progress(done: int, total: int) -> None:
        print(f"  {done}/{total} questions", file=sys.stderr)

    namespace = f"bench-{uuid.uuid4().hex[:8]}"
    try:
        with in_process_api(namespace, None, args.token_counter) as app, TestClient(app) as http, SessionLocal() as db:
            app.dependency_overrides[get_embedding_provider] = lambda: embedder
            result = lme.run_longmemeval(
                http, db, namespace, entries, granularities=args.granularity, systems=args.systems,
                reader=reader, judge=judge, qa_system=args.qa_system, qa_granularity=args.qa_granularity,
                qa_top_k=args.qa_top_k, on_progress=progress, after_question=after_question,
            )
    finally:
        embedder.save()
        if not args.keep:
            delete_namespace(namespace)
    result["settings"]["dataset"] = str(args.dataset or lme.VARIANTS[args.variant])
    result["settings"]["limit"], result["settings"]["seed"] = args.limit, args.seed
    if reader:
        result["qa"]["reader"], result["qa"]["judge"] = args.reader, args.judge
    result["run"] = run_info(namespace=namespace, embedder=f"{provider_name}:{provider.model_name}")
    return result


def run_agent(args: argparse.Namespace) -> dict[str, Any]:
    from memoria.agent.cli import memory_server
    from memoria.agent.llm import OpenAICompatibleLLM
    from memoria.benchmarks.agent import run_agent_benchmark, simulated_llm
    from memoria.benchmarks.scenarios import SCENARIOS
    from memoria.core.config import settings
    from memoria.integrations.client import MemoriaClient
    from memoria.integrations.mcp_server import ServerConfig, build_server
    from memoria.retrieval.tokens import build_token_counter

    unknown = set(args.scenarios) - set(SCENARIOS)
    if unknown:
        raise SystemExit(f"Unknown scenarios: {', '.join(sorted(unknown))}. Choose from {', '.join(SCENARIOS)}.")
    scenarios = [SCENARIOS[name] for name in args.scenarios]
    counter = build_token_counter(args.token_counter or "tiktoken", "o200k_base")
    if args.agent == "llm":
        llm = OpenAICompatibleLLM.from_env(args.model, args.base_url)
        factory, model = (lambda scenario, session: llm), llm.model
    else:
        factory, model = simulated_llm(counter), None

    def progress(session: dict[str, Any]) -> None:
        print(
            f"  {session['scenario']} s{session['session']} {session['condition']} #{session['repeat']}: "
            f"{'pass' if session['success'] else 'FAIL'} ({session['steps']} steps, {session['seconds']:.1f}s)",
            file=sys.stderr,
        )

    async def run(api: MemoriaClient, connect: Any) -> dict[str, Any]:
        return await run_agent_benchmark(
            scenarios, factory, connect, api, conditions=args.conditions, repeats=args.repeats,
            max_steps=args.max_steps, counter=counter, on_session=progress,
            filler=args.filler, core_token_budget=args.core_token_budget,
        )

    # The default recall cutoff is tuned for the fastembed model; the hashing test
    # embedder's similarities are spread differently, so it is off there.
    embedder = args.embedder or settings.embedding_provider
    gap = args.recall_similarity_gap
    if gap is None:
        gap = ServerConfig.recall_similarity_gap if embedder == "fastembed" else None
    elif gap < 0:
        gap = None

    namespace = None
    if args.api_url:
        def connect(repository_id: str, session_id: str) -> Any:
            from mcp import Client

            return Client(memory_server(args.api_url, repository_id, session_id, "memoria-bench"))

        result = asyncio.run(run(MemoriaClient(args.api_url), connect))
    else:
        namespace = f"bench-{uuid.uuid4().hex[:8]}"
        try:
            with in_process_api(namespace, args.embedder, args.token_counter) as app:
                from mcp import Client

                def api() -> MemoriaClient:
                    return MemoriaClient("http://memoria", transport=httpx.ASGITransport(app=app))

                def connect(repository_id: str, session_id: str) -> Any:
                    config = ServerConfig(api_url="http://memoria", agent_id="memoria-bench",
                                          session_id=session_id, repository_id=repository_id,
                                          recall_similarity_gap=gap)
                    return Client(build_server(api(), config))

                result = asyncio.run(run(api(), connect))
        finally:
            if not args.keep:
                delete_namespace(namespace)
    result["run"] = run_info(
        agent=args.agent, model=model,
        base_url=(args.base_url or os.environ.get("LLM_BASE_URL")) if args.agent == "llm" else None,
        api_url=args.api_url or "in-process", namespace=namespace, embedder=args.embedder or "configured",
        recall_similarity_gap=None if args.api_url else gap,
    )
    return result


def main(argv: list[str] | None = None) -> None:
    from memoria.benchmarks.agent import CONDITIONS
    from memoria.benchmarks.scenarios import SCENARIOS
    from memoria.benchmarks.longmemeval import SYSTEMS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="benchmark", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, default=Path("benchmark-results"), help="Directory for results.")
    common.add_argument("--embedder", choices=["fastembed", "hash"], help="Override EMBEDDING_PROVIDER.")
    common.add_argument("--token-counter", choices=["tiktoken", "chars"], help="Override TOKEN_COUNTER.")
    common.add_argument("--repeats", type=int, default=1)
    common.add_argument("--keep", action="store_true", help="Keep the benchmark's memories in the database.")

    retrieval = sub.add_parser("retrieval", parents=[common], help="Retrieval quality per strategy.")
    retrieval.add_argument("--dataset", type=Path, help="Dataset JSON (default: the bundled payments set).")
    retrieval.add_argument("--k", type=int, default=5)
    retrieval.add_argument("--token-budget", type=int, default=150)
    retrieval.add_argument("--filler", type=int, default=0, help="Unrelated memories added to measure latency at size.")
    retrieval.add_argument("--seed", type=int, default=0)

    agent = sub.add_parser("agent", parents=[common], help="Multi-session coding scenarios, with and without memory.")
    agent.add_argument("--agent", choices=["simulated", "llm"], default="simulated")
    agent.add_argument("--model", help="Chat model for --agent llm (default: $LLM_MODEL).")
    agent.add_argument("--base-url", help="OpenAI-compatible API URL (default: $LLM_BASE_URL, else OpenAI).")
    agent.add_argument("--scenarios", nargs="+", default=list(SCENARIOS), metavar="NAME",
                       help=f"Default: all ({', '.join(SCENARIOS)}).")
    agent.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    agent.add_argument("--filler", type=int, default=0,
                       help="Unrelated memories added to each repository, to compare by memory size.")
    agent.add_argument("--core-token-budget", type=int, help="Core memory budget (default: the API's).")
    agent.add_argument("--recall-similarity-gap", type=float,
                       help="recall's relevance cutoff, in-process only (default: 0.1 with fastembed, "
                       "off with the hash embedder; negative: off).")
    agent.add_argument("--max-steps", type=int, default=25)
    agent.add_argument("--api-url", help="Use a running Memoria API and stdio MCP servers instead of in-process.")

    lme = sub.add_parser("longmemeval", parents=[common], help="LongMemEval retrieval, optionally QA accuracy.")
    lme.add_argument("--variant", choices=["s", "m", "oracle"], default="s", help="Dataset file (default: LongMemEval_S).")
    lme.add_argument("--dataset", type=Path, help="Local dataset JSON instead of downloading --variant.")
    lme.add_argument("--limit", type=int, help="Random sample of this many questions (default: all).")
    lme.add_argument("--seed", type=int, default=0)
    lme.add_argument("--granularity", nargs="+", choices=["turn", "session"], default=["turn", "session"])
    lme.add_argument("--systems", nargs="+", choices=SYSTEMS, default=list(SYSTEMS))
    lme.add_argument("--reader", help="Chat model that answers from retrieved memories; enables QA.")
    lme.add_argument("--base-url", help="OpenAI-compatible URL for the reader (default: $LLM_BASE_URL, else OpenAI).")
    lme.add_argument("--judge", default="gpt-4o-2024-08-06", help="Judge model (the paper uses GPT-4o).")
    lme.add_argument("--judge-base-url", help="OpenAI-compatible URL for the judge (default: OpenAI).")
    lme.add_argument("--qa-system", choices=SYSTEMS, default="memoria-hybrid")
    lme.add_argument("--qa-granularity", choices=["turn", "session"], default="session")
    lme.add_argument("--qa-top-k", type=int, default=10, help="Memories given to the reader.")

    args = parser.parse_args(argv)
    for name in ("httpx", "mcp"):
        logging.getLogger(name).setLevel(logging.WARNING)
    runners = {"retrieval": run_retrieval, "agent": run_agent, "longmemeval": run_longmemeval}
    result = runners[args.benchmark](args)
    json_path, md_path = write_result(result, args.out)
    print(MARKDOWN[args.benchmark](result))
    print(f"Results: {json_path}\nReport: {md_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
