from typing import Any

import anyio
import httpx
from fastapi.testclient import TestClient
from mcp import Client
from sqlalchemy.orm import Session

from memoria.benchmarks.agent import run_agent_benchmark, simulated_llm
from memoria.benchmarks.report import agent_markdown, retrieval_markdown, write_result
from memoria.benchmarks.retrieval import RetrievalDataset, run_retrieval_benchmark
from memoria.benchmarks.scenarios import SCENARIOS
from memoria.integrations.client import MemoriaClient
from memoria.integrations.mcp_server import ServerConfig, build_server
from memoria.main import app


def test_retrieval_benchmark(client: TestClient, db_session: Session, tmp_path) -> None:
    dataset = RetrievalDataset.load()
    result = run_retrieval_benchmark(client, db_session, dataset, k=5, token_budget=100, filler=5)

    assert result["settings"]["embedder"] == "hashing-bow-v1"
    configs = {c["name"]: c for c in result["configs"]}
    assert set(configs) == {"similarity", "hybrid", "hybrid+diversity", "recency"}
    for config in configs.values():
        assert len(config["queries"]) == len(dataset.queries)
        assert config["leaked"] == 0
        assert 0 <= config["precision_at_k"] <= 1 and 0 <= config["ndcg_at_k"] <= 1
        assert config["context_tokens"] <= 100
        assert config["search_latency"]["count"] == len(dataset.queries)
        # The superseded version is never returned.
        assert not any("db-old" in q["ranked"] + q["context"] for q in config["queries"])
    assert configs["similarity"]["mrr"] > configs["recency"]["mrr"]
    assert configs["hybrid+diversity"]["redundancy"] <= configs["hybrid"]["redundancy"]
    assert result["create_latency"]["count"] == len(dataset.memories) + 5

    json_path, md_path = write_result(result, tmp_path)
    assert json_path.exists() and "| hybrid+diversity |" in md_path.read_text()
    assert "Precision@5" in retrieval_markdown(result)


def connector(repository_id: str, session_id: str) -> Client:
    api = MemoriaClient("http://memoria", transport=httpx.ASGITransport(app=app))
    config = ServerConfig(api_url="http://memoria", session_id=session_id, repository_id=repository_id)
    return Client(build_server(api, config))


def test_agent_benchmark_with_simulated_agent(client: TestClient) -> None:
    async def scenario() -> dict[str, Any]:
        return await run_agent_benchmark(
            [SCENARIOS["money"], SCENARIOS["timeouts"]],
            simulated_llm(),
            connector,
            MemoriaClient("http://memoria", transport=httpx.ASGITransport(app=app)),
            run_id="test",
        )

    result = anyio.run(scenario)
    memory, baseline = result["conditions"]["memory"], result["conditions"]["no-memory"]
    assert memory["sessions"] == baseline["sessions"] == 5
    assert memory["success_rate"] == 1.0
    assert memory["dependent_success_rate"] == 1.0 and baseline["dependent_success_rate"] == 0.0
    assert memory["lesson_recall"] == 1.0
    assert memory["stale_recall_rate"] == 0.0  # timeout=30 was superseded in session 2
    assert memory["memory_tool_latency"]["count"] > 0
    assert baseline["recall_precision"] != baseline["recall_precision"]  # NaN: no recall without memory

    timeouts = [s for s in result["sessions"] if s["scenario"] == "timeouts" and s["condition"] == "memory"]
    assert timeouts[1]["memory_calls"] == {"recall": 1, "search_memories": 1, "supersede_memory": 1}
    assert all(s["visible_tests_pass"] for s in result["sessions"])

    # Each run has its own repository scope; other repositories' memories are never recalled.
    stored = client.get("/api/v1/memories", params={"repository_id": "bench/test/money/memory/1"}).json()
    assert stored["total"] == 4  # 3 distractors + the lesson
    assert "| Task success (all sessions) | 100% | 60% |" in agent_markdown(result)
