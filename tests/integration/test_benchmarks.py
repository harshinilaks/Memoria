import json
from datetime import datetime, timedelta, timezone
from typing import Any

import anyio
import httpx
from fastapi.testclient import TestClient
from mcp import Client
from sqlalchemy import text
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
    assert set(configs) == {"similarity", "hybrid", "hybrid+diversity", "hybrid+diversity+gap", "recency"}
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
    # The similarity-gap cutoff only ever drops memories from the context.
    assert configs["hybrid+diversity+gap"]["context_tokens"] <= configs["hybrid+diversity"]["context_tokens"]
    assert configs["hybrid+diversity+gap"]["similarity_gap"] == 0.1
    assert result["create_latency"]["count"] == len(dataset.memories) + 5

    json_path, md_path = write_result(result, tmp_path)
    assert json_path.exists() and "| hybrid+diversity |" in md_path.read_text()
    assert "Precision@5" in retrieval_markdown(result)


def connector(repository_id: str, session_id: str) -> Client:
    api = MemoriaClient("http://memoria", transport=httpx.ASGITransport(app=app))
    # No recall cutoff: its default is tuned for fastembed, not the hashing test embedder.
    config = ServerConfig(
        api_url="http://memoria", session_id=session_id, repository_id=repository_id, recall_similarity_gap=None
    )
    return Client(build_server(api, config))


def test_agent_benchmark_with_simulated_agent(client: TestClient) -> None:
    async def scenario() -> dict[str, Any]:
        return await run_agent_benchmark(
            [SCENARIOS["money"], SCENARIOS["timeouts"]],
            simulated_llm(),
            connector,
            MemoriaClient("http://memoria", transport=httpx.ASGITransport(app=app)),
            conditions=("memory", "no-memory"),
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


def run_conditions(scenarios: list, conditions: tuple[str, ...]) -> dict[str, Any]:
    async def scenario() -> dict[str, Any]:
        return await run_agent_benchmark(
            scenarios,
            simulated_llm(),
            connector,
            MemoriaClient("http://memoria", transport=httpx.ASGITransport(app=app)),
            conditions=conditions,
            run_id="test",
        )

    return anyio.run(scenario)


def test_dreaming_corrects_a_wrong_memory_from_the_transcript(client: TestClient) -> None:
    result = run_conditions([SCENARIOS["units"]], ("memory", "memory+dream", "core-only"))
    sessions = {(s["condition"], s["session"]): s for s in result["sessions"]}

    # Session 1 stores the wrong unit; its own test output shows grams, but nothing fixes the note.
    assert sessions["memory", 1]["success"] and not sessions["memory", 2]["success"]
    assert sessions["memory", 2]["stale_recalled"] is True

    # A dream checks the note against session 1's transcript and supersedes it.
    for condition in ("memory+dream", "core-only"):
        assert sessions[condition, 1]["dream_changes"] == 1
        assert sessions[condition, 2]["success"] and sessions[condition, 2]["stale_recalled"] is False
    assert sessions["core-only", 2]["memory_calls"].get("recall") is None
    assert sessions["core-only", 2]["core_memories"] > 0

    repository = "bench/test/units/memory+dream/1"
    stored = client.get(
        "/api/v1/memories", params={"repository_id": repository, "status": "active", "page_size": 100}
    ).json()["memories"]
    grams = [m for m in stored if "in grams" in m["content"]]
    assert len(grams) == 1 and grams[0]["verified_at"] and "transcript" in grams[0]["evidence"]
    assert not [m for m in stored if "in kilograms." in m["content"]]

    # Every session's transcript was stored, and the dreams recorded their own.
    sessions_listed = client.get(
        "/api/v1/transcripts/sessions", params={"repository_id": repository}
    ).json()["sessions"]
    agents = [s["agent_id"] for s in sessions_listed]
    assert agents.count("memoria-bench") == 2 and agents.count("memoria-dream") == 2


def test_learning_curve_report(client: TestClient) -> None:
    result = run_conditions([SCENARIOS["registry"]], ("memory+dream", "no-memory"))
    dream, baseline = result["conditions"]["memory+dream"], result["conditions"]["no-memory"]
    assert dream["dependent_success_rate"] == 1.0 and baseline["dependent_success_rate"] == 0.0
    counts = [s["memory_count"] for s in result["sessions"] if s["condition"] == "memory+dream"]
    assert counts == sorted(counts) and counts[-1] > counts[0]
    report = agent_markdown(result)
    assert "## Learning curve: registry" in report
    assert "| 10 * | 100% (10 mem) | 0% |" in report


def lme_entry(qid: str, qtype: str = "knowledge-update") -> dict[str, Any]:
    def turn(role: str, content: str, answer: bool = False) -> dict[str, Any]:
        return {"role": role, "content": content, **({"has_answer": True} if answer else {})}

    filler = [[turn("user", f"Tell me a fact about planet number {i} and its moons"), turn("assistant", "ok")]
              for i in range(6)]
    return {
        "question_id": qid,
        "question_type": qtype,
        "question": "Where do I keep my bicycle now?",
        "answer": "In the garage",
        "question_date": "2023/05/30 (Tue) 10:00",
        "haystack_session_ids": [f"s{i}" for i in range(6)] + ["answer_a", "answer_b"],
        "haystack_dates": [f"2023/04/0{i + 1} (Sat) 09:00" for i in range(6)]
        + ["2023/05/10 (Wed) 09:00", "2023/05/20 (Sat) 09:00"],
        "haystack_sessions": filler + [
            [turn("user", "I keep my bicycle in the shed", True), turn("assistant", "Noted")],
            [turn("user", "Hi there"), turn("user", "I moved my bicycle to the garage", True)],
        ],
    }


def test_longmemeval_benchmark(client: TestClient, db_session: Session, tmp_path) -> None:
    from memoria.benchmarks import longmemeval as lme
    from memoria.benchmarks.report import longmemeval_markdown
    from memoria.core.config import settings

    entries = [lme_entry("q1"), lme_entry("q2_abs", "multi-session")]
    prompts: list[str] = []

    def reader(prompt: str, max_tokens: int) -> str:
        prompts.append(prompt)
        return "In the garage." if "garage" in prompt else "I don't know."

    def judge(prompt: str, max_tokens: int) -> str:
        return "yes" if "Model Response: In the garage." in prompt or "unanswerable" in prompt else "no"

    result = lme.run_longmemeval(client, db_session, settings.dev_namespace, entries, reader=reader, judge=judge)

    assert result["settings"]["retrieval_questions"] == 1
    for granularity in ("turn", "session"):
        for system in lme.SYSTEMS:
            overall = result["retrieval"][granularity][system]["overall"]
            assert overall["questions"] == 1
            assert 0 <= overall["session"]["recall_any@10"] <= 1
    assert result["retrieval"]["turn"]["memoria-similarity"]["overall"]["turn"]["recall_all@10"] == 1.0
    assert result["retrieval"]["session"]["bm25"]["overall"]["session"]["recall_all@10"] == 1.0
    # Every question's memories and transcripts are removed after it is scored.
    assert db_session.execute(text("SELECT count(*) FROM memories")).scalar() == 0
    assert db_session.execute(text("SELECT count(*) FROM transcript_events")).scalar() == 0

    qa = result["qa"]
    assert [h["question_id"] for h in qa["hypotheses"]] == ["q1", "q2_abs"]
    assert qa["accuracy"] == 1.0 and set(qa["by_type"]) == {"knowledge-update", "abstention"}
    assert "Current date: 2023/05/30 (Tue) 10:00" in prompts[0]
    assert prompts[0].index("shed") < prompts[0].index("garage")  # history is chronological

    json_path, md_path = write_result(result, tmp_path)
    hypotheses = json_path.with_suffix(".hypotheses.jsonl").read_text().splitlines()
    assert json.loads(hypotheses[0]) == {"question_id": "q1", "hypothesis": "In the garage."}
    assert "## QA accuracy" in longmemeval_markdown(result) and "`bm25`" in md_path.read_text()


def test_longmemeval_backdates_memories(client: TestClient, db_session: Session) -> None:
    from memoria.benchmarks import longmemeval as lme

    entry = lme_entry("q1")
    items = lme.build_corpus(entry, "session")
    lme.import_memories(client, db_session, entry, items)
    rows = dict(db_session.execute(text(
        "SELECT metadata->>'corpus_id', created_at FROM memories WHERE repository_id = 'q1'"
    )).all())
    # The question is asked "now": the newest session is 10 days old, the update 10 days before that.
    age = datetime.now(timezone.utc) - rows["answer_b"]
    assert timedelta(days=9, hours=23) < age < timedelta(days=10, hours=2)
    assert rows["answer_b"] - rows["answer_a"] == timedelta(days=10)
    ranked = lme.memoria_rank(client, entry, {"strategy": "recency", "query": None})
    assert ranked[0] == "answer_b"
