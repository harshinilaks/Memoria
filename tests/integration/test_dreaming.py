from typing import Any

import anyio
import httpx
from fastapi.testclient import TestClient

from memoria.agent.llm import ScriptedLLM
from memoria.agent.loop import AgentResult, ToolEvent
from memoria.agent.transcript import record_transcript
from memoria.dreaming.dreamer import DREAM_AGENT, Dreamer, Proposal
from memoria.dreaming.judges import LLMJudge
from memoria.integrations.client import MemoriaClient
from memoria.main import app

API = "/api/v1/memories"
REPO = "acme/shop"


def api() -> MemoriaClient:
    return MemoriaClient("http://memoria", transport=httpx.ASGITransport(app=app))


def create(client: TestClient, content: str, **overrides: Any) -> dict[str, Any]:
    body = {
        "content": content, "memory_type": "fact", "agent_id": "a", "session_id": "s",
        "repository_id": REPO, "deduplicate": False,
    }
    response = client.post(API, json=body | overrides)
    assert response.status_code == 201, response.text
    return response.json()


def record(session_id: str, test_output: str) -> None:
    result = AgentResult(final_message="done", steps=2, finished=True, events=[
        ToolEvent("write_file", {"path": "a.py"}, "Wrote 10 characters to a.py.", False),
        ToolEvent("run_tests", {}, test_output, False),
    ])
    anyio.run(lambda: record_transcript(
        api(), "Fix the totals", result, session_id=session_id, agent_id="agent", repository_id=REPO
    ))


class FixedJudge:
    """Proposes the same changes for every session."""

    name = "fixed"

    def __init__(self, make: Any):
        self.make = make
        self.seen: list[list[dict[str, Any]]] = []

    def review(self, events: list[dict[str, Any]], memories: list[dict[str, Any]]) -> list[Proposal]:
        self.seen.append(events)
        return self.make(memories)


def test_agent_transcript_is_recorded(client: TestClient) -> None:
    record("s1", "Exit code 0\n2 passed")
    events = client.get("/api/v1/transcripts/sessions/s1").json()["events"]
    assert [(e["kind"], e["name"]) for e in events] == [
        ("task", None), ("tool", "write_file"), ("tool", "run_tests"), ("message", None)
    ]
    assert events[1]["content"] == '{"path": "a.py"}\nWrote 10 characters to a.py.'
    assert events[3]["metadata"] == {"steps": 2}


def test_dry_run_changes_nothing_then_apply(client: TestClient) -> None:
    wrong = create(client, "Totals are stored in dollars.")
    record("s1", "AssertionError: totals are integer cents")

    def make(memories: list[dict[str, Any]]) -> list[Proposal]:
        target = next(m for m in memories if "dollars" in m["content"])
        return [
            Proposal("supersede", "test output", memory_id=target["id"], content="Totals are integer cents.",
                     evidence="#3 run_tests"),
            Proposal("verify", "bogus", memory_id="00000000-0000-0000-0000-000000000000"),
        ]

    judge = FixedJudge(make)
    dry = anyio.run(lambda: Dreamer(api(), REPO, judge).run())
    assert dry.dry_run and dry.sessions == ["s1"]
    assert [p.status for p in dry.proposals] == ["proposed", "skipped"]
    assert client.get(f"{API}/{wrong['id']}").json()["status"] == "active"
    assert "dry run" in dry.markdown() and "Totals are integer cents." in dry.markdown()
    assert judge.seen[0][2]["name"] == "run_tests"

    applied = anyio.run(lambda: Dreamer(api(), REPO, judge).run(apply=True))
    assert applied.proposals[0].status == "applied"
    old = client.get(f"{API}/{wrong['id']}").json()
    assert old["status"] == "superseded"
    new = client.get(f"{API}/{old['superseded_by_id']}").json()
    assert new["content"] == "Totals are integer cents." and new["verified_at"]
    assert new["evidence"] == "#3 run_tests (transcript s1)" and new["agent_id"] == DREAM_AGENT

    # The applied dream is recorded, so the next dream only looks at newer sessions.
    dreams = client.get("/api/v1/transcripts/sessions", params={"agent_id": DREAM_AGENT}).json()["sessions"]
    assert [d["session_id"] for d in dreams] == [applied.dream_session_id]
    again = anyio.run(lambda: Dreamer(api(), REPO, FixedJudge(lambda m: [])).run())
    assert again.sessions == []
    record("s2", "Exit code 0")
    assert anyio.run(lambda: Dreamer(api(), REPO).run()).sessions == ["s2"]


def test_stale_version_fails_the_proposal(client: TestClient) -> None:
    memory = create(client, "Deploys are on Fridays.")
    record("s1", "ok")

    def make(memories: list[dict[str, Any]]) -> list[Proposal]:
        # Someone else edits the memory after the dream read it.
        client.patch(f"{API}/{memory['id']}", json={"importance_score": 0.9})
        return [Proposal("archive", "wrong", memory_id=memory["id"])]

    report = anyio.run(lambda: Dreamer(api(), REPO, FixedJudge(make)).run(apply=True))
    assert report.proposals[0].status == "failed" and "409" in (report.proposals[0].detail or "")
    assert client.get(f"{API}/{memory['id']}").json()["status"] == "active"


def test_conflicts_resolved_in_favour_of_the_verified_memory(client: TestClient) -> None:
    old = create(client, "The API listens on port 8000.")
    new = create(client, "The API listens on port 9000.", evidence="compose file", verified=True)
    unverified = create(client, "The new checkout feature flag is enabled in production for all users.")
    create(client, "The new checkout feature flag is disabled in production for all users.")

    report = anyio.run(lambda: Dreamer(api(), REPO).run(apply=True))
    by_pair = {frozenset((c["first"], c["second"])): c for c in report.conflicts}
    resolved = by_pair[frozenset((old["id"], new["id"]))]
    assert resolved["status"] == "applied"
    assert client.get(f"{API}/{old['id']}").json()["superseded_by_id"] == new["id"]
    flags = next(c for pair, c in by_pair.items() if unverified["id"] in pair)
    assert flags["status"] == "reported" and flags["resolution"].startswith("needs review")


def test_dream_refreshes_core_and_merges_duplicates(client: TestClient) -> None:
    create(client, "Use make test to run the tests.")
    create(client, "Use make test to run the tests.")
    report = anyio.run(lambda: Dreamer(api(), REPO, core_min_uses=0).run(apply=True))
    assert len(report.consolidated) == 1
    assert len(report.core["core"]) == 1
    core = client.get(f"{API}/core", params={"repository_id": REPO}).json()
    assert core["context"] == "- [fact] Use make test to run the tests."


def test_llm_judge_proposals_are_applied(client: TestClient) -> None:
    memory = create(client, "Item.weight is in kilograms.")
    record("s1", "AssertionError: Item.weight is in grams")
    answer = (
        'Here you go: {"proposals": [{"action": "supersede", "memory_id": "%s", '
        '"content": "Item.weight is in grams.", "memory_type": "fact", "evidence": "#3", "reason": "test"}]}'
        % memory["id"]
    )
    llm = ScriptedLLM([answer])
    report = anyio.run(lambda: Dreamer(api(), REPO, LLMJudge(llm)).run(apply=True))
    assert report.judge == "llm" and report.proposals[0].status == "applied"
    prompt = llm.requests[0][1]["content"]
    assert memory["id"] in prompt and "#3 [tool run_tests] {}\nAssertionError" in prompt
