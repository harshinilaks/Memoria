import math
from pathlib import Path

import pytest

from memoria.agent.workspace import Workspace
from memoria.benchmarks.agent import SimulatedAgent, run_hidden_check, write_files
from memoria.benchmarks.cli import main
from memoria.benchmarks.metrics import (
    latency_summary,
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from memoria.benchmarks.retrieval import RetrievalDataset
from memoria.benchmarks.scenarios import SCENARIOS, TIMEOUTS, knows


def test_ranking_metrics() -> None:
    ranked = ["a", "x", "b", "y"]
    assert precision_at_k(ranked, {"a", "b"}, 4) == 0.5
    assert precision_at_k(["a"], {"a"}, 5) == 0.2  # empty slots count as misses
    assert recall_at_k(ranked, {"a", "b", "c"}, 2) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, {"b"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, {"z"}) == 0.0
    assert ndcg_at_k(["a", "b"], {"a", "b"}, 5) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "a"], {"a"}, 5) == pytest.approx(1 / math.log2(3))


def test_percentiles_and_latency() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    assert math.isnan(percentile([], 50))
    summary = latency_summary([0.001, 0.002, 0.003])
    assert summary["count"] == 3
    assert summary["p50_ms"] == pytest.approx(2.0)


def test_bundled_dataset_is_consistent() -> None:
    dataset = RetrievalDataset.load()
    labels = [m.label for m in dataset.memories]
    assert len(labels) == len(set(labels))
    for m in dataset.memories:
        assert m.supersedes is None or labels.index(m.supersedes) < labels.index(m.label)
        assert m.duplicate_of is None or m.duplicate_of in labels
    for q in dataset.queries:
        assert set(q.relevant) | set(q.stale) <= set(labels)
        assert not set(q.relevant) & dataset.other_repository_labels()
    assert dataset.root("auth-dup") == "auth"


@pytest.mark.parametrize("scenario", SCENARIOS.values(), ids=list(SCENARIOS))
def test_scenario_checks_accept_reference_and_reject_naive(scenario, tmp_path: Path) -> None:
    """Reference solutions pass the hidden checks and visible tests; naive ones pass the
    visible tests but fail the hidden checks, so the checks measure the lesson."""
    for variant in ("reference", "naive"):
        root = tmp_path / variant
        write_files(root, scenario.files)
        for spec in scenario.sessions:
            files = spec.naive if variant == "naive" and spec.naive else spec.reference
            write_files(root, files)
            assert Workspace(root).run_tests().startswith("Exit code 0")
            passed, output = run_hidden_check(root, spec.check)
            assert passed == (variant == "reference" or spec.naive is None), output


def test_outdated_lesson_in_recall_means_not_known() -> None:
    task = TIMEOUTS.sessions[2].task
    new = "- [decision] Outbound calls use timeout=5."
    old = "- [decision] Outbound calls use timeout=30."
    assert knows(TIMEOUTS, "timeout-5", task, new)
    assert not knows(TIMEOUTS, "timeout-5", task, new + "\n" + old)
    assert not knows(TIMEOUTS, "timeout-5", task, "")


def _drive(agent: SimulatedAgent, tools: list[str], outputs: dict[str, str]) -> list[list[tuple[str, dict]]]:
    """Run the simulated agent, answering each tool call with `outputs` (default "ok")."""
    schemas = [{"type": "function", "function": {"name": t}} for t in tools]
    messages: list[dict] = [{"role": "user", "content": "task"}]
    steps = []
    for _ in range(10):
        turn = agent.complete(messages, schemas)
        assert turn.prompt_tokens > 0
        if not turn.tool_calls:
            return steps
        steps.append([(c.name, c.arguments) for c in turn.tool_calls])
        messages.append({"role": "assistant", "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": "{}"}} for c in turn.tool_calls
        ]})
        messages += [{"role": "tool", "tool_call_id": c.id, "content": outputs.get(c.name, "ok")} for c in turn.tool_calls]
    raise AssertionError("simulated agent did not finish")


WORKSPACE_TOOLS = list(Workspace.TOOL_NAMES)
MEMORY_TOOLS = WORKSPACE_TOOLS + ["recall", "remember", "search_memories", "supersede_memory"]


def test_simulated_agent_writes_naive_code_without_the_lesson() -> None:
    money = SCENARIOS["money"]
    steps = _drive(SimulatedAgent(money, 1), WORKSPACE_TOOLS, {})
    written = {a["path"]: a["content"] for _, a in steps[0]}
    assert written == money.sessions[1].naive
    assert [name for name, _ in steps[1]] == ["run_tests"]


def test_simulated_agent_uses_recalled_lesson_and_remembers() -> None:
    money = SCENARIOS["money"]
    recalled = "- [fact] Round with shop.money.round_cents (half-up)."
    steps = _drive(SimulatedAgent(money, 1), MEMORY_TOOLS, {"recall": recalled})
    assert steps[0] == [("recall", {"query": money.sessions[1].task})]
    assert {a["path"]: a["content"] for _, a in steps[1]} == money.sessions[1].reference

    steps = _drive(SimulatedAgent(money, 0), MEMORY_TOOLS, {"recall": "No relevant memories."})
    assert steps[-1] == [("remember", {"content": money.lessons[0].text, "memory_type": "fact"})]


def test_simulated_agent_supersedes_outdated_policy() -> None:
    old_id = "0" * 8 + "-0000-0000-0000-" + "0" * 12
    found = f"- {old_id} [decision] Every outbound call passes timeout=30. (score 0.90)"
    steps = _drive(SimulatedAgent(TIMEOUTS, 1), MEMORY_TOOLS, {"search_memories": found})
    assert steps[-2][0][0] == "search_memories"
    assert steps[-1] == [("supersede_memory", {"memory_id": old_id, "new_content": TIMEOUTS.lessons[1].text})]


def test_cli_rejects_unknown_scenario() -> None:
    with pytest.raises(SystemExit, match="Unknown scenarios: nope"):
        main(["agent", "--scenarios", "nope"])


def test_simulated_agent_retries_after_a_failing_first_attempt() -> None:
    units = SCENARIOS["units"]
    spec = units.sessions[0]
    steps = _drive(SimulatedAgent(units, 0), WORKSPACE_TOOLS, {})
    assert {a["path"]: a["content"] for _, a in steps[0]} == spec.first_attempt
    assert [n for n, _ in steps[1]] == ["run_tests"]
    assert {a["path"]: a["content"] for _, a in steps[2]} == spec.reference
    assert [n for n, _ in steps[3]] == ["run_tests"]


def test_simulated_agent_uses_core_memory_from_the_system_prompt() -> None:
    from memoria.agent.loop import CORE_PROMPT

    units = SCENARIOS["units"]
    agent = SimulatedAgent(units, 1)
    core = CORE_PROMPT.format(core="- [fact] " + units.lessons[1].text)
    schemas = [{"type": "function", "function": {"name": t}} for t in WORKSPACE_TOOLS + ["remember"]]
    turn = agent.complete([{"role": "system", "content": "sys" + core}, {"role": "user", "content": "t"}], schemas)
    assert {c.arguments["path"]: c.arguments["content"] for c in turn.tool_calls} == units.sessions[1].reference


def test_scenario_judge_supersedes_a_note_the_transcript_contradicts() -> None:
    from memoria.benchmarks.agent import ScenarioJudge

    units = SCENARIOS["units"]
    events = [
        {"seq": 1, "kind": "task", "name": None, "content": units.sessions[0].task},
        {"seq": 2, "kind": "tool", "name": "remember", "content": "Item.weight is in kilograms."},
        {"seq": 3, "kind": "tool", "name": "run_tests", "content": "AssertionError: Item.weight is in grams, not kg"},
    ]
    memories = [
        {"id": "m1", "content": "Item.weight is in kilograms."},
        {"id": "m2", "content": "Stock is reserved for 15 minutes."},
    ]
    [proposal] = ScenarioJudge(units).review(events, memories)
    assert (proposal.action, proposal.memory_id, proposal.content) == ("supersede", "m1", units.lessons[1].text)
    assert proposal.evidence and proposal.evidence.startswith("#3 run_tests")
    # Only memory-tool calls mention grams: no evidence.
    assert ScenarioJudge(units).review(events[:2], memories) == []
