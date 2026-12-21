from types import SimpleNamespace

from memoria.dreaming.dreamer import Dreamer, DreamReport, Proposal
from memoria.dreaming.judges import parse_proposals, render_events
from memoria.retrieval.retriever import _within_gap
from memoria.retrieval.tokens import render_memory


def test_parse_proposals_tolerates_prose_and_drops_bad_entries() -> None:
    text = (
        'Sure!\n{"proposals": [{"action": "supersede", "memory_id": "m1", "content": "X", "reason": "r"},'
        ' {"action": "explode"}, "junk", {"action": "create", "content": "Y", "memory_type": "nonsense"}]}'
    )
    first, second = parse_proposals(text)
    assert (first.action, first.memory_id, first.content) == ("supersede", "m1", "X")
    assert (second.action, second.memory_type) == ("create", "fact")
    assert parse_proposals("no json here") == []
    assert parse_proposals("{not json}") == []
    assert parse_proposals(None) == []


def test_render_events_truncates_long_output_and_keeps_the_end() -> None:
    events = [{"seq": i, "kind": "tool", "name": "run_tests", "content": "x" * 2000, "is_error": i == 2} for i in (1, 2)]
    text = render_events(events, limit=10_000)
    assert "#2 [tool run_tests ERROR]" in text and text.count(" ...") == 2
    assert render_events(events, limit=100).endswith("x ...")


def test_validate_skips_unknown_memories_and_empty_content() -> None:
    proposals = Dreamer._validate([
        Proposal("verify", "r", memory_id="gone"),
        Proposal("supersede", "r", memory_id="m1"),
        Proposal("create", "r", content="New"),
    ], [{"id": "m1"}])
    assert [(p.status, p.detail) for p in proposals] == [
        ("skipped", "not an active memory of this repository"), ("skipped", "no content"), ("proposed", None)
    ]


def test_report_markdown() -> None:
    report = DreamReport("acme/shop", dry_run=True, judge=None, sessions=["s1"])
    text = report.markdown()
    assert "dry run" in text and "`s1`" in text and "None." in text


def test_within_gap() -> None:
    pairs = [("a", 0.9), ("b", 0.82), ("c", 0.5), ("d", None)]
    assert _within_gap(pairs, 0.1) == [("a", 0.9), ("b", 0.82)]
    assert _within_gap([("d", None)], 0.1) == [("d", None)]
    assert _within_gap([], 0.1) == []


def test_render_memory_marks_verified() -> None:
    memory = SimpleNamespace(memory_type=SimpleNamespace(value="fact"), content="X", verified_at=None)
    assert render_memory(memory) == "- [fact] X"
    memory.verified_at = "2026-01-01"
    assert render_memory(memory) == "- [fact, verified] X"
