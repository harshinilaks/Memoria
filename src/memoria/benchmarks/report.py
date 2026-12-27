"""Markdown reports and result files for benchmark runs."""

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _num(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _pct(value: Any) -> str:
    return "–" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.0%}"


def _table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def _run_line(result: dict[str, Any]) -> str:
    info = result.get("run", {})
    parts = [f"{k}: `{info[k]}`" for k in ("started_at", "git_commit", "model", "embedder", "token_counter") if info.get(k)]
    return ", ".join(parts)


def retrieval_markdown(result: dict[str, Any]) -> str:
    s = result["settings"]
    k = s["k"]
    out = [
        "# Retrieval benchmark",
        "",
        f"Dataset `{s.get('dataset', 'custom')}`: {s['memories']} memories, {s['queries']} questions, {s['filler']} filler "
        f"memories. k = {k}, context budget = {s['token_budget']} tokens, embedder `{s['embedder']}`, "
        f"token counter `{s['token_counter']}`.",
        "",
        _run_line(result),
        "",
        "## Ranking (search, top k)",
        "",
        _table(
            ["Config", f"Precision@{k}", f"Recall@{k}", "MRR", f"nDCG@{k}", "Stale", "Redundant", "Leaked"],
            [
                [c["name"], _num(c["precision_at_k"]), _num(c["recall_at_k"]), _num(c["mrr"]), _num(c["ndcg_at_k"]),
                 _pct(c["stale_rate"]), _pct(c["redundancy"]), str(c["leaked"])]
                for c in result["configs"]
            ],
        ),
        "",
        "## Context within the token budget",
        "",
        _table(
            ["Config", "Relevant knowledge included", "Relevant share of memories", "Mean tokens used"],
            [[c["name"], _pct(c["context_recall"]), _pct(c["context_precision"]), _num(c["context_tokens"], 1)]
             for c in result["configs"]],
        ),
        "",
        "## Latency (ms)",
        "",
        _table(
            ["Call", "p50", "p95", "max"],
            [["create", *(_num(result["create_latency"][x], 1) for x in ("p50_ms", "p95_ms", "max_ms"))]]
            + [
                [f"{call} ({c['name']})", *(_num(c[f"{call}_latency"][x], 1) for x in ("p50_ms", "p95_ms", "max_ms"))]
                for c in result["configs"]
                for call in ("search", "context")
            ],
        ),
        "",
        "Recall and nDCG count near-duplicates as one piece of knowledge. Stale: share of questions "
        "with an outdated answer in the top k. Redundant: share of results repeating an earlier "
        "result. Leaked: results from another repository.",
    ]
    return "\n".join(out) + "\n"


def agent_markdown(result: dict[str, Any]) -> str:
    s = result["settings"]
    conditions = result["conditions"]
    rows = [
        ("Task success (all sessions)", "success_rate", _pct),
        ("Task success (sessions that need an earlier lesson)", "dependent_success_rate", _pct),
        ("Scenarios with every session passing", "scenario_success_rate", _pct),
        ("Visible tests pass", "visible_tests_pass_rate", _pct),
        ("Memory precision (needed lessons / memories delivered)", "recall_precision", _num),
        ("Lesson recall (needed lessons delivered)", "lesson_recall", _num),
        ("Outdated lesson delivered", "stale_recall_rate", _pct),
        ("Mean memory tokens delivered", "mean_recalled_tokens", lambda v: _num(v, 0)),
        ("Mean memories stored", "mean_memory_count", lambda v: _num(v, 1)),
        ("Mean tokens of all stored memories", "mean_memory_tokens", lambda v: _num(v, 0)),
        ("Mean core memory tokens", "mean_core_tokens", lambda v: _num(v, 0)),
        ("Memory changes made by dreams", "dream_changes", lambda v: str(v)),
        ("Mean steps per session", "mean_steps", lambda v: _num(v, 1)),
        ("Mean prompt tokens per session", "mean_prompt_tokens", lambda v: _num(v, 0)),
        ("Mean completion tokens per session", "mean_completion_tokens", lambda v: _num(v, 0)),
        ("Mean seconds per session", "mean_seconds", lambda v: _num(v, 2)),
    ]
    table = _table(
        ["Metric", *conditions],
        [[label, *(fmt(conditions[c].get(key)) for c in conditions)] for label, key, fmt in rows]
        + [[f"Memory tool latency {p} (ms)", *(_num(conditions[c]["memory_tool_latency"][f"{p}_ms"], 1) for c in conditions)]
           for p in ("p50", "p95")],
    )
    per_session = _table(
        ["Scenario", "Session", "Condition", "Repeat", "Success", "Lesson recall", "Steps", "Tokens", "Seconds"],
        [
            [x["scenario"], str(x["session"]) + (" *" if x["depends_on_memory"] else ""), x["condition"],
             str(x["repeat"]), "yes" if x["success"] else "no", _num(x["lesson_recall"]), str(x["steps"]),
             str(x["prompt_tokens"] + x["completion_tokens"]), _num(x["seconds"], 1)]
            for x in result["sessions"]
        ],
    )
    return "\n".join([
        "# Coding-agent benchmark",
        "",
        f"Agent `{result.get('run', {}).get('agent', '?')}`, scenarios {', '.join(s['scenarios'])}, "
        f"{s['repeats']} repeat(s), max {s['max_steps']} steps, token counter `{s['token_counter']}`, "
        f"{s.get('filler', 0)} filler memories, dream judge `{s.get('judge')}`.",
        "",
        _run_line(result),
        "",
        "Memory delivered = `recall` output plus core memory. Memory size is measured after each "
        "session (and its dream); no-memory stores nothing.",
        "",
        table,
        "",
        *learning_curves(result),
        "## Sessions",
        "",
        "`*` marks sessions whose task depends on a lesson from an earlier session.",
        "",
        per_session,
    ]) + "\n"


def learning_curves(result: dict[str, Any], min_sessions: int = 5) -> list[str]:
    """Per-session success by condition for scenarios with at least `min_sessions` sessions."""
    out: list[str] = []
    for scenario in result["settings"]["scenarios"]:
        sessions = [x for x in result["sessions"] if x["scenario"] == scenario]
        numbers = sorted({x["session"] for x in sessions})
        if len(numbers) < min_sessions:
            continue
        conditions = list(dict.fromkeys(x["condition"] for x in sessions))

        def cell(number: int, condition: str) -> str:
            runs = [x for x in sessions if x["session"] == number and x["condition"] == condition]
            stored = [x["memory_count"] for x in runs if x.get("memory_count") is not None]
            text = _pct(sum(x["success"] for x in runs) / len(runs)) if runs else "-"
            return text + (f" ({sum(stored) / len(stored):.0f} mem)" if stored else "")

        depends = {x["session"]: x["depends_on_memory"] for x in sessions}
        out += [
            f"## Learning curve: {scenario}",
            "",
            "Success per session, with the number of memories stored after it.",
            "",
            _table(
                ["Session", *conditions],
                [[str(n) + (" *" if depends[n] else ""), *(cell(n, c) for c in conditions)] for n in numbers],
            ),
            "",
        ]
    return out


def longmemeval_markdown(result: dict[str, Any]) -> str:
    s = result["settings"]
    out = [
        "# LongMemEval retrieval",
        "",
        f"Dataset `{s.get('dataset', 'custom')}`: {s['questions']} questions, {s['retrieval_questions']} scored for retrieval "
        "(abstention questions excluded, as in the official evaluation).",
        "",
        _run_line(result),
    ]
    session_cols = ["recall_any@5", "recall_all@5", "ndcg_any@5", "recall_any@10", "recall_all@10", "ndcg_any@10"]
    turn_cols = ["recall_any@5", "recall_any@10", "recall_any@50", "ndcg_any@10", "recall_all@50"]
    for granularity, by_system in result["retrieval"].items():
        levels = [("turn", turn_cols), ("session", session_cols)] if granularity == "turn" else [("session", session_cols)]
        for level, cols in levels:
            title = f"{granularity.capitalize()} memories, scored at {level} level"
            out += ["", f"## {title}", ""]
            rows = [[f"`{system}`"] + [_num(agg["overall"].get(level, {}).get(c)) for c in cols]
                    for system, agg in by_system.items()]
            out.append(_table(["System", *cols], rows))
        types = sorted({t for agg in by_system.values() for t in agg["by_type"]})
        if types:
            metric = "recall_all@10"
            out += ["", f"Session-level {metric} by question type ({granularity} memories):", ""]
            rows = [[f"`{system}`"] + [_num(agg["by_type"].get(t, {}).get("session", {}).get(metric)) for t in types]
                    for system, agg in by_system.items()]
            out.append(_table(["System", *types], rows))
    out += ["", "## Latency per question (ms)", ""]
    out.append(_table(["Step", "p50", "p95"], [
        [name, _num(v["p50_ms"], 0), _num(v["p95_ms"], 0)] for name, v in result["latency"].items()
    ]))
    qa = result.get("qa")
    if qa:
        out += ["", "## QA accuracy", "",
                f"Reader `{qa.get('reader')}` answered from the top {qa['top_k']} {qa['granularity']} memories of "
                f"`{qa['system']}`; judge `{qa.get('judge')}` graded with the official prompts.", ""]
        rows = [[c, str(v["questions"]), _pct(v["accuracy"])] for c, v in qa["by_type"].items()]
        rows.append(["**overall**", str(len(qa["hypotheses"])), _pct(qa["accuracy"])])
        out.append(_table(["Question type", "Questions", "Accuracy"], rows))
    return "\n".join(out) + "\n"


MARKDOWN = {"retrieval": retrieval_markdown, "agent": agent_markdown, "longmemeval": longmemeval_markdown}


def write_result(result: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = out_dir / f"{result['benchmark']}-{stamp}"
    markdown = MARKDOWN[result["benchmark"]](result)
    base.with_suffix(".json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    base.with_suffix(".md").write_text(markdown)
    if result.get("qa"):
        lines = [json.dumps({"question_id": h["question_id"], "hypothesis": h["hypothesis"]}) for h in result["qa"]["hypotheses"]]
        base.with_suffix(".hypotheses.jsonl").write_text("\n".join(lines) + "\n")
    return base.with_suffix(".json"), base.with_suffix(".md")
