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
        f"Dataset `{s['dataset']}`: {s['memories']} memories, {s['queries']} questions, {s['filler']} filler "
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
        ("Recall precision (needed lessons / recalled memories)", "recall_precision", _num),
        ("Lesson recall (needed lessons recalled)", "lesson_recall", _num),
        ("Outdated lesson recalled", "stale_recall_rate", _pct),
        ("Mean recalled tokens", "mean_recalled_tokens", lambda v: _num(v, 0)),
        ("Mean steps per session", "mean_steps", lambda v: _num(v, 1)),
        ("Mean prompt tokens per session", "mean_prompt_tokens", lambda v: _num(v, 0)),
        ("Mean completion tokens per session", "mean_completion_tokens", lambda v: _num(v, 0)),
        ("Mean seconds per session", "mean_seconds", lambda v: _num(v, 2)),
    ]
    table = _table(
        ["Metric", *conditions],
        [[label, *(fmt(conditions[c][key]) for c in conditions)] for label, key, fmt in rows]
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
        f"{s['repeats']} repeat(s), max {s['max_steps']} steps, token counter `{s['token_counter']}`.",
        "",
        _run_line(result),
        "",
        table,
        "",
        "## Sessions",
        "",
        "`*` marks sessions whose task depends on a lesson from an earlier session.",
        "",
        per_session,
    ]) + "\n"


def write_result(result: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = out_dir / f"{result['benchmark']}-{stamp}"
    markdown = retrieval_markdown(result) if result["benchmark"] == "retrieval" else agent_markdown(result)
    base.with_suffix(".json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    base.with_suffix(".md").write_text(markdown)
    return base.with_suffix(".json"), base.with_suffix(".md")
