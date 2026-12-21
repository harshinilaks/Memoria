"""Run a dream over a repository's memory: check memories against recent transcripts,
merge duplicates, resolve contradictions and refresh core memory.

    memoria-dream --repository-id acme/shop                      # dry run, rules only
    LLM_MODEL=gpt-4.1-mini memoria-dream --repository-id acme/shop --judge llm --apply

Without --apply nothing changes; the report shows what would.
"""

import argparse
import asyncio
import json
import os
from pathlib import Path

from memoria.dreaming.dreamer import Dreamer, DreamReport
from memoria.integrations.client import MemoriaClient


async def dream(args: argparse.Namespace) -> DreamReport:
    judge = None
    if args.judge == "llm":
        from memoria.agent.llm import OpenAICompatibleLLM
        from memoria.dreaming.judges import LLMJudge

        llm = OpenAICompatibleLLM.from_env(args.model, args.base_url)
        judge = LLMJudge(llm, name=f"llm:{llm.model}")
    api = MemoriaClient(args.api_url)
    try:
        dreamer = Dreamer(
            api, args.repository_id, judge,
            core_token_budget=args.core_token_budget, core_min_uses=args.core_min_uses,
        )
        return await dreamer.run(apply=args.apply, sessions=args.session or None)
    finally:
        await api.aclose()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repository-id", required=True)
    parser.add_argument("--api-url", default=os.environ.get("MEMORIA_API_URL", "http://localhost:8000"))
    parser.add_argument("--apply", action="store_true", help="Make the changes (default: dry run).")
    parser.add_argument("--judge", choices=["none", "llm"], default="none",
                        help="Review transcripts with a model (default: rules only).")
    parser.add_argument("--model", help="Chat model for --judge llm (default: $LLM_MODEL).")
    parser.add_argument("--base-url", help="OpenAI-compatible API URL (default: $LLM_BASE_URL, else OpenAI).")
    parser.add_argument("--session", action="append", help="Review this session (repeatable; default: new ones).")
    parser.add_argument("--core-token-budget", type=int)
    parser.add_argument("--core-min-uses", type=int)
    parser.add_argument("--out", type=Path, help="Also write the report as JSON here.")
    args = parser.parse_args(argv)

    report = asyncio.run(dream(args))
    print(report.markdown())
    if args.out:
        args.out.write_text(json.dumps(report.to_dict(), indent=2) + "\n")


if __name__ == "__main__":
    main()
