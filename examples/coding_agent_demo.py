"""Two independent coding-agent sessions sharing knowledge only through Memoria.

Session 1 adds a discount helper to a small shop package and learns its conventions.
Session 2 runs in a new process with a new MCP server and session ID, adds a tax helper,
and gets those conventions back from `recall`.

    uv run uvicorn memoria.main:app --port 8000          # in another terminal
    uv run python examples/coding_agent_demo.py           # scripted, no model needed
    LLM_MODEL=gpt-4.1-mini OPENAI_API_KEY=... uv run python examples/coding_agent_demo.py --llm
    LLM_BASE_URL=http://localhost:11434/v1 LLM_MODEL=qwen2.5:7b uv run python examples/coding_agent_demo.py --llm
"""

import argparse
import asyncio
import tempfile
import textwrap
import uuid
from pathlib import Path

from memoria.agent.cli import run_session
from memoria.agent.llm import LLM, OpenAICompatibleLLM, ScriptedLLM

SHOP_FILES = {
    "shop/__init__.py": "",
    "shop/money.py": textwrap.dedent('''\
        """All prices are integer cents. Never use floats for money."""
        from decimal import ROUND_HALF_UP, Decimal


        def round_cents(value: Decimal) -> int:
            """Round a Decimal amount of cents half-up to whole cents."""
            return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        '''),
    "shop/pricing.py": textwrap.dedent('''\
        from decimal import Decimal

        from shop.money import round_cents


        def line_total(unit_price_cents: int, quantity: int) -> int:
            return unit_price_cents * quantity
        '''),
    "tests/test_pricing.py": textwrap.dedent('''\
        from shop.pricing import line_total


        def test_line_total():
            assert line_total(250, 3) == 750
        '''),
}

TASK_1 = "Add apply_discount(price_cents, percent) to shop/pricing.py, with a test in tests/test_pricing.py."
TASK_2 = "Add add_tax(price_cents, rate_percent) to shop/pricing.py, with a test in tests/test_pricing.py."

CONVENTIONS = [
    ("Shop prices are integer cents; never use floats for money. Do percentage maths with "
     "Decimal and round with shop.money.round_cents (half-up).", "fact"),
    ("Tests live in tests/test_pricing.py and run with pytest from the repository root.", "fact"),
]

PRICING_WITH_DISCOUNT = SHOP_FILES["shop/pricing.py"] + textwrap.dedent('''\


    def apply_discount(price_cents: int, percent: int) -> int:
        return round_cents(Decimal(price_cents) * (100 - Decimal(percent)) / 100)
    ''')

PRICING_WITH_TAX = PRICING_WITH_DISCOUNT + textwrap.dedent('''\


    def add_tax(price_cents: int, rate_percent: int) -> int:
        return round_cents(Decimal(price_cents) * (100 + Decimal(rate_percent)) / 100)
    ''')

TESTS_WITH_DISCOUNT = textwrap.dedent('''\
    from shop.pricing import apply_discount, line_total


    def test_line_total():
        assert line_total(250, 3) == 750


    def test_apply_discount_rounds_half_up():
        assert apply_discount(999, 15) == 849
    ''')

TESTS_WITH_TAX = TESTS_WITH_DISCOUNT.replace("apply_discount, line_total", "add_tax, apply_discount, line_total") + (
    "\n\ndef test_add_tax_rounds_half_up():\n    assert add_tax(1999, 8) == 2159\n"
)


def scripted_session_1() -> ScriptedLLM:
    return ScriptedLLM([
        [("recall", {"query": TASK_1})],
        [("list_files", {})],
        [("read_file", {"path": "shop/pricing.py"}), ("read_file", {"path": "shop/money.py"})],
        [("write_file", {"path": "shop/pricing.py", "content": PRICING_WITH_DISCOUNT}),
         ("write_file", {"path": "tests/test_pricing.py", "content": TESTS_WITH_DISCOUNT})],
        [("run_tests", {})],
        [("remember", {"content": content, "memory_type": kind}) for content, kind in CONVENTIONS],
        "Added apply_discount using Decimal and round_cents, with a test. Tests pass.",
    ])


def scripted_session_2() -> ScriptedLLM:
    # Goes straight to the edit: the conventions it needs come from recall, not from reading money.py.
    return ScriptedLLM([
        [("recall", {"query": TASK_2})],
        [("read_file", {"path": "shop/pricing.py"})],
        [("write_file", {"path": "shop/pricing.py", "content": PRICING_WITH_TAX}),
         ("write_file", {"path": "tests/test_pricing.py", "content": TESTS_WITH_TAX})],
        [("run_tests", {})],
        "Added add_tax following the remembered cents and rounding conventions. Tests pass.",
    ])


def create_workspace(root: Path) -> Path:
    for path, content in SHOP_FILES.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(content)
    return root


async def main(use_llm: bool, api_url: str | None) -> None:
    repository_id = f"demo/shop-{uuid.uuid4().hex[:6]}"
    with tempfile.TemporaryDirectory() as tmp:
        workspace = create_workspace(Path(tmp))
        for number, task, scripted in ((1, TASK_1, scripted_session_1), (2, TASK_2, scripted_session_2)):
            llm: LLM = OpenAICompatibleLLM.from_env() if use_llm else scripted()
            print(f"\n=== Session {number}: {task}")
            result = await run_session(llm, workspace, task, api_url=api_url, repository_id=repository_id)
            recalled = next((e.output for e in result.events if e.name == "recall"), None)
            if number == 2 and recalled:
                print("\nSession 2 recalled from session 1:\n" + textwrap.indent(recalled, "  "))
            print(f"\n{result.final_message}")
        print(f"\nMemories are stored under repository_id={repository_id!r}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="Use LLM_MODEL / LLM_BASE_URL instead of the script.")
    parser.add_argument("--api-url", help="Memoria API URL (default: $MEMORIA_API_URL or http://localhost:8000).")
    args = parser.parse_args()
    asyncio.run(main(args.llm, args.api_url))
