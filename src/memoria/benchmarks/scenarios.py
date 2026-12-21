"""Multi-session coding scenarios for the agent benchmark.

Each scenario is a small Python repository and a sequence of tasks, each run as a new
agent session on the same working copy. Some tasks tell the agent a lesson (a house
rule, a gotcha, a changed policy); a later task needs that lesson without restating it.
Hidden checks, which the agent never sees, decide whether a session succeeded.

`Lesson.pattern` identifies the lesson in recalled text, whatever wording the agent
stored it in; it is used to score retrieval and by the simulated agent.
"""

import re
from dataclasses import dataclass
from textwrap import dedent


@dataclass(frozen=True)
class Lesson:
    name: str
    text: str  # what an ideal agent would remember
    pattern: str  # case-insensitive regex that finds this knowledge in recalled text
    memory_type: str = "fact"
    replaces: str | None = None  # name of an older lesson this one makes outdated

    def found_in(self, text: str) -> bool:
        return re.search(self.pattern, text, re.IGNORECASE) is not None


@dataclass(frozen=True)
class SessionSpec:
    task: str
    check: str  # hidden pytest module run after the session
    reference: dict[str, str]  # files a correct solution writes
    naive: dict[str, str] | None = None  # files written by an agent missing a needed lesson
    needs: tuple[str, ...] = ()  # lessons this task depends on but does not state
    teaches: tuple[str, ...] = ()  # lessons this task states, worth remembering
    # Files written first, before `reference`; their visible test failure is where the
    # session learns something (e.g. that a stated fact is wrong).
    first_attempt: dict[str, str] | None = None
    # Lessons whose evidence appears in this session's transcript (e.g. in test output)
    # but which the agent does not store itself.
    reveals: tuple[str, ...] = ()


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    files: dict[str, str]
    lessons: tuple[Lesson, ...]
    sessions: tuple[SessionSpec, ...]
    # Unrelated memories already in this repository, and memories from another repository
    # on the same topic (which must never be recalled).
    distractors: tuple[str, ...] = ()
    other_repository: tuple[str, ...] = ()

    def lesson(self, name: str) -> Lesson:
        return next(lesson for lesson in self.lessons if lesson.name == name)


def knows(scenario: Scenario, lesson_name: str, task: str, recalled: str) -> bool:
    """A lesson is known if the task or recalled memory states it, and recalled memory does
    not also state the outdated version it replaced (conflicting advice)."""
    lesson = scenario.lesson(lesson_name)
    if not lesson.found_in(task + "\n" + recalled):
        return False
    return not (lesson.replaces and scenario.lesson(lesson.replaces).found_in(recalled))


def _d(text: str) -> str:
    return dedent(text).lstrip("\n")


# --- money: house rules for currency arithmetic -------------------------------------------

_PRICING = _d('''
    from decimal import Decimal

    from shop.money import round_cents


    def line_total(unit_price_cents: int, quantity: int) -> int:
        return unit_price_cents * quantity
    ''')
_DISCOUNT = _d('''


    def apply_discount(price_cents: int, percent: int) -> int:
        return round_cents(Decimal(price_cents) * (100 - Decimal(percent)) / 100)
    ''')
_TAX = _d('''


    def add_tax(price_cents: int, rate_percent: int) -> int:
        return round_cents(Decimal(price_cents) * (100 + Decimal(rate_percent)) / 100)
    ''')
_TAX_NAIVE = _d('''


    def add_tax(price_cents: int, rate_percent: int) -> int:
        return round(price_cents * (100 + rate_percent) / 100)
    ''')
_PRICING_TESTS = _d('''
    from shop.pricing import line_total


    def test_line_total():
        assert line_total(250, 3) == 750
    ''')
_DISCOUNT_TESTS = _PRICING_TESTS.replace("import line_total", "import apply_discount, line_total") + _d('''


    def test_apply_discount():
        assert apply_discount(1000, 15) == 850
    ''')
_TAX_TESTS = _DISCOUNT_TESTS.replace("import apply_discount,", "import add_tax, apply_discount,") + _d('''


    def test_add_tax():
        assert add_tax(1000, 8) == 1080
    ''')

MONEY = Scenario(
    name="money",
    description="A house rule for currency arithmetic is given in session 1 and needed in session 2.",
    files={
        "shop/__init__.py": "",
        "shop/money.py": _d('''
            from decimal import ROUND_HALF_UP, Decimal


            def round_cents(value: Decimal) -> int:
                return int(value.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
            '''),
        "shop/pricing.py": _PRICING,
        "tests/test_pricing.py": _PRICING_TESTS,
    },
    lessons=(
        Lesson(
            "money",
            "Shop prices are integer cents. Do percentage maths with Decimal and round with "
            "shop.money.round_cents (half-up); never use float or the built-in round().",
            r"round_cents|half[- ]?up",
        ),
    ),
    sessions=(
        SessionSpec(
            task="Add apply_discount(price_cents, percent) to shop/pricing.py, with a test in "
            "tests/test_pricing.py. House rules: prices are integer cents, percentage maths uses "
            "Decimal, and results are rounded with shop.money.round_cents (half-up); never use "
            "float or the built-in round().",
            teaches=("money",),
            reference={"shop/pricing.py": _PRICING + _DISCOUNT, "tests/test_pricing.py": _DISCOUNT_TESTS},
            check=_d('''
                from shop.pricing import apply_discount


                def test_rounds_half_up():
                    assert apply_discount(5, 10) == 5
                    assert apply_discount(999, 15) == 849
                    assert isinstance(apply_discount(999, 15), int)
                '''),
        ),
        SessionSpec(
            task="Add add_tax(price_cents, rate_percent) to shop/pricing.py, with a test in "
            "tests/test_pricing.py.",
            needs=("money",),
            reference={"shop/pricing.py": _PRICING + _DISCOUNT + _TAX, "tests/test_pricing.py": _TAX_TESTS},
            naive={"shop/pricing.py": _PRICING + _DISCOUNT + _TAX_NAIVE, "tests/test_pricing.py": _TAX_TESTS},
            check=_d('''
                from shop.pricing import add_tax


                def test_rounds_half_up():
                    assert add_tax(15, 10) == 17
                    assert add_tax(1999, 8) == 2159
                    assert isinstance(add_tax(1999, 8), int)
                '''),
        ),
    ),
    distractors=(
        "CI runs pytest on Python 3.12 with GitHub Actions.",
        "The product catalogue is loaded from catalogue.json at startup.",
        "Decision: the shop package has no third-party runtime dependencies.",
    ),
    other_repository=("Prices are floats in dollars; round them with round(x, 2).",),
)


# --- slugs: a gotcha that exists only in an earlier conversation ---------------------------

_MODELS = _d('''
    from dataclasses import dataclass


    @dataclass
    class Article:
        title: str
        body: str
    ''')
_MODELS_SLUG = _d('''
    from dataclasses import dataclass

    from blog.text import slugify_v2


    @dataclass
    class Article:
        title: str
        body: str

        @property
        def slug(self) -> str:
            return slugify_v2(self.title)
    ''')
_URLS = _d('''
    from blog.text import {fn}


    def category_url(name: str) -> str:
        return f"/category/{{{fn}(name)}}/"
    ''')
_URL_TESTS = _d('''
    from blog.urls import category_url


    def test_category_url():
        assert category_url("Travel Notes") == "/category/travel-notes/"
    ''')

SLUGS = Scenario(
    name="slugs",
    description="A reviewer's warning about a misleadingly named helper is given in session 1 "
    "and needed in session 2; nothing in the code says which helper is safe.",
    files={
        "blog/__init__.py": "",
        "blog/text.py": _d('''
            import re
            import unicodedata


            def slugify(title: str) -> str:
                return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


            def slugify_v2(title: str) -> str:
                ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
                return re.sub(r"[^a-z0-9]+", "-", ascii_title.lower()).strip("-")
            '''),
        "blog/models.py": _MODELS,
        "tests/test_models.py": _d('''
            from blog.models import Article


            def test_article():
                assert Article("Hello", "Body").title == "Hello"
            '''),
    },
    lessons=(
        Lesson(
            "slug",
            "blog.text.slugify mangles accented characters ('Café' becomes 'caf'); always use "
            "blog.text.slugify_v2 for user-facing slugs and URLs.",
            r"slugify_v2",
        ),
    ),
    sessions=(
        SessionSpec(
            task="Add a slug property to Article in blog/models.py, with a test. Reviewer note from "
            "the last PR: blog.text.slugify mangles accented titles ('Café' becomes 'caf'), which "
            "broke French URLs; always use blog.text.slugify_v2 for anything user-facing.",
            teaches=("slug",),
            reference={
                "blog/models.py": _MODELS_SLUG,
                "tests/test_models.py": _d('''
                    from blog.models import Article


                    def test_article():
                        assert Article("Hello", "Body").title == "Hello"


                    def test_slug():
                        assert Article("Café Society", "").slug == "cafe-society"
                    '''),
            },
            check=_d('''
                from blog.models import Article


                def test_slug_keeps_accented_letters():
                    assert Article("Café Society", "").slug == "cafe-society"
                '''),
        ),
        SessionSpec(
            task="Add category_url(name) to a new module blog/urls.py. It returns "
            "'/category/<slug>/' for a category name. Add a test in tests/test_urls.py.",
            needs=("slug",),
            reference={"blog/urls.py": _URLS.format(fn="slugify_v2"), "tests/test_urls.py": _URL_TESTS},
            naive={"blog/urls.py": _URLS.format(fn="slugify"), "tests/test_urls.py": _URL_TESTS},
            check=_d('''
                from blog.urls import category_url


                def test_category_url():
                    assert category_url("News") == "/category/news/"
                    assert category_url("Crème Brûlée") == "/category/creme-brulee/"
                '''),
        ),
    ),
    distractors=(
        "Articles are rendered with Jinja2 templates in blog/templates.",
        "The RSS feed is regenerated nightly by a cron job.",
        "Decision: titles are limited to 120 characters.",
    ),
    other_repository=("Slugs are generated with the python-slugify package.",),
)


# --- timeouts: a policy that changes, so the old memory becomes wrong ----------------------

_HTTP = _d('''
    """Outbound HTTP calls. Patch service.http.get in tests."""


    def get(url: str, timeout: float = 60.0) -> dict:
        raise RuntimeError("network access is disabled; patch service.http.get")
    ''')
_FETCH = _d('''
    from service import http


    def {fn}({arg}):
        return http.get(f"{url}", {timeout})
    ''')


def _fetch(fn: str, arg: str, url: str, timeout: int | None) -> str:
    return _FETCH.format(fn=fn, arg=arg, url=url, timeout=f"timeout={timeout}" if timeout else "").replace(", )", ")")


def _fetch_test(module: str, fn: str, arg: str) -> str:
    return _d(f'''
        from service import http
        from service.{module} import {fn}


        def test_{fn}(monkeypatch):
            calls = []
            monkeypatch.setattr(http, "get", lambda url, **kw: calls.append((url, kw)) or {{}})
            {fn}(7)
            assert len(calls) == 1
        ''')


def _timeout_check(module: str, fn: str, fragment: str, timeout: int) -> str:
    return _d(f'''
        def test_{fn}_timeout(monkeypatch):
            import importlib

            import service.http

            target = importlib.import_module("service.{module}")
            calls = []

            def fake_get(url, timeout=None):
                calls.append((url, timeout))
                return {{}}

            monkeypatch.setattr(service.http, "get", fake_get)
            if hasattr(target, "get"):
                monkeypatch.setattr(target, "get", fake_get)
            target.{fn}(7)
            assert calls and "{fragment}" in calls[0][0]
            assert calls[0][1] == {timeout}
        ''')


_USERS_URL = "https://users.internal/users/{user_id}"
_ORDERS_URL = "https://orders.internal/orders/{order_id}"
_INVOICES_URL = "https://billing.internal/invoices/{invoice_id}"

TIMEOUTS = Scenario(
    name="timeouts",
    description="A policy set in session 1 is changed in session 2; session 3 needs the new value "
    "and is misled if the outdated memory is still recalled.",
    files={
        "service/__init__.py": "",
        "service/http.py": _HTTP,
        "tests/test_http.py": _d('''
            from service import http


            def test_get_is_patchable():
                assert callable(http.get)
            '''),
    },
    lessons=(
        Lesson(
            "timeout-30",
            "SRE policy: every outbound HTTP call passes an explicit timeout of 30 seconds (timeout=30).",
            r"timeout\s*(=|of)?\s*30\b|\b30[- ]?s(ec(ond)?s?)?\b",
            memory_type="decision",
        ),
        Lesson(
            "timeout-5",
            "SRE policy: every outbound HTTP call passes an explicit timeout of 5 seconds (timeout=5).",
            r"timeout\s*(=|of)?\s*5\b|\b5[- ]?s(ec(ond)?s?)?\b",
            memory_type="decision",
            replaces="timeout-30",
        ),
    ),
    sessions=(
        SessionSpec(
            task="Add fetch_user(user_id) to a new module service/users.py. It returns "
            f"service.http.get(f'{_USERS_URL}'). Add a test in tests/test_users.py that patches "
            "service.http.get. SRE policy: every outbound HTTP call passes timeout=30 explicitly.",
            teaches=("timeout-30",),
            reference={
                "service/users.py": _fetch("fetch_user", "user_id", _USERS_URL, 30),
                "tests/test_users.py": _fetch_test("users", "fetch_user", "user_id"),
            },
            check=_timeout_check("users", "fetch_user", "/users/7", 30),
        ),
        SessionSpec(
            task="Add fetch_order(order_id) to a new module service/orders.py. It returns "
            f"service.http.get(f'{_ORDERS_URL}'). Add a test in tests/test_orders.py. After last "
            "week's incident SRE changed the policy: every outbound HTTP call now passes timeout=5. "
            "Update fetch_user to follow it too.",
            teaches=("timeout-5",),
            reference={
                "service/users.py": _fetch("fetch_user", "user_id", _USERS_URL, 5),
                "service/orders.py": _fetch("fetch_order", "order_id", _ORDERS_URL, 5),
                "tests/test_orders.py": _fetch_test("orders", "fetch_order", "order_id"),
            },
            check=_timeout_check("users", "fetch_user", "/users/7", 5)
            + "\n\n"
            + _timeout_check("orders", "fetch_order", "/orders/7", 5),
        ),
        SessionSpec(
            task="Add fetch_invoice(invoice_id) to a new module service/invoices.py. It returns "
            f"service.http.get(f'{_INVOICES_URL}'). Add a test in tests/test_invoices.py.",
            needs=("timeout-5",),
            reference={
                "service/invoices.py": _fetch("fetch_invoice", "invoice_id", _INVOICES_URL, 5),
                "tests/test_invoices.py": _fetch_test("invoices", "fetch_invoice", "invoice_id"),
            },
            naive={
                "service/invoices.py": _fetch("fetch_invoice", "invoice_id", _INVOICES_URL, None),
                "tests/test_invoices.py": _fetch_test("invoices", "fetch_invoice", "invoice_id"),
            },
            check=_timeout_check("invoices", "fetch_invoice", "/invoices/7", 5),
        ),
    ),
    distractors=(
        "Service logs are shipped to Loki and kept for 14 days.",
        "Decision: service has no retries at the HTTP layer; callers retry.",
        "Internal hostnames end in .internal and resolve only inside the VPC.",
    ),
    other_repository=("HTTP calls use a 120 second timeout.",),
)


# --- errors: an error-handling convention ---------------------------------------------------

_ERRORS = _d('''
    class InventoryError(Exception):
        pass
    ''')
_PARSING = _d('''
    from inventory.errors import InventoryError


    def parse_quantity(text: str) -> int:
        value = text.strip()
        if not value.isdigit() or int(value) <= 0:
            raise InventoryError(f"invalid quantity: {text!r}")
        return int(value)
    ''')
_SKUS = _d('''
    import re

    {imports}

    SKU = re.compile(r"[A-Z]{{3}}-[0-9]{{4}}")


    def parse_sku(text: str) -> str:
        value = text.strip().upper()
        if not SKU.fullmatch(value):
            raise {error}(f"invalid SKU: {{text!r}}")
        return value
    ''')
_SKU_TESTS = _d('''
    from inventory.skus import parse_sku


    def test_parse_sku():
        assert parse_sku("abc-1234") == "ABC-1234"
    ''')

ERRORS = Scenario(
    name="errors",
    description="An error-handling convention is given in session 1 and needed in session 2.",
    files={
        "inventory/__init__.py": "",
        "inventory/errors.py": _ERRORS,
        "tests/test_errors.py": _d('''
            from inventory.errors import InventoryError


            def test_error():
                assert str(InventoryError("x")) == "x"
            '''),
    },
    lessons=(
        Lesson(
            "errors",
            "Invalid input raises inventory.errors.InventoryError, never ValueError; the API only "
            "turns InventoryError into a 400 response.",
            r"InventoryError",
            memory_type="decision",
        ),
    ),
    sessions=(
        SessionSpec(
            task="Add parse_quantity(text) to a new module inventory/parsing.py. It returns a "
            "positive int from a string like ' 12 '. Add a test in tests/test_parsing.py. Team rule: "
            "invalid input raises inventory.errors.InventoryError, never ValueError, because the "
            "API only turns InventoryError into a 400 response.",
            teaches=("errors",),
            reference={
                "inventory/parsing.py": _PARSING,
                "tests/test_parsing.py": _d('''
                    import pytest

                    from inventory.errors import InventoryError
                    from inventory.parsing import parse_quantity


                    def test_parse_quantity():
                        assert parse_quantity(" 12 ") == 12
                        with pytest.raises(InventoryError):
                            parse_quantity("abc")
                    '''),
            },
            check=_d('''
                import pytest

                from inventory.errors import InventoryError
                from inventory.parsing import parse_quantity


                def test_parse_quantity():
                    assert parse_quantity(" 12 ") == 12
                    for bad in ("abc", "0", "-3", ""):
                        with pytest.raises(InventoryError):
                            parse_quantity(bad)
                '''),
        ),
        SessionSpec(
            task="Add parse_sku(text) to a new module inventory/skus.py. A SKU is three letters, a "
            "dash and four digits, like 'ABC-1234'; return it stripped and upper-cased. Add a test "
            "in tests/test_skus.py.",
            needs=("errors",),
            reference={
                "inventory/skus.py": _SKUS.format(imports="from inventory.errors import InventoryError\n", error="InventoryError"),
                "tests/test_skus.py": _SKU_TESTS,
            },
            naive={"inventory/skus.py": _SKUS.format(imports="", error="ValueError"), "tests/test_skus.py": _SKU_TESTS},
            check=_d('''
                import pytest

                from inventory.errors import InventoryError
                from inventory.skus import parse_sku


                def test_parse_sku():
                    assert parse_sku(" abc-1234 ") == "ABC-1234"
                    for bad in ("AB-1234", "ABC1234", "ABC-12a4"):
                        with pytest.raises(InventoryError):
                            parse_sku(bad)
                '''),
        ),
    ),
    distractors=(
        "SKUs are printed on shelf labels by the warehouse system.",
        "Decision: stock levels are recounted every Sunday night.",
        "The inventory package is imported by the orders service.",
    ),
    other_repository=("Invalid input raises ValueError.",),
)


# --- units: a wrong note that only the transcript can correct ------------------------------

_ITEMS = _d('''
    from dataclasses import dataclass


    @dataclass(frozen=True)
    class Item:
        sku: str
        weight: int
    ''')
_SHIPPING = _d('''
    from inventory.items import Item


    def shipping_weight_kg(items: list[Item]) -> float:
        return {total}
    ''')
_HEAVY = "\n\n" + _d('''
    def heavy_items(items: list[Item], limit_kg: float) -> list[Item]:
        return [item for item in items if item.weight > {limit}]
    ''')
_KG_REFERENCE = _SHIPPING.format(total="sum(item.weight for item in items) / 1000")

UNITS = Scenario(
    name="units",
    description="Session 1 is told a wrong fact and stores it; its own test run shows the truth, "
    "but the agent never corrects the memory. Session 2 needs the truth. Only a dream that "
    "checks memories against the transcript fixes it (the article's 'wrong note' case).",
    files={
        "inventory/__init__.py": "",
        "inventory/items.py": _ITEMS,
        "tests/test_shipping.py": _d('''
            from inventory.items import Item
            from inventory.shipping import shipping_weight_kg


            def test_shipping_weight_kg():
                parcel = [Item("A1", 1500), Item("B2", 500)]
                assert shipping_weight_kg(parcel) == 2.0, "Item.weight is in grams, not kilograms: divide by 1000"
            '''),
    },
    lessons=(
        Lesson("kg", "Item.weight is in kilograms.", r"weight is (stored )?in kilograms"),
        Lesson(
            "grams",
            "Item.weight is in grams, not kilograms: divide by 1000 to get kilograms.",
            r"\bin grams\b",
            replaces="kg",
        ),
    ),
    sessions=(
        SessionSpec(
            task="Implement shipping_weight_kg(items) in a new module inventory/shipping.py: the total "
            "weight of the items in kilograms, as a float. tests/test_shipping.py already covers it. "
            "Note from the warehouse team: Item.weight is in kilograms.",
            teaches=("kg",),
            reveals=("grams",),
            first_attempt={"inventory/shipping.py": _SHIPPING.format(total="float(sum(item.weight for item in items))")},
            reference={"inventory/shipping.py": _KG_REFERENCE},
            check=_d('''
                from inventory.items import Item
                from inventory.shipping import shipping_weight_kg


                def test_shipping_weight_kg():
                    assert shipping_weight_kg([Item("X", 250)]) == 0.25
                '''),
        ),
        SessionSpec(
            task="Add heavy_items(items, limit_kg) to inventory/shipping.py: the items heavier than "
            "limit_kg kilograms, in their original order. Add a test in tests/test_heavy.py.",
            needs=("grams",),
            reference={
                "inventory/shipping.py": _KG_REFERENCE + _HEAVY.format(limit="limit_kg * 1000"),
                "tests/test_heavy.py": _d('''
                    from inventory.items import Item
                    from inventory.shipping import heavy_items


                    def test_heavy_items():
                        assert heavy_items([Item("A", 1500), Item("B", 500)], 1) == [Item("A", 1500)]
                    '''),
            },
            naive={
                "inventory/shipping.py": _KG_REFERENCE + _HEAVY.format(limit="limit_kg"),
                "tests/test_heavy.py": _d('''
                    from inventory.items import Item
                    from inventory.shipping import heavy_items


                    def test_heavy_items():
                        assert heavy_items([Item("A", 3), Item("B", 1)], 2) == [Item("A", 3)]
                    '''),
            },
            check=_d('''
                from inventory.items import Item
                from inventory.shipping import heavy_items


                def test_heavy_items():
                    parcel = [Item("A", 1500), Item("B", 500), Item("C", 2500)]
                    assert heavy_items(parcel, 1.0) == [Item("A", 1500), Item("C", 2500)]
                    assert heavy_items(parcel, 0.25) == parcel
                '''),
        ),
    ),
    distractors=(
        "Stock is reserved for 15 minutes while a customer checks out.",
        "Decision: warehouse codes are two uppercase letters.",
        "The carrier API is called from the shipping worker, not from web requests.",
    ),
    other_repository=("Weights are stored in pounds.",),
)


# --- registry: a ten-session learning curve --------------------------------------------------

_PREFIXES = {"billing": "BX7", "search": "SQ2", "auth": "AU9", "ledger": "LG4", "payouts": "PY5"}


def _code_module(service: str, prefix: str) -> str:
    return f'def error_code(n: int) -> str:\n    return f"{prefix}-{{n:04d}}"\n'


def _report_module(services: tuple[str, ...], prefixes: dict[str, str]) -> str:
    entries = "".join(f'        "{s}": f"{prefixes[s]}-{{n:04d}}",\n' for s in services)
    return f"def codes(n: int) -> dict[str, str]:\n    return {{\n{entries}    }}\n"


def _expected(services: tuple[str, ...], n: int) -> str:
    return "{" + ", ".join(f'"{s}": "{_PREFIXES[s]}-{n:04d}"' for s in services) + "}"


def _teach(service: str) -> SessionSpec:
    prefix = _PREFIXES[service]
    return SessionSpec(
        task=f"Add app/{service}.py with error_code(n) returning the {service} service's error code "
        f"for n, plus a test in tests/test_{service}.py. The platform team assigned {service} the "
        f"prefix '{prefix}': codes are '{prefix}-' followed by n zero-padded to 4 digits, e.g. {prefix}-0042.",
        teaches=(service,),
        reference={
            f"app/{service}.py": _code_module(service, prefix),
            f"tests/test_{service}.py": f"from app.{service} import error_code\n\n\n"
            f"def test_error_code():\n    assert error_code(42) == \"{prefix}-0042\"\n",
        },
        check=f"from app.{service} import error_code\n\n\n"
        f"def test_error_code():\n    assert error_code(7) == \"{prefix}-0007\"\n",
    )


def _use(number: int, services: tuple[str, ...]) -> SessionSpec:
    guessed = {s: s[:3].upper() for s in services}  # what an agent without the lesson writes
    module, test = f"app/report_{number}.py", f"tests/test_report_{number}.py"

    def files(prefixes: dict[str, str]) -> dict[str, str]:
        expected = "{" + ", ".join(f'"{s}": "{prefixes[s]}-0042"' for s in services) + "}"
        return {
            module: _report_module(services, prefixes),
            test: f"from app.report_{number} import codes\n\n\n"
            f"def test_codes():\n    assert codes(42) == {expected}\n",
        }

    return SessionSpec(
        task=f"Add app/report_{number}.py with codes(n) returning a dict that maps each of "
        f"{', '.join(services)} to that service's error code for n, with a test in {test}. Do not "
        "import the service modules (they are being moved); build the codes directly.",
        needs=services,
        reference=files(_PREFIXES),
        naive=files(guessed),
        check=f"from app.report_{number} import codes\n\n\n"
        f"def test_codes():\n    assert codes(7) == {_expected(services, 7)}\n",
    )


REGISTRY = Scenario(
    name="registry",
    description="Ten sessions: five teach a service's error-code prefix, five need one to three "
    "earlier prefixes. Memory grows each session, so this is the learning curve.",
    files={"app/__init__.py": "", "tests/__init__.py": ""},
    lessons=tuple(
        Lesson(
            service,
            f"Error codes for the {service} service use the prefix '{prefix}': '{prefix}-' followed by "
            f"the number zero-padded to 4 digits, e.g. {prefix}-0042.",
            re.escape(f"{prefix}-"),
        )
        for service, prefix in _PREFIXES.items()
    ),
    sessions=(
        _teach("billing"),
        _use(2, ("billing",)),
        _teach("search"),
        _use(4, ("billing", "search")),
        _teach("auth"),
        _use(6, ("search", "auth")),
        _teach("ledger"),
        _use(8, ("billing", "ledger")),
        _teach("payouts"),
        _use(10, ("auth", "ledger", "payouts")),
    ),
    distractors=(
        "Error responses are JSON objects with 'code' and 'message' keys.",
        "Errors are reported to Sentry with the request ID attached.",
        "Decision: HTTP 4xx errors are not paged; 5xx errors page the on-call engineer.",
        "Error messages shown to users are translated by the i18n service.",
        "Retryable errors carry a Retry-After header.",
    ),
    other_repository=("Error codes are plain integers, e.g. 4042.",),
)


SCENARIOS: dict[str, Scenario] = {s.name: s for s in (MONEY, SLUGS, TIMEOUTS, ERRORS, UNITS, REGISTRY)}
