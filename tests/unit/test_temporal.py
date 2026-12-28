from datetime import UTC, datetime, timedelta

import pytest

from memoria.retrieval.retriever import RRF_K, fuse
from memoria.retrieval.temporal import parse_time_range

# A Wednesday.
NOW = datetime(2026, 3, 18, 15, 30, tzinfo=UTC)
DAY = timedelta(days=1)


def midnight(year: int, month: int, day: int) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


@pytest.mark.parametrize(
    "query",
    [
        "What did I buy?",
        "How many weeks ago did I meet my aunt?",
        "How many days ago did I start the course?",
        "What's the last thing I said about Mayan ruins?",
    ],
)
def test_no_range(query: str) -> None:
    assert parse_time_range(query, NOW) is None


def test_past_n_units() -> None:
    r = parse_time_range("What did I cook in the past three months?", NOW)
    assert r is not None and r.end == NOW
    assert NOW - timedelta(days=95) <= r.start <= NOW - timedelta(days=85)
    r = parse_time_range("Which books did I read over the last 2 weeks?", NOW)
    assert r is not None and NOW - timedelta(days=16) <= r.start <= NOW - timedelta(days=13)


def test_n_units_ago_is_a_window_around_that_time() -> None:
    r = parse_time_range("What restaurant did I mention two weeks ago?", NOW)
    assert r is not None
    assert r.start < NOW - timedelta(days=14) < r.end < NOW


def test_named_month_this_year_or_last() -> None:
    r = parse_time_range("What did I buy in January?", NOW)
    assert r is not None and r.start <= midnight(2026, 1, 1) and r.end >= midnight(2026, 2, 1)
    r = parse_time_range("Where did I travel in November?", NOW)
    assert r is not None and r.start <= midnight(2025, 11, 1) < r.end <= midnight(2025, 12, 3)


def test_since_month_runs_to_now() -> None:
    r = parse_time_range("What have I changed since February?", NOW)
    assert r is not None and r.start <= midnight(2026, 2, 1) and r.end == NOW


def test_last_weekday_and_weekend() -> None:
    r = parse_time_range("Who did I see last Saturday?", NOW)
    assert r is not None and r.start <= midnight(2026, 3, 14) and r.end >= midnight(2026, 3, 15)
    assert r.end <= NOW
    r = parse_time_range("What did I do last weekend?", NOW)
    assert r is not None and r.start <= midnight(2026, 3, 14) and r.end >= midnight(2026, 3, 16)


def test_yesterday_this_month_before_today() -> None:
    r = parse_time_range("What did I eat yesterday?", NOW)
    assert r is not None and r.start <= midnight(2026, 3, 17) and r.end >= midnight(2026, 3, 18)
    r = parse_time_range("What did I spend this month?", NOW)
    assert r is not None and r.start <= midnight(2026, 3, 1) and r.end == NOW
    r = parse_time_range("What did I note before today?", NOW)
    assert r is not None and r.start is None and r.end == midnight(2026, 3, 18)


def test_phrase_is_reported() -> None:
    r = parse_time_range("Which plants did I buy in the past month?", NOW)
    assert r is not None and "past month" in r.phrase.lower()


def test_fuse_rewards_agreement() -> None:
    vector = {"a": 0.9, "b": 0.8, "c": 0.7}
    keyword = {"c": 5.0, "b": 1.0}
    fused = fuse(vector, keyword)
    assert set(fused) == {"a", "b", "c"}
    assert fused["b"] > fused["a"] and fused["c"] > fused["a"]
    assert fuse(vector, {"a": 1.0})["a"] == pytest.approx(1.0)


def test_fuse_ignores_ids_outside_the_first_ranking_but_counts_their_rank() -> None:
    fused = fuse({"a": 1.0}, {"x": 3.0, "a": 2.0})
    assert set(fused) == {"a"}
    assert fused["a"] == pytest.approx((1 / (RRF_K + 1) + 1 / (RRF_K + 2)) / (2 / (RRF_K + 1)))
