from types import SimpleNamespace

import numpy as np
import pytest

from memoria.database.models import MemoryType
from memoria.retrieval.selection import Candidate, select
from memoria.retrieval.tokens import (
    CharacterTokenCounter,
    TiktokenCounter,
    build_token_counter,
    render_memory,
)


def candidate(name: str, relevance: float, tokens: int = 10, vector: list[float] | None = None) -> Candidate[str]:
    return Candidate(name, relevance, tokens, np.array(vector) if vector is not None else None)


def names(candidates: list[Candidate[str]]) -> list[str]:
    return [c.item for c in candidates]


class TestTokenCounters:
    def test_character_counter_rounds_up(self) -> None:
        counter = CharacterTokenCounter()
        assert counter.count("") == 0
        assert counter.count("abcd") == 1
        assert counter.count("abcde") == 2

    def test_tiktoken_counts_tokens(self) -> None:
        counter = TiktokenCounter("o200k_base")
        assert counter.name == "tiktoken:o200k_base"
        assert counter.count("hello world") == 2
        assert counter.count("<|endoftext|>") > 1  # special tokens are counted as text

    def test_build_rejects_unknown_counter(self) -> None:
        assert isinstance(build_token_counter("chars", "unused"), CharacterTokenCounter)
        with pytest.raises(ValueError):
            build_token_counter("words", "unused")

    def test_render_memory_includes_type(self) -> None:
        memory = SimpleNamespace(memory_type=MemoryType.HYPOTHESIS, content="refunds time out")
        assert render_memory(memory) == "- [hypothesis] refunds time out"


class TestSelection:
    def test_without_budget_or_diversity_takes_top_k_in_order(self) -> None:
        result = select([candidate("a", 0.9), candidate("b", 0.8), candidate("c", 0.7)], max_items=2)
        assert names(result.selected) == ["a", "b"]
        assert result.total_tokens == 20
        assert result.omitted_for_budget == 0

    def test_budget_skips_candidates_that_do_not_fit(self) -> None:
        pool = [candidate("big", 0.9, tokens=80), candidate("mid", 0.8, tokens=30), candidate("small", 0.7, tokens=15)]
        result = select(pool, max_items=10, token_budget=50)
        assert names(result.selected) == ["mid", "small"]
        assert result.total_tokens == 45
        assert result.omitted_for_budget == 1

    def test_budget_smaller_than_every_candidate_selects_nothing(self) -> None:
        result = select([candidate("a", 0.9, tokens=20)], max_items=5, token_budget=10)
        assert result.selected == []
        assert result.omitted_for_budget == 1

    def test_diversity_penalises_near_duplicates(self) -> None:
        pool = [
            candidate("redis-1", 0.90, vector=[1.0, 0.0]),
            candidate("redis-2", 0.88, vector=[0.99, 0.14]),
            candidate("postgres", 0.70, vector=[0.0, 1.0]),
        ]
        assert names(select(pool, max_items=2).selected) == ["redis-1", "redis-2"]
        assert names(select(pool, max_items=2, diversity=0.5).selected) == ["redis-1", "postgres"]

    def test_full_diversity_still_starts_with_most_relevant(self) -> None:
        pool = [candidate("a", 0.9, vector=[1.0, 0.0]), candidate("b", 0.1, vector=[0.0, 1.0])]
        assert names(select(pool, max_items=1, diversity=1.0).selected) == ["a"]

    def test_candidates_without_vectors_are_never_penalised(self) -> None:
        pool = [candidate("a", 0.9, vector=[1.0, 0.0]), candidate("b", 0.8), candidate("c", 0.7, vector=[1.0, 0.0])]
        assert names(select(pool, max_items=2, diversity=0.5).selected) == ["a", "b"]

    def test_rejects_invalid_diversity(self) -> None:
        with pytest.raises(ValueError):
            select([], max_items=1, diversity=1.5)
