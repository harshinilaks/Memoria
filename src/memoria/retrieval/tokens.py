"""Token counting for context-budget selection."""

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Protocol

from memoria.core.config import settings
from memoria.database.models import Memory

if TYPE_CHECKING:
    import tiktoken


class TokenCounter(Protocol):
    name: str

    def count(self, text: str) -> int: ...


class TiktokenCounter:
    """Exact counts for OpenAI tokenizers; a close estimate for other LLMs.
    The encoding file is downloaded on first use (set TIKTOKEN_CACHE_DIR to persist it)."""

    def __init__(self, encoding: str = "o200k_base"):
        self.name = f"tiktoken:{encoding}"
        self._encoding_name = encoding
        self._encoding: "tiktoken.Encoding | None" = None

    def count(self, text: str) -> int:
        if self._encoding is None:
            import tiktoken

            self._encoding = tiktoken.get_encoding(self._encoding_name)
        return len(self._encoding.encode(text, disallowed_special=()))


class CharacterTokenCounter:
    """Offline estimate of about 4 characters per token, used by tests."""

    name = "chars/4"

    def count(self, text: str) -> int:
        return math.ceil(len(text) / 4)


def build_token_counter(kind: str, encoding: str) -> TokenCounter:
    if kind == "tiktoken":
        return TiktokenCounter(encoding)
    if kind == "chars":
        return CharacterTokenCounter()
    raise ValueError(f"Unknown token counter '{kind}'. Expected 'tiktoken' or 'chars'.")


@lru_cache
def get_token_counter() -> TokenCounter:
    """FastAPI dependency returning the configured counter (one instance per process)."""
    return build_token_counter(settings.token_counter, settings.token_encoding)


def render_memory(memory: Memory) -> str:
    """One line of the context block handed to an agent."""
    label = memory.memory_type.value
    if getattr(memory, "verified_at", None) is not None:
        label += ", verified"
    return f"- [{label}] {memory.content}"
