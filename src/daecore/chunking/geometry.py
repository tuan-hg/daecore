"""The passage geometry a build cuts with: the token counter, and the limit every passage must fit."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from daecore.chunking.counter import TokenBatch


class TotalTokenCounter(Protocol):
    """Count one complete single-passage input, including its template."""

    identity: str

    @property
    def offset_tokenizer(self) -> str: ...

    def count_total(self, text: str) -> int: ...

    def measure_batch(
        self, texts: Sequence[str], *, offset_tokenizer: str | None = None, parallel: bool = True,
    ) -> TokenBatch: ...


class PassageGeometry:
    """The counter every passage is measured with and the total-token limit it must fit, under every active
    tokenizer, template included."""

    def __init__(self, *, counter: TotalTokenCounter, max_total_tokens: int) -> None:
        if max_total_tokens < 1:
            raise ValueError("max_total_tokens must be positive")
        self.counter = counter
        self.max_total_tokens = int(max_total_tokens)


__all__ = ["PassageGeometry", "TotalTokenCounter"]
