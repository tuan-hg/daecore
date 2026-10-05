"""Deterministic embedder fakes shared across test packages."""

from __future__ import annotations


class FakeEmbedder:
    """Constant-vector embedder recording every batch it is asked to embed.

    Matches the production embedder protocol (``embed(texts, batch_size=...,
    parallel=...)`` yielding one vector per text) closely enough for indexer,
    admission, projection, and search tests.
    """

    def __init__(self, dim: int = 8, value: float = 0.1) -> None:
        self.dim = dim
        self.value = value
        self.calls: list[list[str]] = []

    def embed(self, texts, batch_size: int = 1, parallel=None):  # noqa: ARG002
        batch = list(texts)
        self.calls.append(batch)
        for _ in batch:
            yield [self.value] * self.dim

    def close(self):
        """No native allocation; retain the call log for assertions after release."""


__all__ = ["FakeEmbedder"]
