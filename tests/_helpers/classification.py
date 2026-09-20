"""Deterministic classifier fixtures shared by memory write and import tests."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')


class FakeClassifier:
    """A deterministic stand-in for the write classifier that counts its calls."""

    def __init__(self, *, facet: str = 'decision', classifier_version: str = 'clf-test',
                 tau_version: str = 'tau-test') -> None:
        self.facet = facet
        self.classifier_version = classifier_version
        self.tau_version = tau_version
        self.calls: list[str] = []

    def classify(self, content: str) -> Any:
        self.calls.append(content)
        return SimpleNamespace(
            content_types=[self.facet],
            posteriors={name: (0.95 if name == self.facet else 0.02) for name in FACETS},
            classifier_version=self.classifier_version,
            tau_version=self.tau_version,
        )


__all__ = ['FACETS', 'FakeClassifier']
