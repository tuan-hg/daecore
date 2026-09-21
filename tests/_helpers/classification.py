"""Run queued classification stages synchronously with an injected classifier."""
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


def complete_pending_classification(store, *, classifier: Any) -> list[str]:
    """Finish every queued classification stage through the real completion path.

    ``classifier=None`` means no classifier is available: each stage completes
    without a stamp, exactly as the drainer would. Returns the outcome names.
    """
    from daecore.memory.deferred_classification import classify_obligation

    outcomes: list[str] = []
    for item in store.backend.pending_projection():
        if item.op == 'classify':
            outcomes.append(classify_obligation(store, item, classifier=classifier))
    return outcomes


__all__ = ['FACETS', 'FakeClassifier', 'complete_pending_classification']
