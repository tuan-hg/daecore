"""A deterministic facet classifier and synchronous labeling through the real labeler."""
from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')


class FakeClassifier:
    """Answers like the staged facet classifier and keeps every text it read."""

    def __init__(self, *, facet: str = 'decision', classifier_version: str = 'clf-test',
                 tau_version: str = 'tau-test') -> None:
        self.facet = facet
        self.classifier_version = classifier_version
        self.tau_version = tau_version
        self.contract_digest = hashlib.sha256(f'{classifier_version}|{tau_version}'.encode()).hexdigest()
        self.calls: list[str] = []
        self.released = 0

    def stamps(self) -> Any:
        return SimpleNamespace(
            content_types=(self.facet,),
            posteriors={name: (0.95 if name == self.facet else 0.02) for name in FACETS},
            classifier_version=self.classifier_version,
            tau_version=self.tau_version,
        )

    def prepare(self) -> None:
        pass

    def classify_batch(self, texts, *, on_progress=None) -> list[Any]:
        texts = list(texts)
        self.calls.extend(texts)
        return [self.stamps() for _ in texts]

    def release(self) -> None:
        self.released += 1


def use_classifier(monkeypatch, classifier: FakeClassifier | None) -> None:
    """Stage ``classifier``: its contract becomes current and loading returns it.

    ``None`` stages no classifier, as an installation without one.
    """
    from daecore import classifier_installation
    from daecore.inference.roles import classifier as role

    monkeypatch.setattr(classifier_installation, 'read_installation',
                        lambda *_args: classifier_installation.ClassifierInstallation(classifier is not None, 1))
    monkeypatch.setattr(role, 'current_contract', lambda: None if classifier is None else classifier.contract_digest)
    monkeypatch.setattr(role, 'load_default', lambda *_args, **_kwargs: classifier)


def label_owed(store, *, classifier: FakeClassifier, index_path: Path | str | None = None) -> int:
    """Label everything owed and due through the real labeler; returns how many labels it stored.

    Stage ``classifier`` with :func:`use_classifier` first. Without
    ``index_path`` only memories are labeled.
    """
    from daecore.daemon.labeler import Labeler
    from daecore.inference.roles.classifier import current_contract

    assert current_contract() == classifier.contract_digest, 'stage the classifier with use_classifier first'

    config = SimpleNamespace(index_path=Path(index_path) if index_path is not None
                             else Path(store.database.memory_dir) / 'no-index.db')
    labeler = Labeler(config, store, store.database.projection_worker_database(),
                      load_classifier=lambda: classifier)
    labeled = 0
    try:
        while (batch := labeler.label_batch()).planned:
            labeled += batch.labeled
    finally:
        labeler.close()
    return labeled


__all__ = ['FACETS', 'FakeClassifier', 'label_owed', 'use_classifier']
