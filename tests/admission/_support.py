"""Shared deterministic admission-test fixtures."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from daecore.admission.prototypes import Prototype
from daecore.admission.student import StudentScore

_KNOW = [1.0, 0.0]
_JUNK = [0.0, 1.0]


class _AbstainingStudent:
    """Force the semantic fallback when a test is specifically about Stage 3."""

    fingerprint = "abstaining-student-test"
    shortcut_logit_min = 0.0

    @staticmethod
    def may_shortcut_stage1_reason(_reason):
        return True

    def score(self, _text):
        return StudentScore(0.0, "abstain", "test-abstention")


def _write(root: Path, rel: str, body: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


class _MarkerEmbedder:
    """Map marker substrings to deterministic vectors and retain call inputs."""

    def __init__(self, mapping: dict[str, list[float]], default: list[float]):
        self._mapping = mapping
        self._default = default
        self.calls: list[list[str]] = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        vectors = []
        for text in texts:
            vector = self._default
            for marker, candidate in self._mapping.items():
                if marker in text:
                    vector = candidate
                    break
            vectors.append(vector)
        return np.asarray(vectors, dtype=np.float64)


def _inject_stub_prototypes(monkeypatch):
    """Install a tiny orthonormal prototype set for deterministic margins."""

    prototypes = [
        Prototype(
            id="k1", archetype="readme", label="knowledge",
            source="daecore", content="KNOWMARK exemplar one",
        ),
        Prototype(
            id="k2", archetype="runbook", label="knowledge",
            source="daecore", content="KNOWMARK exemplar two",
        ),
        Prototype(
            id="j1", archetype="lockfile", label="junk",
            source="synthetic", content="JUNKMARK exemplar one",
        ),
        Prototype(
            id="j2", archetype="pure_data", label="junk",
            source="synthetic", content="JUNKMARK exemplar two",
        ),
    ]
    monkeypatch.setattr(
        "daecore.admission.prototypes.load_prototypes",
        lambda: list(prototypes),
    )
    return prototypes
