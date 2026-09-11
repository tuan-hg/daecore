from __future__ import annotations

import numpy as np

from daecore.admission.prototypes import RELEASE_BANDS, ProtoScorer, Prototype


def _scorer(tmp_path) -> ProtoScorer:
    prototypes = [
        Prototype(
            id="knowledge",
            archetype="knowledge",
            label="knowledge",
            source="test",
            content="knowledge",
        ),
        Prototype(
            id="junk",
            archetype="junk",
            label="junk",
            source="test",
            content="junk",
        ),
    ]

    def embed(texts: list[str]):
        return [
            np.asarray([1.0, 0.0])
            if text == "knowledge"
            else np.asarray([-1.0, 0.0])
            for text in texts
        ]

    return ProtoScorer(
        embed_fn=embed,
        embedder_fingerprint="test-embedder",
        prototypes=prototypes,
        cache_dir=tmp_path, bands=RELEASE_BANDS,
    )


def test_non_finite_sample_degrades_only_that_row(tmp_path):
    scorer = _scorer(tmp_path)

    scores = scorer.score_vectors(np.asarray([
        [1.0, 0.0],
        [np.nan, 1.0],
        [-1.0, 0.0],
    ]))

    assert [score.band for score in scores] == ["admit", "uncertain", "exclude"]
    assert scores[1].knowledge_sim == 0.0
    assert scores[1].junk_sim == 0.0
    assert scores[1].margin == 0.0
