"""Embedder-specific eligibility floors for foreign workspace rows."""
from __future__ import annotations

from pathlib import Path

from daecore.retrieval.searcher import (
    _DEFAULT_FOREIGN_DENSE_FLOOR,
    SemanticSearcher,
    _foreign_dense_floor_for,
)


def test_gte_gets_its_calibrated_foreign_floor() -> None:
    assert _foreign_dense_floor_for('Alibaba-NLP/gte-modernbert-base') == 0.64


def test_unmapped_embedders_keep_the_conservative_default() -> None:
    assert _DEFAULT_FOREIGN_DENSE_FLOOR == 0.30
    assert _foreign_dense_floor_for('BAAI/bge-base-en-v1.5') == 0.30
    assert _foreign_dense_floor_for('daecore/bge-base-lora') == 0.30


def test_searcher_stamps_the_configured_embedders_floor() -> None:
    missing = str(Path(__file__).with_name('missing-foreign-floor-index.db'))
    gte = SemanticSearcher(
        missing,
        embedder_model='Alibaba-NLP/gte-modernbert-base',
    )
    bge = SemanticSearcher(
        missing,
        embedder_model='BAAI/bge-base-en-v1.5',
    )

    assert gte._foreign_dense_floor == 0.64
    assert bge._foreign_dense_floor == 0.30
    assert gte._resolved_foreign_floor(-1.0) == 0.64
    assert bge._resolved_foreign_floor(-1.0) == 0.30
    assert gte._resolved_foreign_floor(None) is None
    assert gte._resolved_foreign_floor(0.71) == 0.71
