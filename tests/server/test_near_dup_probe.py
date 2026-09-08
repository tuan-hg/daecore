"""Production near-duplicate probe -- rowid -> memory_id + raw-cosine + fail-soft.

The probe factory (``lifecycle._make_near_dup_probe``) is what the daemon wires
into the engine when ``[memory] near_dup_dedup`` is on. These tests drive it with
a FAKE searcher + FAKE model installed on the daemon singletons (no ONNX, no real
index) to pin three things the engine-level stub tests cannot:

  1. it selects the highest-cosine MEMORY row (corpus rows excluded) and returns
     its RAW cosine -- not the RRF-fused recall score;
  2. it is WARMTH-GATED -- a cold daemon (``_state._searcher`` / ``_state._model``
     unset) returns None instead of forcing a multi-minute cold ONNX build on the
     drainer thread inside the store lock;
  3. every degraded path (empty index, no memory rows, no in-set hit, no
     memory_id, embed error) returns None so the engine inserts as new.

The probe swallows every exception by design, so a fake whose signature drifts
from the production searcher would turn a real TypeError into a silent "no
duplicate exists" and pass. ``test_the_fake_matches_the_production_signature``
is what keeps that from happening again.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

from tests._helpers.evidence_ids import mem_ref

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import pytest  # noqa: E402

from daecore.server import lifecycle as L  # noqa: E402


class _FakeSearcher:
    """No-ONNX stand-in exposing only the surface the probe touches."""
    chunk_count = 3

    conn = SimpleNamespace(execute=lambda *_args: SimpleNamespace(fetchone=lambda: (1,)))

    def read_snapshot(self, **_kwargs):
        from contextlib import nullcontext

        return nullcontext()

    def _dense_retrieve(self, query_embedding, top_n, *, selection=None):
        # Ranked WITHIN the memory set: 12 is corpus and cannot appear at all.
        pairs = [(11, 0.95), (10, 0.40)]
        return pairs if top_n is None else pairs[:top_n]

    def _fetch_rows(self, atom_ids, *, selection=None):
        assert atom_ids == [11]
        return [{'memory_id': mem_ref('target_11')}]

    def _row_get(self, row, key):
        return row.get(key)


class _FakeModel:
    def embed(self, texts, **kw):
        assert kw.get('input_role') == 'passage'
        return [[0.1, 0.2, 0.3] for _ in texts]


@pytest.fixture
def warm(monkeypatch):
    """Install warm singletons so the probe's warmth gate passes."""
    monkeypatch.setattr(L._state, '_searcher', _FakeSearcher())
    monkeypatch.setattr(L._state, '_model', _FakeModel())
    return monkeypatch


def _set_searcher(monkeypatch, searcher):
    monkeypatch.setattr(L._state, '_searcher', searcher)
    monkeypatch.setattr(L._state, '_model', _FakeModel())


def test_probe_returns_best_memory_row_raw_cosine(warm):
    probe = L._make_near_dup_probe()
    # Scoped ranking over memory rows only; best is 11 with RAW cosine 0.95.
    assert probe('incoming content') == (mem_ref('target_11'), 0.95)


def test_cold_daemon_warmth_gate_returns_none(monkeypatch):
    # Neither singleton built (cold daemon). The probe must NOT force a build.
    monkeypatch.setattr(L._state, '_searcher', None)
    monkeypatch.setattr(L._state, '_model', None)
    # If the probe tried to auto-build, this would explode loudly.
    monkeypatch.setattr(
        L, '_get_searcher',
        lambda: (_ for _ in ()).throw(AssertionError('probe forced a build')),
    )
    monkeypatch.setattr(
        L, '_get_model',
        lambda: (_ for _ in ()).throw(AssertionError('probe forced a build')),
    )
    assert L._make_near_dup_probe()('x') is None


def test_model_cold_but_searcher_warm_returns_none(monkeypatch):
    monkeypatch.setattr(L._state, '_searcher', _FakeSearcher())
    monkeypatch.setattr(L._state, '_model', None)
    assert L._make_near_dup_probe()('x') is None


def test_empty_index_returns_none(monkeypatch):
    class Empty(_FakeSearcher):
        conn = SimpleNamespace(execute=lambda *_args: SimpleNamespace(fetchone=lambda: None))
    _set_searcher(monkeypatch, Empty())
    assert L._make_near_dup_probe()('x') is None


def test_no_memory_rows_returns_none(monkeypatch):
    class NoMem(_FakeSearcher):
        conn = None
    _set_searcher(monkeypatch, NoMem())
    assert L._make_near_dup_probe()('x') is None


def test_no_in_set_dense_hit_returns_none(monkeypatch):
    class OnlyCorpus(_FakeSearcher):
        def _dense_retrieve(self, query_embedding, top_n, *, selection=None):
            return []  # no member of the memory set is dense-reachable
    _set_searcher(monkeypatch, OnlyCorpus())
    assert L._make_near_dup_probe()('x') is None


def test_missing_memory_id_returns_none(monkeypatch):
    class NoId(_FakeSearcher):
        def _fetch_rows(self, atom_ids, *, selection=None):
            return [{'memory_id': None}]
    _set_searcher(monkeypatch, NoId())
    assert L._make_near_dup_probe()('x') is None


def test_embed_error_fails_soft_to_none(monkeypatch):
    class BoomModel:
        def embed(self, texts, **kw):
            raise RuntimeError('embed boom')
    monkeypatch.setattr(L._state, '_searcher', _FakeSearcher())
    monkeypatch.setattr(L._state, '_model', BoomModel())
    assert L._make_near_dup_probe()('x') is None


def test_the_fake_matches_the_production_signature():
    """The fake must not model a searcher the production code cannot call.

    The probe returns None on ANY exception, so a signature the real searcher
    does not have degrades to "no near-duplicate exists" — and the engine
    inserts a twin — with no error anywhere. That is exactly the failure this
    file's fakes must never be able to hide.
    """
    import inspect

    from daecore.retrieval.searcher import SemanticSearcher

    # Parameters only: the return annotation is documentation, not a
    # call-compatibility fact, and pinning it would fail on a pure re-typing.
    for name in ('_dense_retrieve', '_fetch_rows'):
        assert list(inspect.signature(getattr(_FakeSearcher, name)).parameters) == list(
            inspect.signature(getattr(SemanticSearcher, name)).parameters,
        )
