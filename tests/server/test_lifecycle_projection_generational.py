"""Daemon live-projection path must resolve the pointer, not the bare path.

`_project_record_into_index` (a live ``remember()``) and
`_remove_record_from_index` (a ``forget()`` / SAC-supersession reap) gate on the
index path before touching it. Under the generational layout the bare
``index.db`` is retired once a pointer exists (see
tests/storage/test_index_generations.py), so a raw
``Path(config.index_path).exists()`` gate is False and the record is silently
dropped from the SERVING generation — a new remember is not recallable, and a
forgotten/superseded record keeps surfacing — until the next full rebuild.

These pin that both functions reach the projection under a generational index.
The projection collaborator is spied (not the index schema) so the test
isolates the gate, which is the regressed surface.
"""
from __future__ import annotations

import sqlite3
import types
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from tests._server_test_helpers import _stub_deps

_stub_deps()

from daecore.storage import index_generations as ig  # noqa: E402
from daecore.storage.index_generations import index_exists  # noqa: E402

pytestmark = pytest.mark.usefixtures('generation_publication_authority')

_EMBED_DIM = 768


class _FakeEmbedding:
    def tolist(self):
        return [0.0] * _EMBED_DIM


class _FakeEmbedder:
    def embed(self, texts, batch_size=1, parallel=None):  # noqa: ARG002
        for _ in texts:
            yield _FakeEmbedding()


def _make_generational_index(tmp_path):
    """A committed generation with NO bare index.db — the steady-state layout."""
    base = tmp_path / 'index.db'
    gen = ig.generation_path(base, 1)
    conn = sqlite3.connect(str(gen))
    conn.execute('CREATE TABLE proof(value TEXT)')
    conn.commit()
    conn.close()
    ig.commit_generation(base, gen)
    assert not base.exists(), 'fixture: bare index.db must be absent'
    assert index_exists(base), 'fixture: the generation must resolve as existing'
    return base


def test_project_record_reaches_index_under_generational_layout(tmp_path, monkeypatch):
    from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier
    from daecore.server import _state, lifecycle

    base = _make_generational_index(tmp_path)
    rec = MemoryRecord(id='m1', content='hello world', tier=MemoryTier.LONG,
                       state=MemoryState.ACTIVE)
    monkeypatch.setattr(_state, '_config', types.SimpleNamespace(index_path=base))
    monkeypatch.setattr(_state, '_searcher', None)

    with patch.object(lifecycle, '_get_model', return_value=_FakeEmbedder()), \
            patch('daecore.memory.index_projection.project_record') as proj:
        lifecycle._project_record_into_index(rec)

    proj.assert_called_once()  # gate passed → the remember reached the serving generation


def test_remove_record_reaches_index_under_generational_layout(tmp_path, monkeypatch):
    from daecore.server import _state, lifecycle

    base = _make_generational_index(tmp_path)
    monkeypatch.setattr(_state, '_config', types.SimpleNamespace(index_path=base))
    monkeypatch.setattr(_state, '_searcher', None)

    with patch('daecore.memory.index_projection.remove_record') as rem:
        lifecycle._remove_record_from_index('m1')

    rem.assert_called_once()  # gate passed → the forget reached the serving generation


def test_projection_commit_is_inside_generation_lease(tmp_path, monkeypatch):
    from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier
    from daecore.server import _state, lifecycle

    base = _make_generational_index(tmp_path)
    rec = MemoryRecord(
        id='m1', content='hello world', tier=MemoryTier.LONG,
        state=MemoryState.ACTIVE,
    )
    monkeypatch.setattr(_state, '_config', types.SimpleNamespace(index_path=base))
    monkeypatch.setattr(_state, '_searcher', None)
    inside = {'lease': False}

    @contextmanager
    def lease(_base):
        inside['lease'] = True
        try:
            yield
        finally:
            inside['lease'] = False

    def project(*_args, **_kwargs):
        assert inside['lease']

    with patch.object(lifecycle, '_get_model', return_value=_FakeEmbedder()), \
            patch.object(ig, 'generation_lease', lease), \
            patch('daecore.memory.index_projection.project_record', side_effect=project):
        lifecycle._project_record_into_index(rec)


def test_projection_without_index_is_deferred_not_acknowledged(tmp_path, monkeypatch):
    from daecore.memory.schema import MemoryRecord, MemoryState, MemoryTier
    from daecore.server import _state, lifecycle
    from daecore.store.outbox import ProjectionDeferred

    base = tmp_path / 'index.db'
    rec = MemoryRecord(
        id='m1', content='hello world', tier=MemoryTier.LONG,
        state=MemoryState.ACTIVE,
    )
    monkeypatch.setattr(_state, '_config', types.SimpleNamespace(index_path=base))

    with patch.object(lifecycle, '_get_model', return_value=_FakeEmbedder()), \
            pytest.raises(ProjectionDeferred, match='no serving index'):
        lifecycle._project_record_into_index(rec)
