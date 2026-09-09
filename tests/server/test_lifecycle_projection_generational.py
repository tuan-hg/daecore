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

import types
from contextlib import contextmanager
from unittest.mock import patch

import pytest

from tests._helpers.crypto import TEST_KEY
from tests._server_test_helpers import _stub_deps

_stub_deps()

from daecore.storage import index_generations as ig  # noqa: E402
from daecore.storage.index_generations import index_exists  # noqa: E402

pytestmark = pytest.mark.usefixtures('generation_publication_authority')

_EMBED_DIM = 768


class _FakeEmbedder:
    def embed(self, texts, batch_size=1, parallel=None):  # noqa: ARG002
        for _ in texts:
            yield [0.0] * _EMBED_DIM


def _make_generational_index(tmp_path, monkeypatch):
    """A committed encrypted generation with NO bare index.db — steady state.

    Encrypted generations are mandatory: `commit_generation` verifies the
    artifact with the key and refuses plaintext. The ambient index-key
    resolution is pinned to the same fixture key so the lifecycle path's
    keyless `storage.open_db(config.index_path)` opens this generation.
    """
    from daecore import storage
    from daecore.storage import index_key

    monkeypatch.setattr(
        index_key,
        'resolve_index_key',
        lambda *, index_path=None, home_dir=None: TEST_KEY,
    )
    base = tmp_path / 'index.db'
    gen = ig.generation_path(base, 1)
    conn = storage.open_db(gen, encryption_key=TEST_KEY)
    try:
        storage.init_schema(conn)
        conn.execute('CREATE TABLE proof(value TEXT)')
        conn.commit()
    finally:
        conn.close()
    ig.commit_generation(base, gen, encryption_key=TEST_KEY)
    assert not base.exists(), 'fixture: bare index.db must be absent'
    assert index_exists(base), 'fixture: the generation must resolve as existing'
    return base


def test_project_record_reaches_index_under_generational_layout(tmp_path, monkeypatch):
    from daecore.memory.lifecycle import TierMode
    from daecore.memory.schema import MemoryRecord, memory_id
    from daecore.server import _state, lifecycle

    base = _make_generational_index(tmp_path, monkeypatch)
    rec = MemoryRecord(id=memory_id('hello world'), content='hello world',
                       tier_mode=TierMode.PINNED_LONG)
    monkeypatch.setattr(_state, '_config', types.SimpleNamespace(index_path=base))
    monkeypatch.setattr(_state, '_searcher', None)

    with patch.object(lifecycle, '_get_model', return_value=_FakeEmbedder()), \
            patch('daecore.memory.index_projection.project_record') as proj:
        lifecycle._project_record_into_index(rec)

    proj.assert_called_once()  # gate passed → the remember reached the serving generation


def test_remove_record_reaches_index_under_generational_layout(tmp_path, monkeypatch):
    from daecore.memory.schema import memory_id
    from daecore.server import _state, lifecycle

    base = _make_generational_index(tmp_path, monkeypatch)
    monkeypatch.setattr(_state, '_config', types.SimpleNamespace(index_path=base))
    monkeypatch.setattr(_state, '_searcher', None)

    with patch('daecore.memory.index_projection.remove_record') as rem:
        lifecycle._remove_record_from_index(memory_id('hello world'))

    rem.assert_called_once()  # gate passed → the forget reached the serving generation


def test_projection_commit_is_inside_generation_lease(tmp_path, monkeypatch):
    from daecore.memory.lifecycle import TierMode
    from daecore.memory.schema import MemoryRecord, memory_id
    from daecore.server import _state, lifecycle

    base = _make_generational_index(tmp_path, monkeypatch)
    rec = MemoryRecord(
        id=memory_id('hello world'), content='hello world',
        tier_mode=TierMode.PINNED_LONG,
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
    from daecore.memory.lifecycle import TierMode
    from daecore.memory.projection_outbox import ProjectionDeferred
    from daecore.memory.schema import MemoryRecord, memory_id
    from daecore.server import _state, lifecycle

    base = tmp_path / 'index.db'
    rec = MemoryRecord(
        id=memory_id('hello world'), content='hello world',
        tier_mode=TierMode.PINNED_LONG,
    )
    monkeypatch.setattr(_state, '_config', types.SimpleNamespace(index_path=base))

    with patch.object(lifecycle, '_get_model', return_value=_FakeEmbedder()), \
            pytest.raises(ProjectionDeferred, match='no serving index'):
        lifecycle._project_record_into_index(rec)
