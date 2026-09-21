"""Projection acknowledgments preserve write observations; contention is bounded."""
from __future__ import annotations

import types
from pathlib import Path

import pytest

from daecore.memory.schema import memory_id
from daecore.memory.store import MemoryStore, MemoryStoreLockTimeout

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')


@pytest.fixture(autouse=True)
def _pinned_store_key(tmp_path, monkeypatch):
    """Pin the home and master key so every open decrypts deterministically."""
    from daecore.security.key_material import MasterKey, ProviderId

    monkeypatch.delenv('DAECORE_MEMORY_HOME', raising=False)
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(
        'daecore.security.key_material.resolve_master',
        lambda **_kwargs: MasterKey(b'm' * 32, ProviderId.OS_KEYCHAIN),
    )
    monkeypatch.setattr(
        'daecore.security.key_material.bootstrap_master',
        lambda **_kwargs: MasterKey(b'm' * 32, ProviderId.OS_KEYCHAIN),
    )

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, content_types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    ).record


def _config(tmp_path: Path) -> types.SimpleNamespace:
    # home derives from memory_root.parent — nest one level so the store
    # lands under THIS test's tmp dir, not the shared pytest basetemp root.
    return types.SimpleNamespace(memory_root=tmp_path / 'home' / 'memory')


def _store(tmp_path: Path) -> MemoryStore:
    return MemoryStore(_config(tmp_path))


def test_projection_ack_does_not_change_the_record_revision(
    tmp_path: Path,
    canonical_store_authority,
) -> None:
    del canonical_store_authority
    store = _store(tmp_path)
    _remember_typed(store, 'record with a pending projection', ['observation'])
    before = store.backend.record_revision()
    worker = store.backend.projection_worker_backend()
    try:
        pending = worker.pending_projection()
        assert len(pending) == 1
        worker.complete_projection(pending[0].seq)
    finally:
        worker.close()
    try:
        assert store.backend.record_revision() == before
    finally:
        store.close()


def test_continuous_record_changes_end_in_a_bounded_busy_refusal(
    tmp_path: Path,
    monkeypatch,
) -> None:
    store = _store(tmp_path)
    calls = 0

    def changing_revision():
        nonlocal calls
        calls += 1
        return calls

    monkeypatch.setattr(store.backend, 'record_revision', changing_revision)

    try:
        with pytest.raises(MemoryStoreLockTimeout, match='changed continuously'):
            _remember_typed(store, 'bounded retry target', ['observation'])

        assert calls == 6
        assert store.get(memory_id('bounded retry target')) is None
    finally:
        store.close()
