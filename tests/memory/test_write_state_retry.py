"""Projection acknowledgments leave the record revision that metadata cursors bind unchanged."""
from __future__ import annotations

import types
from pathlib import Path

import pytest

from daecore.memory.store import MemoryStore


@pytest.fixture(autouse=True)
def _pinned_store_key(tmp_path, monkeypatch):
    """Pin the home and master key so every open decrypts deterministically."""
    from daecore.security.key_material import MasterKey, ProviderId

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    monkeypatch.setattr(
        'daecore.security.key_material.resolve_master',
        lambda **_kwargs: MasterKey(b'm' * 32, ProviderId.OS_KEYCHAIN),
    )
    monkeypatch.setattr(
        'daecore.security.key_material.bootstrap_master',
        lambda **_kwargs: MasterKey(b'm' * 32, ProviderId.OS_KEYCHAIN),
    )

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
    store.remember('record with a pending projection')
    before = store.database.record_revision()
    worker = store.database.projection_worker_database()
    try:
        pending = worker.pending_projection()
        assert len(pending) == 1
        worker.complete_projection(pending[0].seq)
    finally:
        worker.close()
    try:
        assert store.database.record_revision() == before
    finally:
        store.close()
