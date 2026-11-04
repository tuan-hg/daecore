"""Active filesystem guard coverage for both MemoryStore databases."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests._helpers.memory_store import store_config


def test_memory_store_refuses_unsafe_home_before_database_use(
    monkeypatch,
    tmp_path,
):
    from daecore.memory.store import MemoryStore
    from daecore.storage import database

    repo = tmp_path / 'unsafe'
    guarded: list[tuple[Path, bool]] = []

    def refuse(home, *, ack_present=False):
        guarded.append((home, ack_present))
        raise database.StoreFsUnsafeError('injected unsafe filesystem')

    monkeypatch.setattr(database, 'ensure_active_store_fs', refuse)
    monkeypatch.setattr(database, 'read_virtualization_ack', lambda: None)

    with pytest.raises(database.StoreFsUnsafeError, match='injected unsafe'):
        MemoryStore(store_config(repo))

    assert guarded == [(repo / '.daecore', False)]
    assert not (repo / '.daecore').exists()


def test_memory_store_create_false_still_enforces_active_guard(monkeypatch, tmp_path):
    from daecore.memory.store import MemoryStore
    from daecore.storage import database

    repo = tmp_path / 'unsafe-existing'
    monkeypatch.setattr(
        database,
        'ensure_active_store_fs',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            database.StoreFsUnsafeError('active open refused')
        ),
    )

    with pytest.raises(database.StoreFsUnsafeError, match='active open refused'):
        MemoryStore(store_config(repo), create=False)

    assert not (repo / '.daecore').exists()
