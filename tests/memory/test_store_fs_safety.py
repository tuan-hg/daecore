"""Active filesystem guard coverage for both MemoryStore backends."""
from __future__ import annotations

from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ('backend', 'encryption_key'),
    [('jsonl', None), ('sqlcipher', b'k' * 32)],
)
def test_memory_store_refuses_unsafe_home_before_backend_use(
    monkeypatch,
    tmp_path,
    backend,
    encryption_key,
):
    from daecore.memory.store import MemoryStore
    from daecore.setup import fs_probe
    from daecore.storage import fs_safety

    repo = tmp_path / f'unsafe-{backend}'
    guarded: list[tuple[Path, bool]] = []

    def refuse(home, *, ack_present=False):
        guarded.append((home, ack_present))
        raise fs_safety.StoreFsUnsafeError('injected unsafe filesystem')

    monkeypatch.setattr(fs_safety, 'ensure_active_store_fs', refuse)
    monkeypatch.setattr(fs_probe, 'read_virtualization_ack', lambda: None)

    with pytest.raises(fs_safety.StoreFsUnsafeError, match='injected unsafe'):
        MemoryStore(repo, backend=backend, encryption_key=encryption_key)

    assert guarded == [(repo / '.daecore', False)]
    assert not (repo / '.daecore').exists()


def test_memory_store_create_false_still_enforces_active_guard(monkeypatch, tmp_path):
    from daecore.memory.store import MemoryStore
    from daecore.storage import fs_safety

    repo = tmp_path / 'unsafe-existing'
    monkeypatch.setattr(
        fs_safety,
        'ensure_active_store_fs',
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            fs_safety.StoreFsUnsafeError('active open refused')
        ),
    )

    with pytest.raises(fs_safety.StoreFsUnsafeError, match='active open refused'):
        MemoryStore(repo, create=False)

    assert not (repo / '.daecore').exists()
