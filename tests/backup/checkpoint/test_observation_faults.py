"""Checkpoint inventory refuses material it cannot inspect or enumerate."""
from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from daecore.backup.checkpoint.contracts import CheckpointError
from daecore.backup.checkpoint.engine import CanonicalCheckpointEngine
from daecore.backup.checkpoint.inspection import inspect_source
from daecore.backup.checkpoint.verify import verify_checkpoint
from daecore.paths import memory_store_dirs


@pytest.mark.parametrize('consumer', ['checkpoint', 'preservation'])
def test_inaccessible_store_is_not_an_empty_home(tmp_path, monkeypatch, consumer):
    store = tmp_path / 'projects' / 'default' / 'store.enc'
    store.parent.mkdir(parents=True)
    store.write_bytes(b'protected bytes')
    original = os.stat

    def inspect(path, *args, **kwargs):
        if not isinstance(path, int) and Path(path) == store:
            raise PermissionError(errno.EACCES, 'store inaccessible', str(store))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', inspect)
    with pytest.raises(OSError):
        if consumer == 'checkpoint':
            inspect_source(tmp_path, None)
        else:
            memory_store_dirs(tmp_path)
    assert store.read_bytes() == b'protected bytes'


def test_checkpoint_verification_rejects_an_incompletely_enumerated_tree(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'checkpoint'
    CanonicalCheckpointEngine(tmp_path / 'home', b'k' * 32).create_explicit(checkpoint)
    hidden = checkpoint / 'hidden'
    hidden.mkdir()
    (hidden / 'undeclared.enc').write_bytes(b'not in the manifest')
    original = os.scandir

    def scan(path):
        if Path(path) == hidden:
            raise PermissionError(errno.EACCES, 'checkpoint scan denied', str(hidden))
        return original(path)

    with pytest.raises(CheckpointError, match='sealed manifest'):
        verify_checkpoint(checkpoint, master_key=b'k' * 32)
    monkeypatch.setattr(os, 'scandir', scan)
    with pytest.raises(CheckpointError, match='inventory is unreadable'):
        verify_checkpoint(checkpoint, master_key=b'k' * 32)
