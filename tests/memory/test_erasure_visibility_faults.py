"""An inaccessible erasure authority must never become an empty authority."""
from __future__ import annotations

import errno
import os
from pathlib import Path

import pytest

from daecore.memory.canonical.erasure_ledger import (
    ErasureAuthority,
    erasure_admission,
    erasure_ledger_path,
)


@pytest.mark.parametrize('entry', ['admission', 'open'])
def test_uninspectable_ledger_refuses_empty_authority(tmp_path, monkeypatch, entry):
    target = erasure_ledger_path(tmp_path)
    original = os.stat

    def inspect(path, *args, **kwargs):
        if not isinstance(path, int) and Path(path) == target:
            raise PermissionError(errno.EACCES, 'ledger inaccessible', str(target))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, 'stat', inspect)
    with pytest.raises(OSError):
        if entry == 'admission':
            erasure_admission(tmp_path, generation_floor=0, master_key=b'k' * 32)
        else:
            ErasureAuthority.open(tmp_path, master_key=b'k' * 32, read_only=True)


def test_confirmed_absent_ledger_allows_unprovisioned_home(tmp_path):
    snapshot = erasure_admission(tmp_path, generation_floor=0, master_key=b'k' * 32)
    assert snapshot.generation == 0
    assert not snapshot.is_refused('mem_' + 'a' * 64, 'b' * 64)
