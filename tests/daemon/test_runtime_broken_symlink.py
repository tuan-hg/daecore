"""A broken current pointer stays visible as a broken runtime."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from daecore.daemon.runtime import RuntimeState, health, pointer_target


@pytest.mark.parametrize("real_link", [True, False])
def test_health_reports_broken_for_broken_symlink_pointer(tmp_path, monkeypatch, real_link):
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    root = tmp_path / "runtime"
    root.mkdir()
    missing = root / "daecore-1.0.0"
    pointer = root / "current"
    if real_link:
        try:
            pointer.symlink_to(missing, target_is_directory=True)
        except OSError:
            pytest.skip("creating symlinks is not permitted on this host")
    else:
        # Exercise the same missing-target observations on hosts without
        # symlink privileges; the other parameter retains the real OS case.
        lstat = Path.lstat
        monkeypatch.setattr(Path, "lstat", lambda path: lstat(root) if path == pointer else lstat(path))
        is_symlink, readlink, lexists = Path.is_symlink, os.readlink, os.path.lexists
        monkeypatch.setattr(Path, "is_symlink", lambda path: path == pointer or is_symlink(path))
        monkeypatch.setattr(os, "readlink", lambda path, *a, **kw: str(missing) if Path(path) == pointer else readlink(path, *a, **kw))
        monkeypatch.setattr(os.path, "lexists", lambda path: Path(path) == pointer or lexists(path))

    assert pointer_target(root) == missing
    snapshot = health()
    assert snapshot.state is RuntimeState.BROKEN
    assert snapshot.current_target == missing
