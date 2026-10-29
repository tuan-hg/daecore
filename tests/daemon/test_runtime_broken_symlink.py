"""A broken current pointer stays visible as a broken runtime."""
from __future__ import annotations

import os
import stat
from pathlib import Path
from types import SimpleNamespace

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
        if os.name == "nt":
            pytest.skip("Windows runtime pointers are always text markers")
        try:
            pointer.symlink_to(missing, target_is_directory=True)
        except OSError:
            pytest.skip("creating symlinks is not permitted on this host")
    else:
        # Exercise the same missing-target observations on hosts without
        # symlink privileges; the other parameter retains the real OS case.
        stat_path, readlink = Path.stat, os.readlink
        observed = root.stat()
        # Preserve the complete metadata (including nanosecond timestamps),
        # which reconstructing stat_result from its tuple would discard.
        link_info = SimpleNamespace(**{name: getattr(observed, name) for name in dir(observed)
                                       if name.startswith('st_')})
        link_info.st_mode = stat.S_IFLNK | 0o777

        def inspect(path, *args, **kwargs):
            if path == pointer:
                if kwargs.get('follow_symlinks', True):
                    raise FileNotFoundError(str(missing))
                return link_info
            return stat_path(path, *args, **kwargs)

        monkeypatch.setattr(Path, 'stat', inspect)
        # Python 3.14's lstat has its own OS call; both observations must
        # describe the same synthetic entry, including its managed presence.
        monkeypatch.setattr(Path, 'lstat', lambda path: inspect(path, follow_symlinks=False))
        monkeypatch.setattr(os, "readlink", lambda path, *a, **kw: str(missing) if Path(path) == pointer else readlink(path, *a, **kw))

    assert pointer_target(root) == missing
    snapshot = health()
    assert snapshot.state is RuntimeState.BROKEN
    assert snapshot.current_target == missing
