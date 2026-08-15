from __future__ import annotations

import subprocess
from types import SimpleNamespace


def test_setup_git_probes_do_not_allocate_windows_consoles(tmp_path, monkeypatch):
    from daecore import subprocesses
    from daecore.setup import detection

    calls = []
    monkeypatch.setattr(subprocesses.sys, "platform", "win32")
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)

    def _run(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(returncode=0, stdout=b"", stderr=b"")

    monkeypatch.setattr(detection.subprocess, "run", _run)

    assert detection._git_visible_claude_md_paths(tmp_path) == []
    assert len(calls) == 3
    assert all(
        kwargs["creationflags"] == subprocess.CREATE_NO_WINDOW
        for _args, kwargs in calls
    )
