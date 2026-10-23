"""An incomplete ciphertext census never licenses a fresh key."""
from __future__ import annotations

import errno
import os
from pathlib import Path

from daecore.security.key_material import encrypted_artifacts_present


def test_incomplete_project_census_refuses_minting(tmp_path, monkeypatch):
    projects = tmp_path / 'projects'
    projects.mkdir()
    original = os.scandir

    def scan(path):
        if Path(path) == projects:
            raise PermissionError(errno.EACCES, 'projects inaccessible', str(projects))
        return original(path)

    monkeypatch.setattr(os, 'scandir', scan)
    assert encrypted_artifacts_present(tmp_path)
