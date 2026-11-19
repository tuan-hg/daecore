"""Custody recognizes encrypted import jobs without following replaced directories."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from daecore.paths import (
    import_job_directory,
    import_state_paths,
)


def test_transfer_census_ignores_unrelated_work_at_capacity(tmp_path):
    root = tmp_path / 'work'
    root.mkdir()
    for number in range(4104):
        (root / f'snapshot-{number:032x}').mkdir()
    payload = root / ('import-' + 'f' * 32) / 'payload'
    payload.mkdir(parents=True)
    state = payload / 'state.enc'
    state.write_bytes(b'transfer ciphertext witness')
    assert import_state_paths(tmp_path) == [state]


def test_relative_home_uses_the_same_import_location(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    home = tmp_path / 'home'
    export_id = 'a' * 32
    assert import_job_directory(Path('home'), export_id) == import_job_directory(home, export_id)


def test_import_jobs_have_a_bounded_custody_census(tmp_path):
    root = tmp_path / 'work'
    root.mkdir()
    for n in range(4096):
        (root / f'import-{n:032x}').mkdir()
    for invalid in ('import-' + 'a' * 64, 'import-' + 'F' * 32):
        (root / invalid).mkdir()
    assert import_state_paths(tmp_path) == []
    (root / ('import-' + 'b' * 32)).mkdir()
    with pytest.raises(OSError, match='bounded census'):
        import_state_paths(tmp_path)


def test_custody_refuses_a_hardlinked_import_state(tmp_path):
    payload = import_job_directory(tmp_path, 'a' * 32)
    payload.mkdir(parents=True)
    other = tmp_path / 'other'
    other.write_bytes(b'not a witness')
    (payload / 'state.enc').hardlink_to(other)
    with pytest.raises(OSError, match='linked or replaced'):
        import_state_paths(tmp_path)


@pytest.mark.parametrize('location', ['work', 'work/import-' + 'a' * 32, 'work/import-' + 'a' * 32 + '/payload'])
def test_linked_transfer_boundaries_are_never_traversed(tmp_path, location):
    home = tmp_path / 'home'
    outside = tmp_path / 'outside'
    outside.mkdir()
    sentinel = outside / 'state.enc'
    sentinel.write_bytes(b'unrelated data')
    target = home / location
    target.parent.mkdir(parents=True)
    if os.name == 'nt':
        made = subprocess.run(['cmd', '/c', 'mklink', '/J', str(target), str(outside)],
                              capture_output=True, text=True, timeout=15)
        assert made.returncode == 0, made.stdout + made.stderr
    else:
        target.symlink_to(outside, target_is_directory=True)
    with pytest.raises(OSError, match='linked or replaced'):
        import_job_directory(home, 'a' * 32)
    with pytest.raises(OSError, match='linked or replaced'):
        import_state_paths(home)
    assert sentinel.read_bytes() == b'unrelated data'
