"""Custody recognizes request locations without following replaced directories."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from daecore.paths import transfer_request_directory, transfer_state_paths


def test_transfer_census_ignores_unrelated_work_at_capacity(tmp_path):
    root = tmp_path / 'work'
    root.mkdir()
    for number in range(4104):
        (root / f'snapshot-{number:032x}').mkdir()
    payload = root / ('transfer-receive-' + 'f' * 64) / 'payload'
    payload.mkdir(parents=True)
    state = payload / 'state.enc'
    state.write_bytes(b'transfer ciphertext witness')
    assert transfer_state_paths(tmp_path) == [state]


def test_relative_home_uses_the_same_request_location(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    home = tmp_path / 'home'
    request_id = 'a' * 64
    assert transfer_request_directory(Path('home'), request_id) == transfer_request_directory(home, request_id)


def test_duplicate_locations_are_not_silently_selected(tmp_path):
    request_id = 'a' * 64
    for directory in (tmp_path / 'transfer' / request_id,
                      tmp_path / 'work' / f'transfer-receive-{request_id}' / 'payload'):
        directory.mkdir(parents=True)
        (directory / 'state.enc').write_bytes(b'private state')
    with pytest.raises(ValueError, match='conflicting'):
        transfer_request_directory(tmp_path, request_id)
    with pytest.raises(OSError, match='conflicting'):
        transfer_state_paths(tmp_path)


@pytest.mark.parametrize('location', ['transfer', 'work', 'transfer/' + 'a' * 64,
                                      'work/transfer-receive-' + 'a' * 64 + '/payload'])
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
        transfer_request_directory(home, 'a' * 64)
    assert sentinel.read_bytes() == b'unrelated data'
