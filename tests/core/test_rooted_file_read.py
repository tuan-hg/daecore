"""Source authorization binds the file handle, including directory substitution."""
import os
import subprocess
from pathlib import Path

import pytest

from daecore import file_read


def _alias(path, target):
    if os.name != 'nt':
        path.symlink_to(target, target_is_directory=True)
        return
    def quote(value):
        return "'" + str(value).replace("'", "''") + "'"
    subprocess.run([
        'powershell.exe', '-NoProfile', '-NonInteractive', '-Command',
        f'New-Item -ItemType Junction -Path {quote(path)} -Target {quote(target)} | Out-Null',
    ], check=True, capture_output=True)


def test_contained_alias_reads_but_outside_alias_never_reads(tmp_path, monkeypatch):
    root, outside = tmp_path / 'root', tmp_path / 'outside'
    inside = root / 'inside'
    inside.mkdir(parents=True)
    outside.mkdir()
    (inside / 'note').write_bytes(b'approved')
    (outside / 'note').write_bytes(b'private')
    _alias(root / 'allowed', inside)
    _alias(root / 'escape', outside)
    assert file_read.read_bounded_regular(root / 'allowed/note', root=root, max_bytes=64) == b'approved'
    monkeypatch.setattr(file_read.os, 'read', lambda *_: pytest.fail('outside content was read'))
    with pytest.raises(OSError, match='outside'):
        file_read.read_bounded_regular(root / 'escape/note', root=root, max_bytes=64)


def test_substitution_after_resolution_is_refused_before_read(tmp_path, monkeypatch):
    root, outside = tmp_path / 'root', tmp_path / 'outside'
    directory = root / 'docs'
    directory.mkdir(parents=True)
    outside.mkdir()
    (directory / 'note').write_bytes(b'approved')
    (outside / 'note').write_bytes(b'private')
    resolve = Path.resolve
    changed = False

    def swap(path, *args, **kwargs):
        nonlocal changed
        resolved = resolve(path, *args, **kwargs)
        if file_read.lexical_path(path) == directory / 'note' and not changed:
            changed = True
            directory.rename(root / 'saved')
            _alias(directory, outside)
        return resolved

    monkeypatch.setattr(Path, 'resolve', swap)
    monkeypatch.setattr(file_read.os, 'read', lambda *_: pytest.fail('substituted content was read'))
    with pytest.raises(OSError):
        file_read.read_bounded_regular(directory / 'note', root=root, max_bytes=64)
    assert changed


@pytest.mark.skipif(os.name == 'nt', reason='POSIX FIFO')
def test_fifo_within_root_is_not_a_blocking_input(tmp_path):
    path = tmp_path / 'pipe'
    os.mkfifo(path)
    with pytest.raises(OSError, match='regular'):
        file_read.read_bounded_regular(path, root=tmp_path, max_bytes=64)
