"""Replacing a file as a whole, and reading one that is being replaced."""
import os
from types import SimpleNamespace

import pytest

from daecore import _durable_file as files


def test_directory_flush_failure_preserves_replacement_and_closes_descriptor(tmp_path, monkeypatch):
    source, destination = tmp_path / 'staged', tmp_path / 'published'
    source.write_bytes(b'verified contents')
    destination.write_bytes(b'previous contents')
    observed = []

    def open_directory(directory, flags):
        assert directory == tmp_path
        assert destination.read_bytes() == b'verified contents'
        assert not source.exists()
        return 91

    def flush(descriptor):
        assert descriptor == 91
        raise OSError('directory flush failed')

    # Exercise the POSIX branch on Windows too. The real rename runs; only
    # the failed directory barrier is injected, not replaced with success.
    monkeypatch.setattr(files, 'os', SimpleNamespace(
        name='posix', replace=files.os.replace, O_RDONLY=files.os.O_RDONLY,
        open=open_directory, fsync=flush, close=observed.append,
    ))
    with pytest.raises(OSError, match='directory flush failed'):
        files.durable_replace(source, destination)
    assert observed == [91]
    assert destination.read_bytes() == b'verified contents'


@pytest.mark.parametrize(('system', 'tries'), [('nt', 10), ('posix', 1)])
def test_a_refusal_is_waited_out_only_where_it_passes(monkeypatch, system, tries):
    """Windows refuses a file that another program has open, for half a second at most here. Elsewhere a refusal is a
    missing permission, which no wait cures."""
    asked, waited = [], []

    def refuse():
        asked.append(1)
        raise PermissionError(13, 'refused')

    monkeypatch.setattr(files, 'os', SimpleNamespace(name=system))
    monkeypatch.setattr(files.time, 'sleep', waited.append)
    with pytest.raises(PermissionError, match='refused'):
        files.read_while_replaced(SimpleNamespace(read_bytes=refuse))
    assert len(asked) == tries
    assert len(waited) == tries - 1
    assert sum(waited) < 0.6


@pytest.mark.skipif(os.name != 'nt', reason='only Windows refuses a file that another program has open')
def test_a_file_that_is_being_replaced_is_read_after_the_moment(tmp_path, monkeypatch):
    import win32con
    import win32file

    path = tmp_path / 'published'
    path.write_bytes(b'whole')
    handle = win32file.CreateFile(str(path), win32con.GENERIC_READ, 0, None, win32con.OPEN_EXISTING, 0, None)
    try:
        monkeypatch.setattr(files.time, 'sleep', lambda _seconds: handle.Close())
        assert files.read_while_replaced(path) == b'whole'
    finally:
        handle.Close()
