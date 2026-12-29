"""Replacing a file as a whole, and waiting for another program that has it open."""
import os
from types import SimpleNamespace

import pytest

from daecore import file_replace as files
from tests._helpers.scanner import only_windows_refuses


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


@pytest.mark.parametrize(('system', 'waited'), [('nt', files.FILE_WAIT_S), ('posix', 0)])
def test_a_refusal_is_waited_out_only_where_it_passes(monkeypatch, scanner, system, waited):
    """Windows refuses a file that another program has open. Elsewhere a refusal is a missing permission, which no wait
    cures."""
    asked = []

    def refuse():
        asked.append(1)
        raise PermissionError(13, 'refused')

    monkeypatch.setattr(files, 'os', SimpleNamespace(name=system))
    with pytest.raises(PermissionError, match='refused'):
        files.while_busy(refuse)
    assert scanner.waited == pytest.approx(waited)
    assert (len(asked) > 1) == (waited > 0)


@only_windows_refuses
def test_a_folder_that_stays_in_use_is_refused_with_the_likely_cause(tmp_path, scanner):
    """Windows says only "Access is denied" here, which reads like a missing permission."""
    folder = tmp_path / 'folder'
    folder.mkdir()
    (folder / 'new').write_bytes(b'x')
    scanner.stuck = True
    scanner.open(folder / 'new')
    with pytest.raises(PermissionError, match='Another program, such as a virus scanner, may have a file open') as raised:
        files.while_busy(lambda: folder.rename(tmp_path / 'renamed'))
    assert raised.value.winerror == 5
    assert (raised.value.filename, raised.value.filename2) == (str(folder), str(tmp_path / 'renamed'))


def test_the_folder_of_a_changed_file_is_flushed_and_let_go(tmp_path, monkeypatch):
    folder, flushed, fsync = tmp_path / 'control', [], os.fsync
    folder.mkdir()

    def flush(descriptor):
        fsync(descriptor)
        flushed.append(os.fstat(descriptor).st_ino)

    monkeypatch.setattr(os, 'fsync', flush)
    files.sync_parent(folder / 'record.json')
    assert flushed == [folder.stat().st_ino]
    folder.rmdir()
    files.sync_parent(folder / 'record.json')  # A folder that is gone is no failure.
    assert len(flushed) == 1


def test_a_name_that_is_taken_is_not_waited_for(monkeypatch, scanner):
    def taken():
        raise FileExistsError(17, 'taken')

    monkeypatch.setattr(files, 'os', SimpleNamespace(name='nt'))
    with pytest.raises(FileExistsError):
        files.while_busy(taken)
    assert scanner.waited == 0


@only_windows_refuses
def test_a_file_that_another_program_reads_is_read_replaced_and_removed_after_the_moment(tmp_path, scanner):
    path, staged = tmp_path / 'published', tmp_path / 'staged'
    path.write_bytes(b'whole')
    staged.write_bytes(b'new')
    scanner.open(path, lets='')
    assert files.read_while_replaced(path) == b'whole'
    scanner.open(path, lets='read write')
    files.durable_replace(staged, path)
    assert path.read_bytes() == b'new'
    staged.write_bytes(b'newer')
    scanner.open(staged, lets='read write')
    files.replace_file(staged, path)
    assert path.read_bytes() == b'newer'
    scanner.open(path, lets='read write')
    files.remove_file(path)
    assert not path.exists()
