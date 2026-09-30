from types import SimpleNamespace

import pytest

from daecore import _durable_file as files

pytestmark = pytest.mark.ci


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
