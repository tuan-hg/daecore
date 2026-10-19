"""Raw maintenance identities preserve framing without whole-file allocation."""
from __future__ import annotations

import hashlib
import tracemalloc

import pytest

from daecore.daemon.maintenance import identity


@pytest.mark.parametrize('resource', ['index', 'encrypted store'])
@pytest.mark.parametrize('sidecars', ['absent', 'empty', 'present'])
def test_raw_family_digest_preserves_persisted_framing(tmp_path, resource, sidecars):
    path = tmp_path / 'données.db'
    path.write_bytes(b'base\x00\xff' * 300000)
    if sidecars != 'absent':
        path.with_name(path.name + '-wal').write_bytes(b'' if sidecars == 'empty' else b'wal\x00data')
        path.with_name(path.name + '-shm').write_bytes(b'' if sidecars == 'empty' else b'shm\xffdata')
    expected = hashlib.sha256()
    for suffix in ('', '-wal', '-shm'):
        member = path.with_name(path.name + suffix)
        payload = member.read_bytes() if member.exists() else b''
        expected.update(member.name.encode('utf-8') + b'\0')
        expected.update(len(payload).to_bytes(8, 'big'))
        expected.update(payload)
    assert identity._raw_family_sha256(path, resource) == expected.hexdigest()


@pytest.mark.parametrize('resource', ['index', 'encrypted store'])
def test_raw_family_read_errors_keep_the_resource_diagnostic(tmp_path, resource):
    path = tmp_path / 'data.db'
    path.mkdir()
    with pytest.raises(identity.MaintenanceIdentityError,
                       match=f'^maintenance identity could not read the {resource} family$') as failure:
        identity._raw_family_sha256(path, resource)
    assert isinstance(failure.value.__cause__, OSError)


def test_raw_family_refuses_a_length_change_during_capture(tmp_path, monkeypatch):
    from pathlib import Path

    path = tmp_path / 'data.db'
    path.write_bytes(b'initial')
    original_open = Path.open

    class GrowingFile:
        def __enter__(self):
            self.handle = original_open(path, 'rb')
            self.changed = False
            return self

        def __exit__(self, *_args):
            self.handle.close()

        def fileno(self):
            return self.handle.fileno()

        def read(self, size=-1):
            if not self.changed:
                with original_open(path, 'ab') as writer:
                    writer.write(b'extended')
                self.changed = True
            return self.handle.read(size)

    monkeypatch.setattr(Path, 'open', lambda candidate, *args, **kwargs:
                        GrowingFile() if candidate == path else original_open(candidate, *args, **kwargs))
    with pytest.raises(identity.MaintenanceIdentityError, match='changed during capture'):
        identity._raw_family_sha256(path, 'index')


@pytest.mark.perf
@pytest.mark.parametrize('resource', ['index', 'encrypted store'])
def test_raw_family_hash_memory_does_not_scale_with_file_size(tmp_path, resource):
    path = tmp_path / 'data.db'
    block = b'x' * (1024 * 1024)
    peaks = []
    for megabytes in (4, 16):
        with path.open('wb') as output:
            for _ in range(megabytes):
                output.write(block)
        tracemalloc.start()
        try:
            identity._raw_family_sha256(path, resource)
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    print(f'{resource} hashing peak bytes, 4 MiB versus 16 MiB files: {peaks}')
    assert peaks[1] < peaks[0] + 2 * 1024 * 1024
