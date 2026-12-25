"""Raw maintenance identities preserve framing without whole-file allocation."""
from __future__ import annotations

import hashlib
import json
import tracemalloc
from types import SimpleNamespace

import pytest

from daecore.daemon.maintenance import identity


@pytest.fixture
def capture_family(tmp_path, monkeypatch):
    """Reach byte attestation through the public maintenance capture boundary."""
    from daecore.daemon import identity as runtime_identity
    from daecore.memory import store as memory_store
    from daecore.storage.index import connections

    monkeypatch.setattr(runtime_identity, 'runtime_fingerprint', lambda: 'fixture-runtime')

    def unreadable_index(*_args, **_kwargs):
        raise OSError('unreadable index fixture')

    monkeypatch.setattr(connections, 'open_db_readonly', unreadable_index)

    def capture(path, resource):
        from daecore.storage.index.pointer import logical_index_base, pointer_path

        def unreadable_store(**_options):
            raise ValueError('unreadable store fixture')

        def open_store(*_args, **_kwargs):
            if resource == 'index':
                raise memory_store.StoreNotProvisionedError('absent fixture')
            return SimpleNamespace(database=SimpleNamespace(store_path=path),
                                   read_identity_snapshot=unreadable_store, close=lambda: None)

        monkeypatch.setattr(memory_store, 'MemoryStore', open_store)
        base = logical_index_base(path)
        if resource == 'index':
            # The served generation is the file under test, as a build publishes it.
            pointer_path(base).write_text(json.dumps({
                'schema': 1, 'generation': 1, 'filename': path.name, 'created_at': 1,
            }), encoding='utf-8')
        config = SimpleNamespace(memory_root=tmp_path / 'home' / 'memory',
                                 index_path=base if resource == 'index' else None,
                                 config_path=None, registry_signature='fixture')
        captured, read = identity.capture_held_identity(config)
        assert read is None, 'a raw byte hash is no read of the store to reuse'
        if resource == 'index':
            assert captured.index_schema_version == 'unreadable'
            return captured.index_semantic_sha256
        assert captured.store_schema_version == 'unreadable'
        return captured.store_semantic_sha256

    return capture


@pytest.mark.parametrize('resource', ['index', 'encrypted store'])
@pytest.mark.parametrize('sidecars', ['absent', 'empty', 'present'])
def test_raw_family_digest_preserves_persisted_framing(tmp_path, capture_family, resource, sidecars):
    path = tmp_path / 'données.db.gen-0001'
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
    assert capture_family(path, resource) == expected.hexdigest()


@pytest.mark.parametrize('resource', ['index', 'encrypted store'])
def test_raw_family_read_errors_keep_the_resource_diagnostic(tmp_path, monkeypatch, capture_family, resource):
    from pathlib import Path

    path = tmp_path / 'data.db.gen-0001'
    path.write_bytes(b'unreadable')
    original_open = Path.open

    def fail_read(candidate, *args, **kwargs):
        if candidate == path:
            raise PermissionError('read denied')
        return original_open(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', fail_read)
    with pytest.raises(identity.MaintenanceIdentityError,
                       match=f'^maintenance identity could not read the {resource} family$') as failure:
        capture_family(path, resource)
    assert isinstance(failure.value.__cause__, OSError)


def test_raw_family_refuses_a_length_change_during_capture(tmp_path, monkeypatch, capture_family):
    from pathlib import Path

    path = tmp_path / 'data.db.gen-0001'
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
        capture_family(path, 'index')


@pytest.mark.perf
@pytest.mark.parametrize('resource', ['index', 'encrypted store'])
def test_raw_family_hash_memory_does_not_scale_with_file_size(tmp_path, capture_family, resource):
    path = tmp_path / 'data.db.gen-0001'
    block = b'x' * (1024 * 1024)
    peaks = []
    for megabytes in (4, 16):
        with path.open('wb') as output:
            for _ in range(megabytes):
                output.write(block)
        capture_family(path, resource)
        tracemalloc.start()
        try:
            capture_family(path, resource)
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    print(f'{resource} hashing peak bytes, 4 MiB versus 16 MiB files: {peaks}')
    assert peaks[1] < peaks[0] + 2 * 1024 * 1024
