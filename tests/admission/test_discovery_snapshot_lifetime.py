"""Discovery input copies end with their owner, including process teardown."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize('ending', ['close', 'collected', 'normal-exit', 'hard-exit'])
def test_discovery_copies_end_with_the_owner(tmp_path, ending):
    root = tmp_path / 'corpus'
    root.mkdir()
    source = root / 'notes.md'
    source.write_bytes(b'original discovery input')
    home = tmp_path / 'home'
    script = '''
import gc
import json
import os
import sys
from pathlib import Path
from daecore.admission.discovery import DiscoveryContentSnapshotStore
from daecore.paths import home
from daecore.operation_files import WorkArea
root = Path(sys.argv[1])
store = DiscoveryContentSnapshotStore()
store.freeze_source_plan(root, {'notes': (root / 'notes.md',)})
snapshot = store.snapshot_for(root, root / 'notes.md')
assert snapshot.read_bytes() == b'original discovery input'
assert any(item.status == 'deferred' for item in WorkArea(home()).collect())
print(json.dumps({'snapshot': str(snapshot)}), flush=True)
if sys.argv[2] == 'close':
    store.close()
elif sys.argv[2] == 'collected':
    del store
    gc.collect()
elif sys.argv[2] == 'hard-exit':
    os._exit(57)
'''
    result = subprocess.run(
        [sys.executable, '-c', script, str(root), ending],
        env={**os.environ, 'DAECORE_HOME': str(home)},
        capture_output=True, text=True, timeout=20,
    )
    assert result.returncode == (57 if ending == 'hard-exit' else 0), result.stderr
    snapshot = Path(json.loads(result.stdout)['snapshot'])
    if ending == 'hard-exit':
        from daecore.operation_files import WorkArea

        assert snapshot.read_bytes() == b'original discovery input'
        assert any(item.status == 'removed' for item in WorkArea(home).collect())
    assert not snapshot.exists(), result.stderr
    assert not list((home / 'work').glob('discovery-*'))
    assert source.read_bytes() == b'original discovery input'
def test_export_keeps_rejected_candidate_evidence_out_of_the_selected_source_inventory(tmp_path):
    import hashlib

    from daecore.admission.discovery import DiscoveryContentSnapshotStore

    original = DiscoveryContentSnapshotStore()
    restored = None
    try:
        for name, content in [('accepted.md', b'knowledge'), ('rejected.md', b'generated output')]:
            source = tmp_path / name
            source.write_bytes(content)
            copy = original.destination_for(name)
            copy.write_bytes(content)
            original.register(name, copy, hashlib.sha256(content).hexdigest(), original_path=source)
        original.freeze_source_plan(tmp_path, {'docs': (tmp_path / 'accepted.md',)})
        destination = tmp_path / 'exported'
        manifest = original.export_to(destination)
        restored = DiscoveryContentSnapshotStore.from_export(destination, manifest)
        assert restored.source_inventory == original.source_inventory
        assert [item.rel_path for item in restored.source_inventory] == ['accepted.md']
        assert restored.snapshot_for(tmp_path, tmp_path / 'rejected.md').read_bytes() == b'generated output'
    finally:
        if restored is not None:
            restored.close()
        original.close()


@pytest.mark.parametrize('persistent', [False, True])
def test_a_declared_file_saved_while_it_is_read_is_retried_or_left_to_the_next_sync(
    tmp_path, monkeypatch, persistent,
):
    from daecore.admission import discovery
    from daecore.file_read import FileChangedError

    paths = (tmp_path / 'stable.md', tmp_path / 'changing.md')
    for path in paths:
        path.write_text('# Note\n\nEvidence.\n', encoding='utf-8')
    capture = discovery.capture_source
    reads = []

    def changing(path, **kwargs):
        if Path(path).name == 'changing.md' and kwargs.get('destination') is not None:
            reads.append(path)
            if persistent or len(reads) == 1:
                raise FileChangedError('input changed while it was read')
        return capture(path, **kwargs)

    monkeypatch.setattr(discovery, 'capture_source', changing)
    store = discovery.DiscoveryContentSnapshotStore()
    try:
        store.freeze_source_plan(tmp_path, {'docs': paths})
        assert len(reads) == 2
        planned = {'stable.md'} if persistent else {'stable.md', 'changing.md'}
        assert {item.rel_path for item in store.source_inventory} == planned
        assert {path.name for path in store.planned_source_paths(tmp_path, 'docs')} == planned
    finally:
        store.close()


def test_an_over_limit_declared_file_removed_while_it_is_planned_is_left_to_the_next_sync(tmp_path, monkeypatch):
    from daecore.admission import discovery
    from daecore.input_budget import DocumentLimitExceeded

    path = tmp_path / 'large.json'
    path.write_text('{}', encoding='utf-8')

    def removed(path, **kwargs):
        if kwargs.get('destination') is not None:
            raise DocumentLimitExceeded(path, 'input byte limit exceeded (16 MiB)')
        raise FileNotFoundError(path)

    monkeypatch.setattr(discovery, 'capture_source', removed)
    store = discovery.DiscoveryContentSnapshotStore()
    try:
        store.freeze_source_plan(tmp_path, {'records': (path,)})
        assert store.source_inventory == ()
        assert store.source_mapping(tmp_path) == {}
    finally:
        store.close()
