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
from daecore.work import WorkArea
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
        from daecore.work import WorkArea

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
