"""Held evidence, completed file observations and missing references stay distinct."""
from __future__ import annotations

import os
import time
from contextlib import closing
from pathlib import Path

import pytest

from daecore.config import load_authority, resolve_workspace_policy
from daecore.retrieval.name_scan import scan_workspace
from daecore.storage.index.connections import open_db
from daecore.storage.index.name_inventory import InventoryWriter
from daecore.workspace.registry import load_registry
from tests._authority_fixtures import write_authority
from tests._helpers.replies import rendered
from tests.server._link_fixture import OTHER, WS, _remember
from tests.server._link_fixture import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority', 'generation_publication_authority')


def _read(served, tool, **arguments):
    result = served.tools[tool](workspaces=['test'], **arguments)
    packet = rendered(result)
    assert not result.is_error, packet
    return packet


def test_outside_references_require_a_completed_scan_and_never_become_graph_items(served):
    registry = load_registry()
    entry = next(entry for entry in registry.workspaces if entry.workspace_id == WS)
    root = Path(entry.root_path)
    code = root / 'src/worker.py'
    code.parent.mkdir(parents=True)
    code.write_text('def run(): pass\n', encoding='utf-8')
    write_authority(Path(os.environ['DAECORE_HOME']), workspace_ids=(WS, OTHER))
    source = _remember(served, 'Read [code](src/worker.py), [missing](src/missing.py), '
                       '[web](https://example.org/guide) and [held](docs/guide.md).')
    before = _read(served, 'explore_link', root=source, direction='out')
    assert before['skipped'] == {'unresolved': 2, 'outside': 1}
    assert any(item['code'] == 'files_unchecked' for item in before['notices'])

    authority = load_authority('ordinary')
    policy = resolve_workspace_policy(authority, WS).policy_hash
    with closing(open_db(served.base)) as conn:
        scan = scan_workspace(conn, root=root, workspace_id=WS, policy_hash=policy, boot_id='reference-test')
    assert scan.complete
    after = _read(served, 'explore_link', root=source, direction='out')
    assert after['skipped'] == {'outside': 2, 'unresolved': 1}
    assert not any(item['code'] == 'files_unchecked' for item in after.get('notices', []))
    assert [item['id'] for item in after['items']] == [item['id'] for item in before['items']]
    counted = _read(served, 'fetch_stats', query={'where': {'id_prefix': ['mem_']}, 'reports': ['links']})
    assert counted['links']['written'] == {'held': 1, 'outside': 2, 'unresolved': 1, 'ambiguous': 0}
    listed = _read(served, 'inspect', id=source, links=True)
    assert sum(row.get('outside', False) for row in listed['items']) == 2

    # Starting a new scan invalidates its in-place inventory. The old rows
    # still exist, but cannot establish outside status until completion.
    with closing(open_db(served.base)) as conn:
        InventoryWriter(conn, WS, started_at=time.time(), boot_id='next-scan',
                        policy_hash=policy, root_identity=scan.root_identity)
    during = _read(served, 'explore_link', root=source, direction='out')
    assert during['skipped'] == before['skipped']
    assert any(item['code'] == 'files_unchecked' for item in during['notices'])
    # The link view says so beside its links, as every reply does.
    listed = _read(served, 'inspect', id=source, links=True)
    assert any(item['code'] == 'files_unchecked' for item in listed['notices']) and 'inspection' not in listed


def test_inline_paths_to_outside_and_missing_files_stay_out_of_link_filters(served):
    source = _remember(served, 'The implementation lives in `src/worker.py`.')
    absent = _read(served, 'browse', query={'where': {'links': [{'kind': 'points_to', 'absent': True}]}})
    present = _read(served, 'browse', query={'where': {'links': [{'kind': 'points_to'}]}})
    walked = _read(served, 'explore_link', root=source, direction='out')
    assert len(absent['items']) == 1
    assert present.get('items', []) == []
    assert walked['skipped'] == {'unresolved': 1}
    assert any(item['code'] == 'files_unchecked' for item in walked['notices'])
