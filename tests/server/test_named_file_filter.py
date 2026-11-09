"""File-name search uses completed observations and keeps workspace meaning."""
from __future__ import annotations

import os
from contextlib import closing
from pathlib import Path

import pytest

from daecore.config import load_authority, resolve_workspace_policy
from daecore.memory.records.authorship import MemoryAuthor
from daecore.retrieval.name_history import reconcile_name_history
from daecore.retrieval.name_scan import scan_workspace
from daecore.server.lifecycle import get_context
from daecore.storage.index.connections import open_db
from daecore.workspace.registry import load_registry
from tests._authority_fixtures import write_authority
from tests._helpers.evidence_ids import shown
from tests._helpers.replies import rendered
from tests.core.test_rooted_file_read import _alias
from tests.server._link_fixture import OTHER, TEXTS, WS
from tests.server._link_fixture import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority', 'generation_publication_authority')


@pytest.fixture
def named_files(served):
    registry = load_registry()
    roots = {entry.workspace_id: Path(entry.root_path) for entry in registry.workspaces}
    write_authority(Path(os.environ['DAECORE_HOME']), workspace_ids=(WS, OTHER))
    for workspace, path in ((WS, 'src/worker.py'), (OTHER, 'other/worker.py'), (WS, 'docs/guide.md')):
        target = roots[workspace] / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(TEXTS.get((workspace, path), 'def process_job(): pass\n'), encoding='utf-8')
    _alias(roots[WS] / 'alias', roots[WS] / 'src')
    texts = (
        ('qualified', 'Read `src/worker.py` before changing routing.', WS),
        ('alias', 'The alias `alias/worker.py` names the implementation.', WS),
        ('bare', 'In this workspace, read `worker.py`.', WS),
        ('other_bare', 'In the other workspace, read `worker.py`.', OTHER),
        ('document', 'The instructions are in guide.md.', WS),
    )
    ids = {name: served.store.remember(text, author=MemoryAuthor(workspace_id=workspace)).record.id
           for name, text, workspace in texts}
    capture = served.store.capture_name_targets()
    authority = load_authority('ordinary')
    with closing(open_db(served.base)) as conn:
        scans = [scan_workspace(conn, root=roots[entry.workspace_id], workspace_id=entry.workspace_id,
                                policy_hash=resolve_workspace_policy(authority, entry.workspace_id).policy_hash,
                                boot_id='finished-name-fixture') for entry in registry.workspaces]
    assert all(scan.complete for scan in scans)
    assert reconcile_name_history(served.store, get_context().config(), scans,
                                  registry=registry, boot_id='finished-name-fixture', capture=capture) > 0
    histories = served.store.name_histories(tuple(ids.values()))
    # Prove the alias fixture actually observed one physical file; the search
    # expectations below come from the written samples, not from these rows.
    for name in ('qualified', 'alias', 'bare'):
        found = [history[WS] for (record_id, _assertion, _key), history in histories.items()
                 if record_id == ids[name] and WS in history]
        assert any(item.state == 'present' and item.witness_path == 'src/worker.py' for item in found)
    return ids


@pytest.mark.parametrize('spelling', ['src/worker.py', 'worker.py', 'alias/worker.py'])
def test_each_spelling_finds_the_same_file_without_other_workspaces_bare_names(served, named_files, spelling):
    result = served.browse(filters={'named_file': spelling}, workspaces=['test'])
    packet = rendered(result)
    assert not result.is_error, packet
    assert {item['id'] for item in packet.get('items', [])} == {
        shown(named_files[name]) for name in ('qualified', 'alias', 'bare')
    }
    assert packet.get('names_as_of') is not None


def test_a_bare_document_name_is_searchable_even_when_it_forms_no_link(served, named_files):
    result = served.browse(filters={'named_file': 'guide.md'}, workspaces=['test'])
    packet = rendered(result)
    assert not result.is_error, packet
    assert {item['id'] for item in packet.get('items', [])} == {shown(named_files['document'])}


def test_an_ambiguous_name_reports_the_files_instead_of_combining_them(served, named_files):
    result = served.browse(filters={'named_file': 'worker.py'}, workspaces='all')
    packet = rendered(result)
    assert result.is_error
    assert packet['error']['code'] == 'ambiguous_name', packet
