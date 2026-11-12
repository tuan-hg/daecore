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
from daecore.storage.index.name_inventory import InventoryWriter, read_scan
from daecore.workspace.registry import load_registry
from tests._authority_fixtures import write_authority
from tests._helpers.evidence_ids import shown
from tests._helpers.replies import rendered
from tests.core.test_rooted_file_read import _alias
from tests.server._link_fixture import OTHER, TEXTS, WS
from tests.server._link_fixture import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority', 'generation_publication_authority')


def _finish_scans(served, only=None):
    """Scan and check every workspace, or ``only`` one: the others then keep their earlier rows."""
    registry = load_registry()
    roots = {entry.workspace_id: Path(entry.root_path) for entry in registry.workspaces}
    capture = served.store.capture_name_targets()
    authority = load_authority('ordinary')
    with closing(open_db(served.base)) as conn:
        scans = [scan_workspace(conn, root=roots[entry.workspace_id], workspace_id=entry.workspace_id,
                                policy_hash=resolve_workspace_policy(authority, entry.workspace_id).policy_hash,
                                boot_id='finished-name-fixture') for entry in registry.workspaces
                 if only in (None, entry.workspace_id)]
    assert all(scan.complete for scan in scans)
    assert reconcile_name_history(served.store, get_context().config(), scans,
                                  registry=registry, boot_id='finished-name-fixture', capture=capture) > 0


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
    _finish_scans(served)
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
    result = served.browse(query={'where': {'named_file': spelling}}, workspaces=['test'])
    packet = rendered(result)
    assert not result.is_error, packet
    assert {item['id'] for item in packet.get('items', [])} == {
        shown(named_files[name]) for name in ('qualified', 'alias', 'bare')
    }
    assert packet.get('files_checked_at') is not None
    # Only a path makes a match clear; the bare name may mean a file elsewhere.
    assert {item['id']: item['named_file_match'] for item in packet['items']} == {
        shown(named_files['qualified']): 'clear', shown(named_files['alias']): 'clear',
        shown(named_files['bare']): 'possible',
    }
    assert all(item['named_file'].endswith('/src/worker.py') for item in packet['items'])


def test_a_bare_document_name_is_searchable_even_when_it_forms_no_link(served, named_files):
    result = served.browse(query={'where': {'named_file': 'guide.md'}}, workspaces=['test'])
    packet = rendered(result)
    assert not result.is_error, packet
    assert {item['id'] for item in packet.get('items', [])} == {shown(named_files['document'])}


def test_an_ambiguous_name_reports_the_files_instead_of_combining_them(served, named_files):
    result = served.browse(query={'where': {'named_file': 'worker.py'}}, workspaces='all')
    packet = rendered(result)
    assert result.is_error
    assert packet['error']['code'] == 'ambiguous_name', packet


def test_an_alias_cannot_silently_select_a_colliding_physical_suffix(served, named_files):
    root = Path(load_registry().get(WS).root_path)
    target = root / 'vendor/alias/worker.py'
    target.parent.mkdir(parents=True)
    target.write_text('vendor = True\n', encoding='utf-8')
    served.store.remember('Vendor code lives in `vendor/alias/worker.py`.', author=MemoryAuthor(workspace_id=WS))
    _finish_scans(served)
    for tool in (served.browse, served.stats):
        result = tool(query={'where': {'named_file': 'alias/worker.py'}}, workspaces=['test'])
        packet = rendered(result)
        assert result.is_error and packet['error']['code'] == 'ambiguous_name', packet


def test_the_most_named_files_rank_clear_matches_before_possible_ones(served, named_files):
    for index in range(3):
        served.store.remember(f'Note {index}: see guide.md.', author=MemoryAuthor(workspace_id=WS))
    _finish_scans(served)
    result = served.stats(query={'group': ['named_file']}, workspaces=['test'])
    packet = rendered(result)
    assert not result.is_error, packet
    buckets = {bucket['key']['named_file'].rsplit('/', 1)[-1]: bucket for bucket in packet['groups']['buckets']}
    # The guide has more memories, all bare and possible; the worker's clear matches rank it first.
    assert buckets['guide.md']['records'] == 4 and buckets['guide.md']['matches'] == {'clear': 0, 'possible': 4}
    assert buckets['worker.py']['records'] == 3 and buckets['worker.py']['matches'] == {'clear': 2, 'possible': 1}
    order = [bucket['key']['named_file'].rsplit('/', 1)[-1] for bucket in packet['groups']['buckets']]
    assert order.index('worker.py') < order.index('guide.md')


def test_grouped_clear_and_possible_counts_have_exact_browse_memberships(served, named_files):
    root = Path(load_registry().get(WS).root_path)
    (root / 'extra').mkdir()
    (root / 'extra/worker.py').write_text('other = True\n', encoding='utf-8')
    _finish_scans(served)
    filters = {'named_file': 'src/worker.py'}
    result = served.stats(query={'where': filters, 'group': ['named_file']}, workspaces=['test'])
    packet = rendered(result)
    assert not result.is_error, packet
    assert packet['totals']['records'] == 3
    bucket, = packet['groups']['buckets']
    assert bucket['records'] == 3 and bucket['matches'] == {'clear': 2, 'possible': 1}
    assert packet.get('files_checked_at') is not None
    expected = {'clear': {shown(named_files['qualified']), shown(named_files['alias'])},
                'possible': {shown(named_files['bare'])}}
    for match, ids in expected.items():
        selected = {'named_file': bucket['key']['named_file'], 'named_file_match': match}
        listing = rendered(served.browse(query={'where': selected, 'include': ['totals']}, workspaces=['test']))
        counted = rendered(served.stats(query={'where': selected}, workspaces=['test']))
        assert {item['id'] for item in listing['items']} == ids
        assert listing['totals']['records'] == counted['totals']['records'] == bucket['matches'][match]
        assert {item['named_file_match'] for item in listing['items']} == {match}


def test_links_count_by_named_file_and_a_link_split_beside_documents(served, named_files):
    # Documents fall in no named_file bucket, but their links are still counted in the total.
    packet = rendered(served.stats(query={'from': 'links', 'where': {'id_prefix': ['mem_', 'doc_'], 'links': [{}]},
                                          'group': ['named_file', 'link_kind']}, workspaces=['test']))
    assert 'groups' in packet and packet['totals']['doc_'] >= 1, packet


def test_new_memories_are_counted_as_unchecked_without_claiming_absence(served, named_files):
    fresh = served.store.remember('A fresh assertion names `src/worker.py`.', author=MemoryAuthor(workspace_id=WS)).record
    for tool in (served.browse, served.stats):
        result = tool(query={'where': {'named_file': 'src/worker.py'}}, workspaces=['test'])
        packet = rendered(result)
        assert not result.is_error, packet
        notice, = [notice for notice in packet['notices'] if notice['code'] == 'files_unchecked']
        assert notice['count'] == 1
        if tool is served.browse:
            assert shown(fresh.id) not in {item['id'] for item in packet['items']}


def test_physical_names_remain_readable_while_alias_resolution_waits_for_a_scan(served, named_files):
    with closing(open_db(served.base)) as conn:
        scan = read_scan(conn, WS)
        InventoryWriter(conn, WS, started_at=scan.finished_at + 1, boot_id='running',
                        policy_hash=scan.policy_hash, root_identity=scan.root_identity)
    physical = served.browse(query={'where': {'named_file': 'src/worker.py'}}, workspaces=['test'])
    assert not physical.is_error and len(rendered(physical)['items']) == 3
    alias = served.browse(query={'where': {'named_file': 'alias/worker.py'}}, workspaces=['test'])
    assert alias.is_error and rendered(alias)['error']['code'] == 'file_checks_unavailable'


@pytest.mark.parametrize('changed_workspace', [WS, OTHER])
def test_cursor_binds_each_observation_batch_in_its_selected_workspaces(served, named_files, changed_workspace):
    for index in range(23):
        served.store.remember(f'File `src/worker.py` needs review number {index}.', author=MemoryAuthor(workspace_id=WS))
    _finish_scans(served)
    arguments = {'query': {'where': {'named_file': 'src/worker.py'}}, 'workspaces': ['test']}
    first = rendered(served.browse(**arguments))
    assert first.get('cursor') and len(first['items']) == 20
    database = served.store.database
    revisions = database.record_revision(), database.query_revision()
    _finish_scans(served, only=changed_workspace)
    assert (database.record_revision(), database.query_revision()) == revisions
    second = served.browse(**arguments, cursor=first['cursor'])
    if changed_workspace == WS:
        assert second.is_error and rendered(second)['error']['code'] == 'cursor_stale'
    else:
        assert not second.is_error, rendered(second)
        assert not ({item['id'] for item in first['items']} & {item['id'] for item in rendered(second)['items']})
