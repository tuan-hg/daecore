"""Public-read predicates join current scan proofs to real canonical history."""
import json
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.annotation_writes import annotate_record
from daecore.memory.correction import revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest
from daecore.memory.name_state import ABSENCE_SECONDS, NameObservation
from daecore.memory.name_support import (
    NAMES_PREVIEW_BYTES,
    NameSupportRead,
    names_details,
    names_preview,
)
from daecore.storage.index import chunk_projection, connections
from daecore.storage.index.name_inventory import InventoryWriter
from daecore.workspace.filesystem import root_identity
from daecore.workspace.registry import Registry, WorkspaceEntry
from tests._helpers.memory_revisions import reviewed_revisions
from tests.memory.test_name_history import NOW

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority')
KEY = b'n' * 32


@pytest.fixture
def observed(store, tmp_path):
    path = tmp_path / 'names.db'
    entries = []
    for label in ('Left', 'Right'):
        root = tmp_path / label
        root.mkdir()
        entries.append(WorkspaceEntry(workspace_id=f'ws-{label.lower()}', display_name=label,
                       root_path=str(root), root_identity=root_identity(root)))
    record = store.remember('Use `old.py` and `OldAPI`.', now=NOW).record
    with closing(connections.open_db(path, encryption_key=KEY)) as index:
        chunk_projection.init_schema(index, embed_dim=4)
        yield SimpleNamespace(store=store, index=index, path=path, registry=Registry(tuple(entries)), record=record,
                              policies={entry.workspace_id: 'policy' for entry in entries})


def round_(state, at, present, *, publish=True, provenance='scan'):
    scans = {}
    for entry in state.registry.workspaces:
        writer = InventoryWriter(state.index, entry.workspace_id, started_at=at, boot_id='boot',
                                 policy_hash='policy', root_identity=entry.root_identity)
        scans[entry.workspace_id] = writer.finish(finished_at=at + 1, coverage_hash='a' * 64,
                                                   error=None, files_read=0)
    if publish:
        capture = state.store.capture_name_targets()
        observations = {target: tuple(NameObservation(key, scan.scan_id, scan.boot_id, scan.started_at,
            scan.finished_at, scan.coverage_hash, present[key] if isinstance(present, dict) else present,
            provenance=provenance) for key, scan in scans.items()) for target in capture.targets}
        state.store.commit_name_observations(capture, observations)
    return scans


def seed(state, *, present=True):
    round_(state, NOW.timestamp() + 1, present)
    round_(state, NOW.timestamp() + 100, False)
    return round_(state, NOW.timestamp() + 101 + ABSENCE_SECONDS, False)


def names(state, record_id=None, *, registry=None, policies=None, boot='boot', index=True):
    with closing(connections.open_db_readonly(state.path, encryption_key=KEY, allow_wal=True,
                 metadata_only=True)) as connection, state.store.database.query_snapshot() as reader:
        connection.execute('BEGIN')
        try:
            view = NameSupportRead(reader, connection if index else None,
                registry=state.registry if registry is None else registry,
                policy_hashes=state.policies if policies is None else policies, boot_id=boot)
            return view.missing(reader.get_record(record_id or state.record.id))
        finally:
            connection.rollback()


def test_distinct_names_group_the_workspaces_that_actually_held_them(observed):
    seed(observed)
    result = names(observed)
    assert [item.name for item in result] == ['OldAPI', 'old.py']
    assert [[item.workspace for item in name.workspaces] for name in result] == [['Left', 'Right']] * 2
    assert all(item.history.missing_since == NOW.timestamp() + 101
               for name in result for item in name.workspaces)


@pytest.mark.parametrize('change', ['boot', 'no_boot', 'policy', 'root', 'unproved_root', 'missing',
                                    'disabled', 'removed', 'no_index', 'partial', 'newer_scan'])
def test_unknown_or_obsolete_coverage_cannot_reuse_a_flag(observed, change):
    seed(observed)
    assert names(observed)
    options = {}
    if change in {'boot', 'no_boot'}:
        options['boot'] = 'another-boot' if change == 'boot' else None
    elif change == 'policy':
        options['policies'] = {'ws-left': 'changed', 'ws-right': 'policy'}
    elif change in {'root', 'unproved_root', 'missing', 'disabled'}:
        updates = {'root_identity': observed.registry.workspaces[1].root_identity if change == 'root' else ''} if 'root' in change else (
            {'availability': 'missing'} if change == 'missing' else {'disabled': True})
        options['registry'] = Registry(tuple(replace(entry, **updates) for entry in observed.registry.workspaces))
    elif change == 'removed':
        options['registry'] = Registry()
    elif change == 'no_index':
        options['index'] = False
    elif change == 'partial':
        entry = observed.registry.workspaces[0]
        InventoryWriter(observed.index, entry.workspace_id, started_at=NOW.timestamp() + 200 + ABSENCE_SECONDS,
                        boot_id='boot', policy_hash='policy', root_identity=entry.root_identity)
    else:
        round_(observed, NOW.timestamp() + 200 + ABSENCE_SECONDS, False, publish=False)
    assert names(observed, **options) == ()


def test_presence_anywhere_clears_flags_without_changing_query_revision(observed):
    seed(observed)
    assert names(observed)
    revision = observed.store.database.query_revision()
    round_(observed, NOW.timestamp() + 200 + ABSENCE_SECONDS, {'ws-left': False, 'ws-right': True})
    assert observed.store.database.query_revision() == revision
    assert names(observed) == ()


def test_unseen_and_removed_workspaces_do_not_supply_missing_names(observed):
    seed(observed, present={'ws-left': True, 'ws-right': False})
    assert all([item.workspace for item in name.workspaces] == ['Left'] for name in names(observed))
    assert names(observed, registry=Registry((observed.registry.workspaces[1],))) == ()
    with closing(connections.open_db_readonly(observed.path, encryption_key=KEY, allow_wal=True,
                 metadata_only=True)) as index, observed.store.database.query_snapshot() as reader:
        index.execute('BEGIN')
        view = NameSupportRead(reader, index, registry=Registry((observed.registry.workspaces[1],)),
                               policy_hashes=observed.policies, boot_id='boot')
        assert view.counts((reader.get_record(observed.record.id),)) == (0, 1)


@pytest.mark.parametrize('payload', ['[]', '["root","recipe",true,[],[["",[]]],[]]'])
def test_malformed_derived_coverage_cannot_break_memory_reads(observed, payload):
    seed(observed)
    assert names(observed)
    with observed.index:
        observed.index.execute('UPDATE name_scans SET coverage=?', (payload,))
    assert names(observed) == ()


def test_a_memory_without_post_assertion_presence_remains_unflagged(observed):
    round_(observed, NOW.timestamp() + 1, True)
    new = observed.store.remember('Use `never.py`.', now=NOW + timedelta(seconds=50)).record
    round_(observed, NOW.timestamp() + 100, False)
    round_(observed, NOW.timestamp() + 101 + ABSENCE_SECONDS, False)
    assert names(observed) and names(observed, new.id) == ()


def test_notes_keep_history_correction_clears_it_and_undo_requires_a_fresh_scan(observed):
    seed(observed)
    store, record = observed.store, observed.record
    at = NOW + timedelta(days=1, seconds=200)
    annotate_record(store, record.id, content='Additional context.', now=at,
                    expected_revisions=reviewed_revisions(store, record.id))
    assert names(observed)
    correction = supersede_record(store, record.id, CorrectionRequest(
        reason='Retire the advice.', now=at + timedelta(seconds=1),
        expected_revisions=reviewed_revisions(store, record.id),
    ))
    assert names(observed) == ()
    revert_correction(store, correction['correction_id'], now=at + timedelta(seconds=2))
    assert names(observed) == ()
    round_(observed, at.timestamp() + 3, False)
    assert names(observed)


def test_git_history_alone_cannot_claim_a_current_live_scan(observed):
    seed(observed)
    round_(observed, NOW.timestamp() + 200 + ABSENCE_SECONDS, False, provenance='git')
    assert names(observed) == ()
    round_(observed, NOW.timestamp() + 300 + ABSENCE_SECONDS, False)
    assert names(observed)


@pytest.mark.parametrize('text', ['short_name', '界' * 2000, 'a' + '\u0301' * 2000, '\\"\n\t' * 2000])
def test_preview_bounds_bytes_without_losing_counts_dates_or_exact_details(observed, text):
    from datetime import timezone

    from daecore.local_zone import tzinfo_zone
    from daecore.memory.name_support import NAME_SUPPORT_TIME_PATHS, NamesSupport
    from daecore.server.reply_contracts import validate_result
    from daecore.time_utils import LocalCalendar, shown_times

    seed(observed)
    sample = names(observed)[0]
    missing = tuple(replace(sample, name=text + str(number), workspaces=tuple(
        replace(sample.workspaces[0], workspace=text + str(workspace),
                history=replace(sample.workspaces[0].history, moved_to=text + '/moved.py'))
        for workspace in range(10))) for number in range(12))
    complete = names_details(missing)
    preview = names_preview(missing, observed.record.id)
    assert validate_result(preview, NamesSupport, label='names') == preview
    assert preview['status'] == 'gone' and preview['total'] == 12
    assert 1 <= len(preview['items']) <= 5
    assert preview['details'] == {'tool': 'inspect', 'id': observed.record.id, 'include': ['names']}
    for item in preview['items']:
        assert item['workspaces_total'] == 10
        assert all(workspace['missing_since'] == '2026-10-20T00:01:41Z' and workspace['missing_basis'] == 'scan'
                   for workspace in item['workspaces'])
        if item['name'] != missing[0].name and len(text) > 100:
            assert item['name_truncated']
    rendered = json.dumps(preview, ensure_ascii=False, separators=(',', ':'))
    assert len(json.dumps(rendered, ensure_ascii=False).encode('utf-8')) <= NAMES_PREVIEW_BYTES
    local = LocalCalendar(tzinfo_zone(timezone(timedelta(hours=5, minutes=45)), 'test'))
    shown = shown_times({'support': {'names': preview}}, NAME_SUPPORT_TIME_PATHS, local)['support']['names']
    rendered = json.dumps(shown, ensure_ascii=False, separators=(',', ':'))
    assert len(json.dumps(rendered, ensure_ascii=False).encode('utf-8')) <= NAMES_PREVIEW_BYTES
    assert names_details(missing) == complete
    assert complete['total'] == 12 and len(complete['items']) == 12
    assert complete['items'][-1]['name'] == text + '11'
    assert complete['items'][-1]['workspaces'][-1]['workspace'] == text + '9'


def test_name_only_and_combined_support_keep_citation_repair_requirements(observed):
    from daecore.memory.records.citations import CitationInput
    from daecore.memory.support import MemorySupport, memory_support
    from daecore.server.reply_contracts import result_schema, validate_result

    store = observed.store
    target = store.remember('An independent recommendation.', now=NOW).record
    source = store.remember('Use `old.py` for this recommendation.', citations=[CitationInput(target.id)], now=NOW).record
    seed(observed)
    supersede_record(store, target.id, CorrectionRequest(
        reason='Retire this recommendation.', now=NOW + timedelta(days=1, seconds=300),
        expected_revisions=reviewed_revisions(store, target.id),
    ))
    def admitted(record):
        return record.is_owned

    plain = memory_support(store.observe(observed.record.id), None, store.get, admitted,
                           missing_names=names(observed))
    assert set(plain) == {'names'}
    assert validate_result(plain, MemorySupport, label='support') == plain
    combined = memory_support(store.observe(source.id), None, store.get, admitted, missing_names=names(observed, source.id))
    assert combined['status'] == 'gone' and combined['names']['status'] == 'gone'
    assert validate_result(combined, MemorySupport, label='support') == combined
    legacy = memory_support(store.observe(source.id), None, store.get, admitted)
    assert 'names' not in legacy and validate_result(legacy, MemorySupport, label='support') == legacy
    unavailable = memory_support(store.observe(source.id), None, store.get, lambda record: False,
                                 missing_names=names(observed, source.id))
    assert unavailable['status'] == 'unavailable' and unavailable['names']['total'] == 1
    assert validate_result(unavailable, MemorySupport, label='support') == unavailable
    for field in ('edge_id', 'memory_revision', 'citations_revision', 'target_id', 'tool'):
        malformed = {key: value for key, value in combined.items() if key != field}
        with pytest.raises(ValueError):
            validate_result(malformed, MemorySupport, label='support')
    schema = result_schema(MemorySupport)
    assert schema['$defs']['NamesOnlySupport']['additionalProperties'] is False
