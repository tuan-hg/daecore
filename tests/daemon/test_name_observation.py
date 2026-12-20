"""Names use applied workspace policy and never block daemon readiness."""
from __future__ import annotations

import json
import os
import shutil
import threading
import zlib
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.config import UpdatesConfig, load_authority, load_config, resolve_workspace_policy
from daecore.daemon_process import name_observation
from daecore.memory.name_state import ABSENCE_SECONDS, assertion_basis, current_targets
from daecore.memory.store import MemoryStore
from daecore.operations.contract import Initiator
from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
from daecore.operations.runtime import operation_scope
from daecore.storage.index.connections import open_db_readonly
from daecore.storage.index.name_inventory import decode_tokens, inventory_files, read_scan
from daecore.workspace.registry import Registry, WorkspaceEntry
from tests._authority_fixtures import docs_source_stanza, write_authority
from tests._helpers.git import run_git
from tests._helpers.name_rounds import flags, histories
from tests._helpers.serving_index import create_index
from tests._helpers.workspace_registry import register_workspace, save_registry


@pytest.fixture
def installed_workspace(tmp_path, monkeypatch, absorb_authority, model_free_release):
    home, root = tmp_path / 'home', tmp_path / 'workspace'
    home.mkdir()
    (root / 'docs').mkdir(parents=True)
    (root / 'docs' / 'guide.md').write_text('prose_only_name', encoding='utf-8')
    (root / 'code.py').write_text('code_only_name', encoding='utf-8')
    monkeypatch.setenv('DAECORE_HOME', str(home))
    entry = WorkspaceEntry(workspace_id='ws-names', display_name='Names', root_path=str(root))
    register_workspace(entry)
    from daecore.storage.index import connections, file_ledger

    write_authority(home, workspace_ids=(entry.workspace_id,),
                    stanza_bodies={entry.workspace_id: docs_source_stanza(entry.workspace_id,
                        extra='[workspace."ws-names".discovery]\nenabled = true')})
    policy = resolve_workspace_policy(load_authority('ordinary'), entry.workspace_id)
    config = load_config(repo_root=root)
    create_index(config.index_path)
    with closing(connections.open_db(config.index_path)) as conn:
        file_ledger.write_workspace(conn, file_ledger.LedgerWorkspace(entry.workspace_id, policy.policy_hash, '[]', True))
        conn.commit()
    yield config, home, entry


def run(config, **options):
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        return name_observation.observe_names(config, boot_id='test-boot', **options)


def test_scan_reuses_published_policy_below_document_eligibility(installed_workspace, monkeypatch):
    from daecore.retrieval import file_ingest

    config, _, entry = installed_workspace
    monkeypatch.setattr(file_ingest, 'read_document',
                        lambda *_a, **_k: pytest.fail('name scan opened a corpus document for ingestion'))
    (scan,) = run(config)
    assert scan.complete and scan.files_read == 1
    conn = open_db_readonly(config.index_path, allow_wal=True, metadata_only=True)
    try:
        conn.execute('BEGIN')
        rows = {item.path: item for item in inventory_files(conn, read_scan(conn, entry.workspace_id))}
        assert decode_tokens(rows['code.py'].tokens) == ('code_only_name',)
        assert decode_tokens(rows['docs/guide.md'].tokens) == ()
    finally:
        conn.close()


@pytest.mark.parametrize('payload', ['regular', 'alternate empty', 'additional code', 'damaged'])
def test_only_exact_empty_tokens_skip_decoding(installed_workspace, canonical_store_authority, monkeypatch, payload):
    from daecore.retrieval import name_history
    from daecore.storage.index.connections import open_db
    from daecore.storage.index.name_inventory import encode_tokens
    from daecore.workspace.registry import load_registry

    config, _, entry = installed_workspace
    decoded = []

    def trace(data):
        decoded.append(data)
        return decode_tokens(data)

    monkeypatch.setattr(name_history, 'decode_tokens', trace)
    with closing(MemoryStore(config)) as store, operation_scope(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER,
    ):
        record = store.remember('Check `extra_function` and `docs/guide.md`.').record
        registry = load_registry()
        scans = name_observation.observe_names(config, boot_id='tokens', registry=registry)
        data = {'regular': encode_tokens(()), 'alternate empty': zlib.compress(b'[ ]'),
                'additional code': encode_tokens(['extra_function']), 'damaged': encode_tokens(()) + b'x'}[payload]
        if payload != 'regular':
            with closing(open_db(config.index_path)) as db, db:
                assert db.execute('UPDATE name_files SET tokens=? WHERE path=?', (data, 'docs/guide.md')).rowcount == 1
        unchecked = []
        result = name_history.reconcile_name_history(store, config, scans, registry=registry, boot_id='tokens',
                                                     unchecked=unchecked)
        assert result.published
        assert (data in decoded) is (payload != 'regular')
        if payload == 'damaged':
            assert unchecked == [(entry.workspace_id, 'inventory_unreadable', None)]
            return
        assert not unchecked
        rows = store.database.name_round_rows(store.database.name_published_round(), [record.id], files=True)
        present = [row for group in rows.values() for row in group.values() if row.history.state == 'present']
        assert len(present) == (2 if payload == 'additional code' else 1)
        assert [row.history.witness_path for row in present if row.files] == ['docs/guide.md']


def test_one_live_name_walk_also_marks_new_documents(installed_workspace, monkeypatch):
    from daecore.retrieval import name_scan
    from daecore.server.lifecycle import ServingContext
    from daecore.storage.index import file_ledger

    config, _, entry = installed_workspace
    new_file = Path(entry.root_path) / 'docs' / 'another.md'
    new_file.write_text('one new document', encoding='utf-8')
    roots = []
    walk = name_scan.walk_shared

    def count_walk(root, *args, **kwargs):
        roots.append(root)
        return walk(root, *args, **kwargs)

    monkeypatch.setattr(name_scan, 'walk_shared', count_walk)
    with ServingContext(config) as serving:
        (scan,) = run(config, file_turns=serving.file_turns)
    assert roots == [Path(entry.root_path)]
    assert scan.complete
    with closing(open_db_readonly(config.index_path, allow_wal=True)) as conn:
        assert file_ledger.read_file(conn, entry.workspace_id, 'docs/another.md').pending == 'read'


def test_policy_change_waits_for_a_matching_publication(installed_workspace):
    config, home, entry = installed_workspace
    assert run(config)[0].complete
    write_authority(home, workspace_ids=(entry.workspace_id,), global_ignore=('code.py',))
    (scan,) = run(config)
    assert not scan.complete and scan.coverage_hash is None


@pytest.mark.parametrize('state', ['removed', 'disabled', 'missing'])
def test_lost_registration_or_availability_invalidates_prior_coverage(installed_workspace, state):
    config, home, entry = installed_workspace
    assert run(config)[0].complete
    if state == 'removed':
        save_registry(Registry())
        write_authority(home)
    else:
        changed = replace(entry, disabled=True) if state == 'disabled' else replace(entry, availability='missing')
        save_registry(Registry((changed,)))
    (scan,) = run(config)
    assert not scan.complete
    task = name_observation.name_observation_task(config)
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        assert task() is None  # Unavailable workspaces do not accelerate healthy scans.


def test_cancelled_observation_checks_nothing_and_keeps_the_last_scan(installed_workspace):
    config, _, entry = installed_workspace

    def last_scan():
        with closing(open_db_readonly(config.index_path, allow_wal=True, metadata_only=True)) as conn:
            return read_scan(conn, entry.workspace_id)

    assert run(config)[0].complete
    finished = last_scan()
    stop = threading.Event()
    stop.set()
    # A cancelled round yields no scan to check names with, and the finished one stays current.
    with pytest.raises(InterruptedError):
        run(config, stop_event=stop)
    assert last_scan() == finished


def test_a_walk_cancelled_in_the_last_workspace_ends_the_round(installed_workspace, monkeypatch):
    from daecore.retrieval import name_scan

    config, _, entry = installed_workspace
    walking, walk = threading.Event(), name_scan.walk_shared

    def cancel_once_walking(*args, **kwargs):
        walking.set()
        return walk(*args, **kwargs)

    monkeypatch.setattr(name_scan, 'walk_shared', cancel_once_walking)
    # The walk stops with a cancelled receipt; the round must end there, not return a cut-short scan for
    # the round to finish with.
    with pytest.raises(InterruptedError):
        run(config, cancelled=walking.is_set)
    with closing(open_db_readonly(config.index_path, allow_wal=True, metadata_only=True)) as conn:
        scan = read_scan(conn, entry.workspace_id)
    assert not scan.complete and scan.error == 'InterruptedError'


def test_a_round_without_memories_checks_each_project_with_no_names(installed_workspace, tmp_path):
    import json

    config, home, entry = installed_workspace
    register_workspace(WorkspaceEntry(workspace_id='ws-away', display_name='Away',
                                      root_path=str(tmp_path / 'away'), availability='missing'))
    from daecore.config import authority_config_path

    with authority_config_path().open('a', encoding='utf-8') as authority:
        authority.write('\n[workspace."ws-away"]\n')
    task = name_observation.name_observation_task(config)
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        assert task() is None
    events = [json.loads(line) for line in (home / 'daemon_events.jsonl').read_text(encoding='utf-8').splitlines()]
    # The round leaves one record that names both projects, with the same reason a round with memories
    # gives: no store must not hide a project it could not check.
    (record,) = [event for event in events if event['kind'].startswith('code_references.')]
    assert {key: record[key] for key in ('kind', 'level', 'workspaces', 'unchecked')} == {
        'kind': 'code_references.round_checked', 'level': 'warn', 'workspaces': {'ws-names': {'eligible': 0}},
        'unchecked': {'ws-away': {'reason': 'workspace_unavailable'}}}


def test_an_installation_with_nothing_to_check_finishes_its_rounds(tmp_path, monkeypatch):
    import json

    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    write_authority(home)
    # No project, no memory and no index yet, as on a fresh installation.
    config = SimpleNamespace(index_path=home / 'index.db', embedder_model='test', memory_root=home / 'memory',
                             repo_root=tmp_path)
    task = name_observation.name_observation_task(config)
    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
        assert task() is None
    events = [json.loads(line) for line in (home / 'daemon_events.jsonl').read_text(encoding='utf-8').splitlines()]
    assert [(event['kind'], event.get('workspaces')) for event in events
            if event['kind'].startswith('code_references.')] == [('code_references.round_checked', {})]


@pytest.mark.skipif(os.name != 'nt', reason='Windows file sharing')
def test_hourly_check_keeps_the_last_sighting_during_a_sharing_violation(
    installed_workspace, canonical_store_authority,
):
    import win32con
    import win32file

    from daecore.memory.name_state import UncheckedReason

    config, _, entry = installed_workspace
    path = Path(entry.root_path) / 'code.py'
    with closing(MemoryStore(config)) as store:
        record = store.remember('Check `code_only_name` here.').record

    def check():
        with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
            assert name_observation.name_observation_task(config)() is None
        with closing(MemoryStore(config, create=False)) as store:
            published = store.database.name_published_round()
            project = store.database.name_round_projects(published)[entry.workspace_id]
            history = next(iter(histories(store, (record.id,)).values()))[entry.workspace_id]
            assert not flags(store, record.id)
            return published, project, history

    first, checked, seen = check()
    assert checked.unchecked is None and seen.state == 'present'
    handle = win32file.CreateFile(str(path), win32con.GENERIC_READ, 0, None, win32con.OPEN_EXISTING, 0, None)
    try:
        second, refused, retained = check()
        assert second > first and refused.unchecked == UncheckedReason.SCAN_INCOMPLETE
        assert retained == seen
    finally:
        handle.Close()
    third, recovered, current = check()
    assert third > second and recovered.unchecked is None
    assert current.state == 'present' and current.scan_id == recovered.scan_id != seen.scan_id


def test_scheduler_callbacks_in_one_process_share_its_proved_epoch(installed_workspace):
    config, _, entry = installed_workspace
    identities = []
    for _ in range(2):
        task = name_observation.name_observation_task(config)
        with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
            assert task() is None
        conn = open_db_readonly(config.index_path, allow_wal=True, metadata_only=True)
        try:
            identities.append(read_scan(conn, entry.workspace_id).boot_id)
        finally:
            conn.close()
    from daecore.retrieval.name_history import current_observation_epoch

    assert identities == [current_observation_epoch()] * 2


def test_completed_scan_is_published_even_when_no_memory_names_a_file(installed_workspace, canonical_store_authority):
    from daecore.retrieval.name_history import reconcile_name_history
    from daecore.workspace.registry import load_registry

    config, _, entry = installed_workspace
    with closing(MemoryStore(config)) as store:
        with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
            registry = load_registry()
            scans = name_observation.observe_names(config, boot_id='empty-store', registry=registry)
            assert scans[0].complete
            report = reconcile_name_history(store, config, scans, registry=registry, boot_id='empty-store')
        assert report.published
        published = store.database.name_published_round()
        project = store.database.name_round_projects(published)[entry.workspace_id]
        assert (project.scan_id, project.scan_finished) == (scans[0].scan_id, scans[0].finished_at)
        staged = store.database.name_staged_round(published)
        assert not (staged.rows or staged.results or staged.headers or staged.dropped)
        assert staged.inherited == (0, 0)


@pytest.mark.parametrize('in_place', [True, False])
@pytest.mark.parametrize('interruption', ['cancel', 'new scan', 'altered path', 'missing page'])
def test_streamed_listing_changes_never_reach_readers(installed_workspace, canonical_store_authority,
                                                      monkeypatch, interruption, in_place):
    from daecore.memory import name_state
    from daecore.retrieval import name_history
    from daecore.storage.index.connections import open_db
    from daecore.workspace.registry import load_registry

    config, _, entry = installed_workspace
    root = Path(entry.root_path)
    registry = load_registry()
    monkeypatch.setattr(name_state, 'ROUND_BATCH_ROWS', 1)
    monkeypatch.setattr(name_state, 'ROUND_BATCH_PAUSE_SECONDS', 0)
    if not in_place:
        monkeypatch.setattr(name_state, 'LISTING_CHANGE_FILES', 0)
    cancelled = False

    def publish(scans):
        return name_history.reconcile_name_history(store, config, scans, registry=registry, boot_id='listing',
                                                   cancelled=lambda: cancelled)

    def scan():
        return name_observation.observe_names(config, boot_id='listing', registry=registry)

    pages = name_history.inventory_path_pages

    def disturb(conn, current, size):
        nonlocal cancelled
        source = pages(conn, current, size)
        yield next(source)
        # A real writer can advance the index here. No read transaction should
        # span the pause between canonical store writes.
        assert not conn.in_transaction
        assert store.database.name_published_round() == before
        if interruption == 'cancel':
            cancelled = True
        elif interruption == 'new scan':
            assert scan()[0].scan_id != current.scan_id
        elif interruption == 'missing page':
            return
        else:
            with closing(open_db(config.index_path)) as writer, writer:
                writer.execute('UPDATE name_files SET signature=? WHERE path=?',
                               (json.dumps(['changed', str(root / 'changed.py'), []]), 'z.py'))
        yield from source

    with closing(MemoryStore(config)) as store, operation_scope(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER,
    ):
        store.remember('Read `code.py`.', now=datetime(2026, 10, 20, tzinfo=UTC))
        assert publish(scan()).published
        before = store.database.name_published_round()
        old = store.database.name_round_projects(before)[entry.workspace_id].alias_map
        listed = store.database.name_listing_identity(old)
        (root / 'z.py').write_text('extra = 1')
        monkeypatch.setattr(name_history, 'inventory_path_pages', disturb)
        if interruption == 'cancel':
            with pytest.raises(InterruptedError):
                publish(scan())
            cancelled = False
        else:
            assert not publish(scan()).published
        assert store.database.name_published_round() == before
        assert store.database.name_listing_identity(old) == listed
        monkeypatch.setattr(name_history, 'inventory_path_pages', pages)
        assert publish(scan()).published
        after = store.database.name_published_round()
        new = store.database.name_round_projects(after)[entry.workspace_id].alias_map
        assert (new == old) is in_place and store.database.name_listing_identity(new) != listed
        assert dict(store.database.name_alias_pairs(new))['z.py'] == (root.resolve() / 'z.py').as_posix()
        monkeypatch.setattr(name_history, 'inventory_path_pages',
                            lambda *_: pytest.fail('reread a complete, unchanged listing'))
        assert publish(scan()).published


@pytest.mark.parametrize(('relative', 'actual'), [
    ('docs/guide.md', 'docs/guide.md'),
    ('docs//./guide.md', 'docs/guide.md'),
    ('docs/guide.md', 'other/real.md'),
    ('../docs/guide.md', '../docs/guide.md'),
    ('docs/guide.md', None),
])
def test_inventory_paths_preserve_logical_matches_and_physical_witnesses(
    installed_workspace, canonical_store_authority, relative, actual,
):
    from daecore.retrieval.name_history import reconcile_name_history
    from daecore.storage.index.connections import open_db
    from daecore.workspace.registry import load_registry

    config, _, entry = installed_workspace
    root = Path(entry.root_path).resolve()
    physical = root / actual if actual else None
    with closing(MemoryStore(config)) as store, operation_scope(
        BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER,
    ):
        record = store.remember('Read `docs/guide.md`.').record
        scans = name_observation.observe_names(config, boot_id='spelling')
        with closing(open_db(config.index_path)) as conn, conn:
            signature = json.dumps(['recipe', str(physical) if physical else None, []])
            assert conn.execute('UPDATE name_files SET path=?,signature=? WHERE path=?',
                                (relative, signature, 'docs/guide.md')).rowcount == 1
        unchecked = []
        result = reconcile_name_history(store, config, scans, registry=load_registry(), boot_id='spelling',
                                        unchecked=unchecked)
        assert result.published
        if physical is None or '..' in physical.parts:
            assert unchecked == [(entry.workspace_id, 'inventory_unreadable', None)]
            return
        assert not unchecked
        db = store.database
        published = db.name_published_round()
        project = db.name_round_projects(published)[entry.workspace_id]
        assert dict(db.name_alias_pairs(project.alias_map))[relative] == physical.as_posix()
        rows = db.name_round_rows(published, (record.id,), files=True)
        row, = [group[entry.workspace_id] for group in rows.values() if group[entry.workspace_id].files]
        assert row.files == (physical.as_posix(),) and row.history.witness_path == actual


def test_scan_keeps_multiple_files_and_separates_a_file_from_code_name_evidence(
    installed_workspace, canonical_store_authority,
):
    from daecore.retrieval.name_history import reconcile_name_history
    from daecore.workspace.registry import load_registry

    config, _, entry = installed_workspace
    root = Path(entry.root_path)
    for path in ('alpha/config.py', 'beta/config.py', 'Type.method'):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text('setting = True\n', encoding='utf-8')
    (root / 'code.py').write_text('Type.method()\n', encoding='utf-8')
    with closing(MemoryStore(config)) as store:
        at = datetime(2026, 10, 20, tzinfo=UTC)
        ambiguous = store.remember('Read `config.py`.', now=at).record
        mixed = store.remember('Review `Type.method`.', now=at).record
        with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
            registry = load_registry()
            scans = name_observation.observe_names(config, boot_id='possible-files', registry=registry)
            assert scans[0].complete
            assert reconcile_name_history(store, config, scans, registry=registry, boot_id='possible-files').published
        published = store.database.name_published_round()

        def files(record_id):
            return [row.files for rows in store.database.name_round_rows(published, (record_id,), files=True).values()
                    for row in rows.values()]

        assert files(ambiguous.id) == [
            tuple((root / path).resolve().as_posix() for path in ('alpha/config.py', 'beta/config.py'))]
        assert files(mixed.id) == [((root / 'Type.method').resolve().as_posix(),)]
        for record in (ambiguous, mixed):
            history = next(iter(histories(store, (record.id,)).values()))[entry.workspace_id]
            assert history.state == 'present' and history.witness_path is None


def _move_listing(config, root, entry, change):
    """A move needs the physical destination, even in scans with many different aliases."""
    from daecore.storage.index.connections import open_db

    with closing(open_db(config.index_path)) as conn, conn:
        if change == 'shadowed':
            conn.execute('UPDATE name_files SET signature=? WHERE path=?',
                         (json.dumps(['test', str(root.resolve() / 'other.py'), []]), 'new.py'))
        else:
            conn.execute('UPDATE name_files SET path=? WHERE path=?', ('alias.py', 'new.py'))
        if change == 'many_aliases':
            conn.executemany('INSERT INTO name_files SELECT workspace_id,?,scan_id,?,code_state,content_digest,tokens '
                             'FROM name_files WHERE workspace_id=? AND path=?',
                             ((f'logical/{i}', json.dumps(['test', str(root / 'target' / str(i)), []]),
                               entry.workspace_id, 'docs/guide.md') for i in range(4100)))
            conn.execute('UPDATE name_scans SET files_seen=files_seen+4100 WHERE workspace_id=?', (entry.workspace_id,))
        return read_scan(conn, entry.workspace_id)


@pytest.mark.parametrize('change', ['delete', 'exact_move', 'alias_only', 'many_aliases', 'shadowed'])
def test_real_inventory_records_absence_and_clears_it_when_a_file_returns(installed_workspace, canonical_store_authority, change):
    from daecore.retrieval.name_history import reconcile_name_history
    from daecore.workspace.registry import load_registry

    config, _, entry = installed_workspace
    instant = datetime(2026, 10, 20, tzinfo=UTC)
    root = Path(entry.root_path)
    if change != 'delete':
        if shutil.which('git') is None:
            pytest.skip('git is not installed')
        run_git(root, 'init', '-q')
        run_git(root, 'add', 'code.py')
        run_git(root, 'commit', '-qm', 'Initial contents')
    with closing(MemoryStore(config)) as store:
        record = store.remember('Use `code.py`.', now=instant).record
        basis = assertion_basis(record, store.subject_events_for_record(record.id), store.database.undone_effects_for_record(record.id))
        target, = current_targets(record, basis)

        def observe(at):
            with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['name-observation'], initiator=Initiator.SCHEDULER):
                registry = load_registry()
                scans = name_observation.observe_names(config, boot_id='integration-boot', registry=registry,
                                                       clock=lambda: instant.timestamp() + at)
                assert scans[0].complete
                if change in {'alias_only', 'many_aliases', 'shadowed'} and 100 <= at <= 100 + ABSENCE_SECONDS:
                    scans = [_move_listing(config, root, entry, change)]
                assert reconcile_name_history(store, config, scans, registry=registry,
                                              boot_id='integration-boot').published
            return flags(store, record.id)

        assert not observe(1)
        path = root / 'code.py'
        if change != 'delete':
            path.rename(root / 'new.py')
            run_git(root, 'add', '-A', '--', 'code.py', 'new.py')
            run_git(root, 'commit', '-qm', 'Move code')
        else:
            path.unlink()
        assert not observe(100)
        assert observe(100 + ABSENCE_SECONDS) == ('code.py',)
        history = histories(store, (record.id,))[(record.id, basis.identity, target.key)][entry.workspace_id]
        assert history.moved_to == ('new.py' if change in {'exact_move', 'alias_only', 'many_aliases'} else None)
        path.write_text('code_only_name', encoding='utf-8')
        assert not observe(200 + ABSENCE_SECONDS)


def test_long_name_scan_runs_after_startup_on_the_worker(monkeypatch, tmp_path):
    from daecore.daemon_process import resource_observation, services

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_ARTIFACT_PRUNE_DISABLED', '1')
    started, release, done, stop = (threading.Event() for _ in range(4))
    threads = []

    def callback():
        threads.append(threading.current_thread().name)
        started.set()
        try:
            assert release.wait(5)
        finally:
            done.set()

    monkeypatch.setattr(name_observation, 'name_observation_task', lambda *_a, **_k: callback)
    monkeypatch.setattr(name_observation, 'NAME_SCAN_STARTUP_DELAY', 0)
    monkeypatch.setattr(resource_observation, 'resource_observation_task', lambda *_a, **_k: lambda: None)
    try:
        services.start_scheduler(config=SimpleNamespace(updates=UpdatesConfig(check=False)), stop_event=stop)
        assert started.wait(5)
        assert threads == ['daecore-scheduler']
    finally:
        stop.set()
        release.set()
        assert done.wait(5)
