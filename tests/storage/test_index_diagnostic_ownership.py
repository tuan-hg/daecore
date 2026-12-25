"""Diagnostic ownership across real WAL crashes and bounded inventories."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest

from daecore import _atomic_file
from daecore.storage.database import open_encrypted_db
from daecore.storage.index import diagnostics, pointer
from daecore.storage.index import key as index_key
from daecore.storage.index.generations import candidates, lease, publication
from daecore.storage.index.pointer import catalog_paths
from daecore.storage.index.shared_generations import collect_shared_storage
from tests._helpers.index_diagnostics import write_diagnostic
from tests._helpers.processes import PROCESS_START
from tests.storage.test_index_diagnostics import KEY, _candidate, _cleanup
from tests.storage.test_index_diagnostics import clock as clock

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setattr(index_key, 'key_for_open', lambda **kwargs: KEY)
    monkeypatch.setattr(index_key, 'resolve_index_key', lambda **kwargs: KEY)


def _collect_shared(base):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        return list(collect_shared_storage(base))


def _family_bytes(*primaries):
    return {path: path.read_bytes() for primary in primaries for suffix in ('', '-wal', '-shm')
            if (path := Path(str(primary) + suffix)).exists()}


@pytest.mark.parametrize('partial_move', [False, True])
def test_shared_collection_cannot_mutate_diagnostic_wal_or_release_its_payloads(tmp_path, keys, partial_move):
    base = tmp_path / 'index.db'
    source = _candidate(pointer.generation_path(base, 1))
    catalog_path = next(catalog_paths(base))
    writer = '''
import os, sys
from pathlib import Path
from daecore.storage.index import connections
from tests.storage.test_search_atoms import _put
conn = connections.open_db(Path(sys.argv[1]), encryption_key=b'd' * 32)
_put(conn, 'docs/new.md', 'WAL-only diagnostic payload', vector=(1., 0., 0.))
conn.commit()
os._exit(97)
'''
    crashed = subprocess.run([sys.executable, '-c', PROCESS_START + writer, str(source)], capture_output=True, timeout=30)
    assert crashed.returncode == 97, crashed.stderr
    assert Path(str(source) + '-wal').stat().st_size > 0
    if partial_move:
        mover = '''
import os, sys
from pathlib import Path
from daecore.storage.index import key
from daecore.storage.index.generations import candidates, lease
from daecore.testing import crashpoints
key.resolve_index_key = lambda **kwargs: b'd' * 32
key.key_for_open = lambda **kwargs: b'd' * 32
def die(name):
    if name == 'index-diagnostic-member-moved':
        os._exit(97)
crashpoints.crashpoint = die
with lease.generation_lease(Path(sys.argv[1])):
    candidates.adopt_or_begin_generation(Path(sys.argv[1]), adopt_probe=lambda _path: False)
'''
        crashed = subprocess.run([sys.executable, '-c', PROCESS_START + mover, str(base)], capture_output=True, timeout=30)
        assert crashed.returncode == 97, crashed.stderr
    else:
        with lease.generation_lease(base):
            diagnostics.quarantine(base, source, reason='rejected')
    [record] = list(diagnostics.records(base))
    assert record.value['state'] == ('moving' if partial_move else 'retained')
    if not partial_move:
        _candidate(source)
        publication.commit_generation(base, source, encryption_key=KEY)
    before = _family_bytes(source, record.primary) if partial_move else _family_bytes(record.primary)
    with closing(open_encrypted_db(catalog_path, KEY, mode='recovery-ro')) as catalog:
        payloads = catalog.execute('SELECT digest,data FROM objects ORDER BY digest').fetchall()
    assert len(payloads) > 2, 'the detached WAL must refer to real shared payload objects'

    outcomes = _collect_shared(base)

    assert not any(result.status == 'failed' for result in outcomes), outcomes
    assert {path: path.read_bytes() if path.exists() else None for path in before} == before
    with closing(open_encrypted_db(catalog_path, KEY, mode='recovery-ro')) as catalog:
        assert catalog.execute('SELECT digest,data FROM objects ORDER BY digest').fetchall() == payloads
    if partial_move:
        with lease.generation_lease(base):
            assert list(diagnostics.maintain(base)) == []
        assert diagnostics.record_for_primary(base, record.primary).value['state'] == 'retained'
        assert not source.exists()


@pytest.mark.parametrize('first_state', ['retaining', 'malformed', 'closing'])
def test_inventory_progress_includes_records_without_cleanup_actions(tmp_path, monkeypatch, first_state):
    base = tmp_path / 'index.db'
    later = write_diagnostic(base, identity='f' * 32)
    # Seed history in capture order; the inventory must still visit the
    # lexically first, younger/noneligible record before the older one.
    first = write_diagnostic(base, age_days=1, identity='0' * 32)
    if first_state == 'malformed':
        first.path.write_bytes(b'{')
    elif first_state == 'closing':
        first.primary.unlink()
        # Current protocol interruption: the completion state was written,
        # but its compact-receipt filename was not yet published.
        value = {**first.value, 'state': 'removed', 'closed_at': time.time()}
        first.path.write_text(json.dumps(value), encoding='utf-8')
    monkeypatch.setattr(diagnostics, '_MAX_RECORDS', 1)
    initial = _cleanup(tmp_path)
    assert any(result.path == later.primary and result.status == 'deferred' for result in initial['outcomes'])
    assert not any(result.path == later.primary and 'local review' in result.reason for result in initial['outcomes'])
    for _ in range(2):
        _cleanup(tmp_path)
    assert not later.primary.exists()
    if first_state != 'closing':
        assert first.primary.exists()
    else:
        assert diagnostics.record_for_primary(base, first.primary).path.name.endswith('.closed.json')


def test_compact_history_cannot_fill_the_active_inventory_or_hide_replacement(tmp_path, keys):
    base = tmp_path / 'index.db'
    template = write_diagnostic(base, identity='0' * 32)
    template.primary.unlink()
    template.path.unlink()
    for number in range(diagnostics._MAX_RECORDS):
        identity = f'{number:032x}'
        value = {**template.value, 'id': identity, 'quarantine': f'index.db.gen-0001.quarantined-{identity}',
                 'state': 'removed', 'closed_at': time.time()}
        path = diagnostics.record_directory(base) / f'index.db.gen-0001-{identity}.closed.json'
        path.write_text(json.dumps(value), encoding='utf-8')
    expired = write_diagnostic(base, identity='e' * 32)
    unverified = write_diagnostic(base, identity='f' * 32, replacement=False)
    candidate = _candidate(pointer.generation_path(base, 1))
    publication.commit_generation(base, candidate, encryption_key=KEY)
    assert diagnostics.record_for_primary(base, unverified.primary).replacement is not None
    result = _cleanup(tmp_path)
    assert result['deleted'] == 1 and not result['errors'], result
    assert not expired.primary.exists() and unverified.primary.exists()


@pytest.mark.parametrize('field,value', [
    ('created_at', 10**400), ('created_at', 253402300800),
    ('closed_at', 1e100), ('created_at', -1),
])
def test_out_of_range_time_is_one_unreadable_record_not_an_owner_failure(tmp_path, field, value):
    base = tmp_path / 'index.db'
    malformed = write_diagnostic(base, identity='0' * 32)
    later = write_diagnostic(base, identity='f' * 32)
    payload = {**malformed.value, field: value}
    malformed.path.write_text(json.dumps(payload), encoding='utf-8')
    result = _cleanup(tmp_path)
    assert result['deleted'] == 1 and not result['errors'], result
    assert malformed.primary.exists() and not later.primary.exists()


@pytest.mark.parametrize('phase', ['retained', 'closed'])
@pytest.mark.parametrize('boundary', ['before', 'after'])
def test_record_phase_publication_resumes_after_process_death(tmp_path, phase, boundary):
    base = tmp_path / 'index.db'
    if phase == 'retained':
        source = pointer.generation_path(base, 1)
        source.write_bytes(b'original failed data')
    else:
        record = write_diagnostic(base)
    code = '''
import os, sys
from pathlib import Path
from daecore import _durable_file
from daecore.storage.index import diagnostics
from daecore.storage.index.generations import candidates, lease
base, phase, boundary = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
replace = _durable_file.durable_replace
def die(source, target):
    selected = source.name.endswith('.pending.json') if phase == 'retained' else target.name.endswith('.closed.json')
    if selected and boundary == 'before':
        os._exit(97)
    result = replace(source, target)
    if selected:
        os._exit(97)
    return result
_durable_file.durable_replace = die
with lease.generation_lease(base):
    if phase == 'retained':
        candidates.adopt_or_begin_generation(base, adopt_probe=lambda _path: False)
    else:
        [record] = list(diagnostics.records(base))
        for path, _identity in record.members:
            path.unlink()
        diagnostics.finish_removal(record)
'''
    result = subprocess.run([sys.executable, '-c', PROCESS_START + code, str(base), phase, boundary],
                            capture_output=True, timeout=30)
    assert result.returncode == 97, result.stderr
    if phase == 'retained':
        [record] = list(diagnostics.records(base))
        source.write_bytes(b'new resumable source')
        with lease.generation_lease(base):
            adopted = candidates.adopt_or_begin_generation(base, adopt_probe=lambda path: path.read_bytes() == b'new resumable source')
        assert adopted.adopted and source.read_bytes() == b'new resumable source'
        assert record.primary.read_bytes() == b'original failed data'
    else:
        assert not record.primary.exists()
        with lease.generation_lease(base):
            assert list(diagnostics.maintain(base)) == []
    current = diagnostics.record_for_primary(base, record.primary)
    assert current.value['state'] == ('retained' if phase == 'retained' else 'removed')
    assert not list(diagnostics.record_directory(base).glob('*.pending.json'))
    assert current.path.name.endswith('.closed.json') == (phase == 'closed')


@pytest.mark.parametrize('count,page_limit', [(2, 1), (256, None)])
def test_one_publication_qualifies_every_preexisting_diagnostic_without_a_census(tmp_path, keys, monkeypatch, count, page_limit):
    base = tmp_path / 'index.db'
    records = [write_diagnostic(base, identity=f'{number:032x}', replacement=False) for number in range(count)]
    if page_limit is not None:
        monkeypatch.setattr(diagnostics, '_MAX_RECORDS', page_limit)
    candidate = _candidate(pointer.generation_path(base, 1))
    before = {record.path: record.path.read_bytes() for record in records}
    with lease.generation_lease(base):
        publication.commit_generation(base, candidate, encryption_key=KEY)

    evidence = [diagnostics.record_for_primary(base, record.primary).replacement for record in records]
    assert all(item is not None for item in evidence)
    assert len({item['verified_at'] for item in evidence}) == 1
    assert len(list((diagnostics.record_directory(base) / 'replacements').glob('*.json'))) == 1
    assert {path: path.read_bytes() for path in before} == before, 'publication must not rewrite every diagnostic'


def test_verified_batch_cannot_qualify_a_future_failure_or_reset_its_first_time(tmp_path, clock):
    base = tmp_path / 'index.db'
    source = pointer.generation_path(base, 1)
    source.write_bytes(b'first rejected candidate')
    diagnostics.quarantine(base, source, reason='rejected')
    [first] = list(diagnostics.records(base))
    _candidate(source)
    publication.commit_generation(base, source, encryption_key=KEY)
    verified_at = diagnostics.record_for_primary(base, first.primary).replacement['verified_at']

    clock.restart(wall=clock.wall + 86400)
    next_source = pointer.generation_path(base, 2)
    next_source.write_bytes(b'later rejected candidate')
    [moved] = diagnostics.quarantine(base, next_source, reason='rejected')
    later = diagnostics.record_for_primary(base, moved)
    assert later.value['replacement_epoch'] != first.value['replacement_epoch']
    assert later.replacement is None
    assert diagnostics.record_for_primary(base, first.primary).replacement['verified_at'] == verified_at

    _candidate(next_source)
    publication.commit_generation(base, next_source, encryption_key=KEY)
    assert diagnostics.record_for_primary(base, later.primary).replacement['verified_at'] == clock.wall
    assert diagnostics.record_for_primary(base, first.primary).replacement['verified_at'] == verified_at


@pytest.mark.parametrize('page', ['readable', 'malformed', 'unreadable-cursor', 'exhausted-budget'])
def test_clock_extension_protects_unvisited_batches_across_a_restart(tmp_path, clock, monkeypatch, page):
    from daecore.storage.janitor import plan_prune

    base = tmp_path / 'index.db'
    older = write_diagnostic(base, age_days=2, identity='0' * 32, now=clock.wall, clock_sample=clock.sample())
    later = write_diagnostic(base, age_days=1, identity='f' * 32, now=clock.wall)
    assert older.value['replacement_epoch'] != later.value['replacement_epoch']
    monkeypatch.setattr(diagnostics, '_MAX_RECORDS', 1)
    cursor = diagnostics.record_directory(base) / 'cleanup-cursor.json'
    if page == 'malformed':
        older.path.write_bytes(b'{')
    elif page == 'unreadable-cursor':
        cursor.write_bytes(b'{')
    clock.wall += 20 * 86400
    clock.monotonic += 1
    before = {path: path.read_bytes() for path in diagnostics.record_directory(base).rglob('*') if path.is_file()}
    assert not plan_prune(tmp_path)
    assert {path: path.read_bytes() for path in before} == before, 'preview cannot persist a clock observation'
    if page == 'exhausted-budget':
        with lease.generation_lease(base):
            list(diagnostics.maintenance_page(base, deadline=clock.monotonic))
    else:
        assert _cleanup(tmp_path)['deleted'] == 0
    deadline = clock.wall + diagnostics.RETENTION_SECONDS
    observed = diagnostics.record_for_primary(base, later.primary)
    assert observed.replacement['deadline'] == deadline and observed.clock_extended

    clock.restart()
    assert _cleanup(tmp_path)['deleted'] == 0
    assert older.primary.exists() and later.primary.exists()
    if page == 'unreadable-cursor':
        cursor.unlink()  # Repair the fixture's independent inventory fault.
    clock.restart(wall=deadline)
    for _ in range(3):
        _cleanup(tmp_path)
    assert not later.primary.exists()
    assert older.primary.exists() == (page == 'malformed')


@pytest.mark.parametrize('directory_exists', [False, True])
def test_clock_maintenance_does_not_initialize_an_absent_or_empty_namespace(tmp_path, directory_exists):
    base = tmp_path / 'index.db'
    directory = diagnostics.record_directory(base)
    if directory_exists:
        directory.mkdir()
    with lease.generation_lease(base):
        assert list(diagnostics.maintenance_page(base)) == []
    assert directory.exists() == directory_exists
    assert list(directory.glob('*')) == []


@pytest.mark.parametrize('enrollment_state', ['missing', 'other-version', 'damaged', 'publication-refused'])
def test_unavailable_clock_evidence_never_authorizes_expiry(tmp_path, clock, monkeypatch, enrollment_state):
    base = tmp_path / 'index.db'
    record = write_diagnostic(base, age_days=8, now=clock.wall, clock_sample=clock.sample())
    control = diagnostics.record_directory(base) / 'enrollment.json'
    if enrollment_state == 'missing':
        control.unlink()
    elif enrollment_state == 'other-version':
        control.write_bytes(b'{"schema": 999}')
    elif enrollment_state == 'damaged':
        control.write_bytes(b'{"schema": true}')
    before = control.read_bytes() if control.exists() else None
    publish = _atomic_file.publish_bytes

    def refuse_clock(path, data, **kwargs):
        if path == control:
            raise OSError('clock publication refused')
        return publish(path, data, **kwargs)

    with monkeypatch.context() as fault:
        if enrollment_state == 'publication-refused':
            fault.setattr(_atomic_file, 'publish_bytes', refuse_clock)
        assert _cleanup(tmp_path)['deleted'] == 0
    assert record.primary.exists()
    if enrollment_state in {'damaged', 'publication-refused'}:
        assert control.read_bytes() == before, 'damaged or refused evidence must remain unchanged'
    else:
        # A missing enrollment, or another version's, starts a fresh retention window.
        observed = diagnostics.record_for_primary(base, record.primary)
        assert observed.replacement['deadline'] == clock.wall + diagnostics.RETENTION_SECONDS
        clock.restart(wall=observed.replacement['deadline'])
        assert _cleanup(tmp_path)['deleted'] == 1


@pytest.mark.parametrize('now', [float('nan'), float('inf'), -1, 253402300800])
def test_invalid_preview_clock_never_makes_a_diagnostic_eligible(tmp_path, now):
    from daecore.storage.janitor import plan_prune

    record = write_diagnostic(tmp_path / 'index.db', age_days=1)
    plan = plan_prune(tmp_path, now=now)
    assert not plan
    assert any('clock' in result.reason for result in plan.outcomes)
    assert record.primary.exists()


@pytest.mark.parametrize('boundary', ['before', 'after'])
def test_replacement_receipt_crash_boundary_never_infers_success_from_the_pointer(tmp_path, keys, monkeypatch, boundary):
    base = tmp_path / 'index.db'
    records = [write_diagnostic(base, replacement=False) for _ in range(2)]
    candidate = _candidate(pointer.generation_path(base, 1))
    code = '''
import os, sys
from pathlib import Path
from daecore.operations.contract import Initiator
from daecore.operations.runtime import operation_scope
from daecore import _atomic_file
from daecore.storage.index import diagnostics
from daecore.storage.index.generations import lease, publication
base, candidate, boundary = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
publish = _atomic_file.publish_bytes
def die(path, data, **kwargs):
    proof = path.parent.name == 'replacements'
    if proof and boundary == 'before':
        os._exit(97)
    result = publish(path, data, **kwargs)
    if proof:
        os._exit(97)
    return result
_atomic_file.publish_bytes = die
with operation_scope('daecore.cli.refresh', initiator=Initiator.INTERNAL), lease.generation_lease(base):
    publication.commit_generation(base, candidate, encryption_key=b'd' * 32)
'''
    result = subprocess.run([sys.executable, '-c', PROCESS_START + code, str(base), str(candidate), boundary],
                            capture_output=True, timeout=30)
    assert result.returncode == 97, result.stderr
    assert pointer.read_pointer(base).path == candidate
    proof = [diagnostics.record_for_primary(base, record.primary).replacement for record in records]
    assert all(item is not None for item in proof) == (boundary == 'after')
    later = time.time() + 8 * 86400
    monkeypatch.setattr(time, 'time', lambda: later)
    report = _cleanup(tmp_path)
    assert report['deleted'] == (2 if boundary == 'after' else 0), report
    assert all(record.primary.exists() for record in records) == (boundary == 'before')


@pytest.mark.parametrize('elapsed_advances', [True, False])
def test_sleep_aware_elapsed_clock_distinguishes_suspend_from_a_wall_jump(tmp_path, monkeypatch, elapsed_advances):
    from daecore.storage.janitor import plan_prune

    start = 1_800_000_000.0
    record = write_diagnostic(tmp_path / 'index.db', age_days=1, now=start,
        clock_sample={'process': diagnostics._CLOCK_INSTANCE, 'wall': start, 'monotonic': 100.0})
    monkeypatch.setattr(diagnostics, '_ELAPSED_CLOCK', 42)
    monkeypatch.setattr(time, 'time', lambda: start + 8 * 86400)
    monkeypatch.setattr(time, 'monotonic', lambda: 100.0)  # Ordinary POSIX clock pauses during suspend.

    def elapsed(clock_id):
        assert clock_id == 42
        return 100.0 + (8 * 86400 if elapsed_advances else 0)

    monkeypatch.setattr(time, 'clock_gettime', elapsed, raising=False)
    plan = plan_prune(tmp_path)
    assert (record.primary in {action.path for action in plan}) == elapsed_advances
    assert any('clock anomaly' in result.reason for result in plan.outcomes) != elapsed_advances
