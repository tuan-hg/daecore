"""Failed derived indexes need owned, qualified replacement evidence to expire."""
import json
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

import pytest

from daecore import _atomic_file
from daecore.storage.index import chunk_projection, connections, diagnostics, pointer
from daecore.storage.index import key as index_key
from daecore.storage.index.generations import artifacts, candidates, lease, publication, retention
from daecore.storage.janitor import plan_prune
from tests._helpers.index_diagnostics import write_diagnostic

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


@pytest.mark.parametrize('pointer_present', [False, True])
def test_filename_age_and_pointer_presence_cannot_release_diagnostic_data(tmp_path, pointer_present):
    base = tmp_path / 'index.db'
    candidate = pointer.generation_path(base, 1)
    candidate.write_bytes(b'rejected unserved index bytes')
    quarantined = diagnostics.quarantine(base, candidate, reason='rejected')
    assert quarantined and not candidate.exists()
    if pointer_present:
        other = pointer.generation_path(base, 2)
        other.write_bytes(b'pointer presence is not verification')
        pointer.pointer_path(base).write_text(json.dumps({
            'schema': pointer._POINTER_SCHEMA, 'generation': 2,
            'filename': other.name, 'created_at': time.time(),
        }), encoding='utf-8')
    before = {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()}

    plan = plan_prune(tmp_path, now=time.time() + 31 * 86400)

    assert not any(action.path in quarantined for action in plan)
    assert any('No verified replacement publication' in result.reason for result in plan.outcomes)
    assert all(path.read_bytes() == b'rejected unserved index bytes' for path in quarantined)
    assert {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()} == before


KEY = b'd' * 32


@pytest.fixture
def clock(monkeypatch):
    class Clock:
        wall = 1_800_000_000.0
        monotonic = 10.0
        process = 'a' * 32

        def restart(self, *, wall=None):
            import uuid

            self.process = uuid.uuid4().hex
            monkeypatch.setattr(diagnostics, '_CLOCK_INSTANCE', self.process)
            if wall is not None:
                self.wall = wall

        def sample(self):
            return {'process': self.process, 'wall': self.wall, 'monotonic': self.monotonic}

    sample = Clock()
    monkeypatch.setattr(diagnostics, '_CLOCK_INSTANCE', sample.process)
    monkeypatch.setattr(time, 'time', lambda: sample.wall)
    monkeypatch.setattr(time, 'monotonic', lambda: sample.monotonic)
    if hasattr(time, 'clock_gettime'):
        monkeypatch.setattr(time, 'clock_gettime', lambda _clock: sample.monotonic)
    monkeypatch.setattr(index_key, 'key_for_open', lambda **kwargs: KEY)
    monkeypatch.setattr(index_key, 'resolve_index_key', lambda **kwargs: KEY)
    return sample


def _candidate(path, *, current_schema=True):
    with closing(connections.open_db(path, encryption_key=KEY)) as conn:
        if current_schema:
            chunk_projection.init_schema(conn, embed_dim=3)
        else:
            conn.execute('CREATE TABLE proof (value TEXT)')
        conn.commit()
        conn.execute('PRAGMA journal_mode=DELETE')
    return path


def _rejected(base):
    source = pointer.generation_path(base, 1)
    source.write_bytes(b'failed candidate')
    with lease.generation_lease(base):
        diagnostics.quarantine(base, source, reason='rejected')
    [record] = list(diagnostics.records(base))
    return record


def _cleanup(home):
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope
    from daecore.storage.janitor import collect_disposable

    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        return collect_disposable(home)


@pytest.mark.parametrize('boundary', ['invalid', 'integrity-only', 'pointer-readback'])
def test_failed_or_insufficient_replacement_never_starts_expiry(tmp_path, clock, monkeypatch, boundary):
    base = tmp_path / 'index.db'
    rejected = _rejected(base)
    candidate = pointer.generation_path(base, 1)
    if boundary == 'invalid':
        candidate.write_bytes(b'bad replacement')
        with pytest.raises(publication.IndexIntegrityError):
            publication.commit_generation(base, candidate, encryption_key=KEY)
    else:
        _candidate(candidate, current_schema=boundary != 'integrity-only')
        if boundary == 'pointer-readback':
            read_bytes = Path.read_bytes

            def unreadable(path):
                if path == pointer.pointer_path(base):
                    raise OSError('pointer readback refused')
                return read_bytes(path)

            monkeypatch.setattr(Path, 'read_bytes', unreadable)
            with pytest.raises(publication.PointerDurabilityError, match='read back'):
                publication.commit_generation(base, candidate, encryption_key=KEY)
        else:
            publication.commit_generation(base, candidate, encryption_key=KEY)
    assert diagnostics.record_for_primary(base, rejected.primary).replacement is None
    clock.wall += 40 * 86400
    clock.restart()
    assert _cleanup(tmp_path)['deleted'] == 0
    assert rejected.primary.read_bytes() == b'failed candidate'


def test_real_verified_publication_starts_calendar_expiry_and_later_writes_survive(tmp_path, clock):
    base = tmp_path / 'index.db'
    rejected = _rejected(base)
    built = _candidate(pointer.generation_path(base, 1))
    with lease.generation_lease(base):
        publication.commit_generation(base, built, encryption_key=KEY)
    record = diagnostics.record_for_primary(base, rejected.primary)
    assert record.replacement['verified_at'] == clock.wall
    deadline = clock.wall + 7 * 86400
    assert record.replacement['deadline'] == deadline
    with closing(connections.open_db(built, encryption_key=KEY)) as live:
        live.execute("INSERT INTO daecore_meta(key,value) VALUES('later-live-write', 'must survive')")
        live.commit()
    clock.restart(wall=deadline - 1)
    assert _cleanup(tmp_path)['deleted'] == 0
    clock.wall = deadline
    report = _cleanup(tmp_path)
    assert report['deleted'] == 1 and not report['errors'], report
    assert not rejected.primary.exists()
    record = diagnostics.record_for_primary(base, rejected.primary)
    assert record.value['state'] == 'removed' and record.value['closed_at'] == deadline
    assert record.value['reason'] == rejected.value['reason']
    with closing(connections.open_db_readonly(built, encryption_key=KEY, allow_wal=True)) as live:
        assert live.execute("SELECT value FROM daecore_meta WHERE key='later-live-write'").fetchone()[0] == 'must survive'


@pytest.mark.parametrize('direction', ['backward-restart', 'forward-running', 'backward-running'])
def test_detected_clock_anomalies_extend_the_deadline(tmp_path, clock, direction):
    base = tmp_path / 'index.db'
    record = write_diagnostic(base, now=clock.wall, age_days=1, clock_sample=clock.sample())
    original = record.replacement['deadline']
    if direction == 'forward-running':
        clock.wall += 20 * 86400
        clock.monotonic += 1
    else:
        clock.wall -= 3600
        if direction == 'backward-restart':
            clock.restart()
    before = record.path.read_bytes()
    assert plan_prune(tmp_path, now=clock.wall) == []
    assert record.path.read_bytes() == before, 'preview cannot write clock observations'
    outcomes = list(diagnostics.maintain(base))
    assert any('clock anomaly' in outcome.reason for outcome in outcomes)
    updated = diagnostics.record_for_primary(base, record.primary)
    assert updated.clock_extended
    assert updated.replacement['deadline'] == max(original, clock.wall + 7 * 86400)
    clock.restart(wall=updated.replacement['deadline'])
    assert _cleanup(tmp_path)['deleted'] == 1


@pytest.mark.parametrize('after_members', [1, 3])
def test_process_death_during_quarantine_resumes_without_touching_reused_source(tmp_path, after_members):
    base = tmp_path / 'index.db'
    source = pointer.generation_path(base, 1)
    for suffix, data in [('', b'original'), ('-wal', b'original-wal'), ('-shm', b'original-shm')]:
        Path(str(source) + suffix).write_bytes(data)
    code = '''
import os, sys
from pathlib import Path
from daecore.storage.index.generations import candidates, lease
from daecore.testing import crashpoints
count = 0
def die(name):
    global count
    if name == 'index-diagnostic-member-moved':
        count += 1
        if count == int(sys.argv[2]):
            os._exit(97)
crashpoints.crashpoint = die
with lease.generation_lease(Path(sys.argv[1])):
    candidates.adopt_or_begin_generation(Path(sys.argv[1]), adopt_probe=lambda _path: False)
'''
    result = subprocess.run([sys.executable, '-c', code, str(base), str(after_members)],
                            capture_output=True, timeout=30)
    assert result.returncode == 97, result.stderr
    [record] = list(diagnostics.records(base))
    assert record.value['state'] == 'moving'
    if after_members == 3:
        source.write_bytes(b'new source at reused name')
    else:
        # A changed serving pointer must not let ordinary numeric retirement
        # destroy the still-unmoved half of this diagnostic family.
        current = pointer.generation_path(base, 3)
        current.write_bytes(b'new serving descriptor')
        pointer.pointer_path(base).write_text(json.dumps({
            'schema': pointer._POINTER_SCHEMA, 'generation': 3,
            'filename': current.name, 'created_at': time.time(),
        }), encoding='utf-8')
        with lease.generation_lease(base):
            retention.prune_generations(base, keep=1)
        assert source.read_bytes() == b'original'
        assert Path(str(source) + '-shm').read_bytes() == b'original-shm'
    with lease.generation_lease(base):
        assert list(diagnostics.maintain(base)) == []
    complete = diagnostics.record_for_primary(base, record.primary)
    assert complete.value['state'] == 'retained' and complete.replacement is None
    assert complete.primary.read_bytes() == b'original'
    assert Path(str(complete.primary) + '-wal').read_bytes() == b'original-wal'
    assert Path(str(complete.primary) + '-shm').read_bytes() == b'original-shm'
    if after_members == 3:
        assert source.read_bytes() == b'new source at reused name'
    else:
        assert not source.exists()


def test_failed_move_keeps_the_source_and_adoption_resumes_before_reuse(tmp_path, monkeypatch):
    from daecore import file_replace

    base = tmp_path / 'index.db'
    source = pointer.generation_path(base, 1)
    source.write_bytes(b'failed source')

    def refused(_source, _destination):
        raise PermissionError('held diagnostic rename')

    with monkeypatch.context() as fault:
        fault.setattr(file_replace, 'durable_replace', refused)
        with pytest.raises(PermissionError, match='held diagnostic rename'):
            diagnostics.quarantine(base, source, reason='rejected')
    assert source.read_bytes() == b'failed source'
    [record] = list(diagnostics.records(base))
    assert record.value['state'] == 'moving'
    # The real adoption entry point must settle the journal before it probes
    # or overwrites this next-generation pathname.
    result = candidates.adopt_or_begin_generation(base, adopt_probe=lambda _path: pytest.fail('old source was probed'))
    assert not result.adopted and result.target == source
    assert record.primary.read_bytes() == b'failed source'
    assert diagnostics.record_for_primary(base, record.primary).value['state'] == 'retained'


def test_failed_sidecar_removal_retains_primary_and_other_families_progress(tmp_path, monkeypatch):
    base = tmp_path / 'index.db'
    blocked = write_diagnostic(base, sidecars={'-wal': 'held journal'})
    independent = write_diagnostic(base, 'independent')
    wal = Path(str(blocked.primary) + '-wal')
    unlink = Path.unlink

    def held(path, *args, **kwargs):
        if path == wal:
            raise PermissionError('sidecar held')
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'unlink', held)
        report = _cleanup(tmp_path)
    assert report['errors'] and not independent.primary.exists()
    assert blocked.primary.exists() and wal.exists()
    assert diagnostics.record_for_primary(base, blocked.primary).value['state'] == 'retained'
    retried = _cleanup(tmp_path)
    assert retried['deleted'] == 2 and not retried['errors']
    assert diagnostics.record_for_primary(base, blocked.primary).value['state'] == 'removed'


@pytest.mark.parametrize('fault', ['unsupported', 'malformed', 'changed-member', 'unexpected-sidecar', 'unknown-shm'])
def test_uncertain_ownership_preserves_family_but_not_unrelated_cleanup(tmp_path, fault):
    base = tmp_path / 'index.db'
    protected = write_diagnostic(base)
    independent = write_diagnostic(base, 'independent')
    if fault == 'unsupported':
        value = {**protected.value, 'schema': diagnostics.SCHEMA + 1}
        protected.path.write_text(json.dumps(value), encoding='utf-8')
    elif fault == 'malformed':
        protected.path.write_bytes(b'{')
    elif fault == 'changed-member':
        protected.primary.write_bytes(b'unknown changed bytes')
    elif fault == 'unknown-shm':
        Path(str(protected.primary) + '-shm').write_bytes(bytes(32768))
    else:
        Path(str(protected.primary) + '-wal').write_bytes(b'unknown journal')
    report = _cleanup(tmp_path)
    assert protected.primary.exists() and not independent.primary.exists()
    assert report['retained'] > 0


def test_a_quarantine_log_that_grows_during_inspection_is_preserved(tmp_path, monkeypatch):
    from daecore.operation_files.results import WorkError

    record = write_diagnostic(tmp_path / 'index.db')
    wal = Path(str(record.primary) + '-wal')
    wal.touch()
    lstat = Path.lstat

    def stat_then_append(path):
        value = lstat(path)
        if path == wal and value.st_size == 0:
            wal.write_bytes(b'new log data')
        return value

    monkeypatch.setattr(Path, 'lstat', stat_then_append)
    with pytest.raises(WorkError, match='changed'):
        diagnostics.eligible_members(record)
    assert record.primary.exists() and wal.read_bytes() == b'new log data'


def test_old_read_only_sqlite_companions_retire_with_the_verified_family(tmp_path):
    import sqlite3

    base = tmp_path / 'index.db'
    record = write_diagnostic(base)
    sample = tmp_path / 'sample.db'
    with closing(sqlite3.connect(sample)) as conn:
        conn.execute('PRAGMA journal_mode=WAL')
        conn.execute('CREATE TABLE probe (value INTEGER)')
        conn.commit()
    with closing(sqlite3.connect(sample.as_uri() + '?mode=ro', uri=True)) as reader:
        reader.execute('SELECT * FROM probe').fetchall()
        for suffix in ('-wal', '-shm'):
            Path(str(record.primary) + suffix).write_bytes(Path(str(sample) + suffix).read_bytes())
    assert _cleanup(tmp_path)['deleted'] == 3
    assert diagnostics.record_for_primary(base, record.primary).value['state'] == 'removed'


def test_another_versions_enrollment_is_replaced_and_retention_restarts(tmp_path):
    base = tmp_path / 'index.db'
    record = write_diagnostic(base)
    enrollment = diagnostics.record_directory(base) / 'enrollment.json'
    value = json.loads(enrollment.read_text(encoding='utf-8'))
    enrollment.write_text(json.dumps({**value, 'schema': diagnostics.SCHEMA + 1}), encoding='utf-8')

    _cleanup(tmp_path)

    replaced = json.loads(enrollment.read_text(encoding='utf-8'))
    assert replaced['schema'] == diagnostics.SCHEMA
    assert replaced['minimum_until'] >= value['minimum_until']
    assert record.primary.exists()


def test_action_page_never_splits_a_diagnostic_family(tmp_path, monkeypatch):
    import daecore.storage.janitor._artifacts as artifacts

    record = write_diagnostic(tmp_path / 'index.db', sidecars={'-wal': 'journal', '-shm': 'shared memory'})
    monkeypatch.setattr(artifacts, '_MAX_PRUNE_FAMILIES', 1)
    report = _cleanup(tmp_path)
    assert report['deleted'] == 3 and not report['errors'], report
    assert diagnostics.record_for_primary(record.base, record.primary).value['state'] == 'removed'


def test_diagnostic_expiry_waits_for_actual_reader_and_preserves_snapshot(tmp_path, clock):
    from daecore.storage.index.payloads import verify_payloads
    from daecore.storage.index.shared_generations import collect_shared_storage
    from tests.storage.test_search_atoms import _put

    base = tmp_path / 'index.db'
    candidate = pointer.generation_path(base, 1)
    _candidate(candidate)
    with closing(connections.open_db(candidate, encryption_key=KEY)) as conn:
        _put(conn, 'docs/kept.md', 'snapshot content', vector=(1., 0., 0.))
        conn.commit()
        conn.execute('PRAGMA journal_mode=DELETE')
    snapshot = tmp_path / 'independent-snapshot.db'
    connections.snapshot_index_copy(candidate, snapshot)
    with lease.generation_lease(base):
        diagnostics.quarantine(base, candidate, reason='rejected')
    [record] = list(diagnostics.records(base))
    _candidate(candidate)
    publication.commit_generation(base, candidate, encryption_key=KEY)
    clock.restart(wall=clock.wall + 8 * 86400)
    with closing(connections.open_db_readonly(record.primary, encryption_key=KEY, allow_wal=True)) as reader:
        # DELETE journaling keeps this fixture focused on the actual reader
        # lease, without new coordination files changing diagnostic ownership.
        report = _cleanup(tmp_path)
        assert report['deleted'] == 0 and report['deferred'] >= 1, report
        assert reader.execute('SELECT count(*) FROM chunks').fetchone()[0] == 1
        verify_payloads(reader)
    assert _cleanup(tmp_path)['deleted'] == 1
    # Catalog maintenance also preserves the snapshot's independent root.
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        list(collect_shared_storage(base))
    with closing(connections.open_db_readonly(snapshot, encryption_key=KEY)) as reader:
        assert reader.execute('SELECT count(*) FROM chunks').fetchone()[0] == 1
        verify_payloads(reader)


def test_failed_replacement_receipt_does_not_falsely_fail_published_generation(tmp_path, clock, monkeypatch):
    base = tmp_path / 'index.db'
    record = _rejected(base)
    candidate = _candidate(pointer.generation_path(base, 1))

    def refused(*args, **kwargs):
        raise OSError('receipt publication refused')

    with monkeypatch.context() as fault:
        fault.setattr(_atomic_file, 'publish_bytes', refused)
        published = publication.commit_generation(base, candidate, encryption_key=KEY)
    assert published.path == candidate and pointer.read_pointer(base).path == candidate
    assert diagnostics.record_for_primary(base, record.primary).replacement is None
    clock.restart(wall=clock.wall + 31 * 86400)
    assert _cleanup(tmp_path)['deleted'] == 0


def test_completion_receipt_retries_without_redeleting_or_losing_original_reason(tmp_path, monkeypatch):
    base = tmp_path / 'index.db'
    record = write_diagnostic(base)
    publish = _atomic_file.publish_bytes

    def refused(path, data, **kwargs):
        if path == record.path and json.loads(data)['state'] == 'removed':
            raise OSError('completion write refused')
        return publish(path, data, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(_atomic_file, 'publish_bytes', refused)
        report = _cleanup(tmp_path)
    assert report['deleted'] == 1 and report['retained'] == 1
    assert not record.primary.exists() and diagnostics.record_for_primary(base, record.primary).value['state'] == 'retained'
    with lease.generation_lease(base):
        assert list(diagnostics.maintain(base)) == []
    completed = diagnostics.record_for_primary(base, record.primary)
    assert completed.value['state'] == 'removed' and completed.value['reason'] == record.value['reason']
    assert _cleanup(tmp_path)['deleted'] == 0


def test_diagnostic_disclosure_is_read_only_and_reports_missing_proof_and_extended_retention(tmp_path, clock):
    from daecore.artifact_observation import ObservationBudget

    base = tmp_path / 'index.db'
    missing = write_diagnostic(base, now=clock.wall, replacement=False)
    extended = write_diagnostic(base, now=clock.wall, age_days=1, clock_extended=True)
    before = {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()}
    observed = {item.path: item for item in artifacts.observe_generation_artifacts(base, ObservationBudget())}
    assert observed[str(missing.primary)].blockers
    assert 'Complete a verified index rebuild' in observed[str(missing.primary)].next_action
    assert 'protection for a detected clock anomaly' in observed[str(extended.primary)].retention_reason
    assert observed[str(extended.primary)].eligible_after
    assert not observed[str(extended.primary)].blockers
    assert str(diagnostics.record_directory(base)) not in observed
    assert {path: path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()} == before


def test_blocked_diagnostic_page_cannot_starve_a_later_family(tmp_path, monkeypatch):
    import daecore.storage.janitor._artifacts as artifacts

    base = tmp_path / 'index.db'
    blocked, later = sorted([write_diagnostic(base), write_diagnostic(base)], key=lambda item: item.primary.name)
    monkeypatch.setattr(artifacts, '_MAX_PRUNE_FAMILIES', 1)
    unlink = Path.unlink

    def held(path, *args, **kwargs):
        if path == blocked.primary:
            raise PermissionError('blocked first family')
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, 'unlink', held)
        first = _cleanup(tmp_path)
        assert first['errors'] and blocked.primary.exists() and later.primary.exists()
        second = _cleanup(tmp_path)
        assert not second['errors'] and second['deleted'] == 1
        assert blocked.primary.exists() and not later.primary.exists()
    assert _cleanup(tmp_path)['deleted'] == 1


def test_candidate_reuse_respects_the_same_actual_reader_boundary(tmp_path, clock):
    base = tmp_path / 'index.db'
    candidate = _candidate(pointer.generation_path(base, 1))
    with closing(connections.open_db_readonly(candidate, encryption_key=KEY)) as reader:
        with lease.generation_lease(base), pytest.raises(RuntimeError, match='reader'):
            candidates.begin_generation(base)
        assert candidate.exists()
        assert reader.execute('PRAGMA quick_check').fetchone()[0] == 'ok'
    with lease.generation_lease(base):
        assert candidates.begin_generation(base) == candidate
    assert not candidate.exists()


def test_numeric_family_removal_refuses_a_linked_publication_directory(tmp_path):
    import os

    physical = tmp_path / 'physical'
    physical.mkdir()
    target = physical / 'index.db.gen-0001'
    target.write_bytes(b'do not remove through alias')
    alias = tmp_path / 'alias'
    if os.name == 'nt':
        subprocess.run(['cmd', '/d', '/c', 'mklink', '/J', str(alias), str(physical)],
                       check=True, capture_output=True)
    else:
        alias.symlink_to(physical, target_is_directory=True)
    outcomes = list(retention.remove_generation_family(alias / 'index.db', alias / target.name))
    assert any(result.status == 'failed' for result in outcomes)
    assert target.read_bytes() == b'do not remove through alias'
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import BACKGROUND_ENTRYPOINT_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    with operation_scope(BACKGROUND_ENTRYPOINT_OPERATION_TYPES['artifact-prune'], initiator=Initiator.SCHEDULER):
        outcomes = list(retention.collect_generation_artifacts(alias / 'index.db'))
    assert any(result.status == 'failed' for result in outcomes)
    assert list(physical.iterdir()) == [target], 'scheduled cleanup must not create a control file through the alias'
