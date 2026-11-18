"""Installed verification trusts machine-readable state, not exit zero."""
import json
import time
from types import SimpleNamespace

import psutil
import pytest
from installation_verifier import (
    checkpoint_restore,
    daemon_lifecycle,
    lifecycle,
    measurements,
    memory_readback,
    runner,
    sandbox,
)

from tests._helpers.status import status_snapshot


@pytest.mark.parametrize('crash_at', [None, 'restore-meta-replaced'])
@pytest.mark.parametrize('defect', [None, 'running-process', 'open-port'])
def test_restore_waits_for_owned_daemon_exit_before_approving_a_plan(tmp_path, monkeypatch, crash_at, defect):
    events = []
    box = SimpleNamespace(port=49200)
    monkeypatch.setattr(sandbox, 'owned_daemon_health', lambda _box: {'pid': 123})
    monkeypatch.setattr(sandbox, 'port_in_use', lambda _port: defect == 'open-port')
    ticks = iter((0.0, 100.0))
    monkeypatch.setattr(time, 'monotonic', lambda: next(ticks))

    class Process:
        def wait(self, *, timeout):
            assert timeout == 75
            if defect == 'running-process':
                raise psutil.TimeoutExpired(timeout, pid=123)
            events.append('exited')

    monkeypatch.setattr(psutil, 'Process', lambda pid: Process())

    def run(*args, **kwargs):
        assert events == ['exited'], 'restore planning raced the previous daemon'
        assert args == ('memory', 'restore', str(tmp_path / 'checkpoint'), '--yes')
        assert kwargs['crash_at'] == crash_at
        assert kwargs['accept'] == ((97,) if crash_at else (0,))
        events.append('restore')
        return runner.Outcome(args, 97 if crash_at else 0, '', '', 1, kwargs['accept'])

    drive = SimpleNamespace(box=box, run=run)
    if defect:
        with pytest.raises(RuntimeError, match='idle'):
            checkpoint_restore.restore_checkpoint(drive, tmp_path / 'checkpoint', crash_at=crash_at)
        assert 'restore' not in events
    else:
        assert checkpoint_restore.restore_checkpoint(drive, tmp_path / 'checkpoint', crash_at=crash_at).accepted
        assert events == ['exited', 'restore']


def _published_status():
    snapshot = status_snapshot()
    snapshot.inventory['corpus']['data']['chunks'] = 2
    return {'schema_version': snapshot.schema_version, 'ok': True, **snapshot.as_dict()}


@pytest.mark.parametrize('predecessor', [False, True], ids=['candidate', 'predecessor'])
@pytest.mark.parametrize('defect', [None, 'empty', 'boolean', 'missing', 'retained',
                                  'unavailable', 'error', 'generation', 'schema', 'old-schema', 'failed'])
def test_only_a_positive_current_status_count_proves_publication(defect, predecessor):
    """The release under test must report this release's status schema; an update's predecessor
    reports its own older one, and its count is read on the fields' shape alone."""
    payload = _published_status()
    corpus = payload['inventory']['corpus']
    if defect in ('empty', 'boolean'):
        corpus['data']['chunks'] = 0 if defect == 'empty' else True
    elif defect == 'missing':
        corpus['data'] = None
    elif defect in ('retained', 'unavailable'):
        corpus['state'] = defect
    elif defect == 'error':
        corpus['error'] = 'unreadable'
    elif defect == 'generation':
        corpus['data']['generation'] = None
    elif defect == 'schema':
        payload['schema_version'] += 1
    elif defect == 'old-schema':
        payload['schema_version'] -= 2
    elif defect == 'failed':
        payload['ok'] = False
    outcome = runner.Outcome(('daecore', 'status', '--json'), 0, json.dumps(payload), '', 3.0)
    readable = defect is None or (predecessor and defect in ('schema', 'old-schema'))
    assert memory_readback.published_index_chunks(outcome, predecessor=predecessor) == (2 if readable else None)


def test_only_the_exact_update_provenance_refusal_allows_later_claims(
    verify_installation,
) -> None:
    class Drive:
        def __init__(self, outcome):
            self.outcome = outcome
            self.retained = []
            self.rows = []

        def run(self, *args, **kwargs):
            assert args == ('update',)
            assert kwargs == {'timeout': 600, 'accept': (2,)}
            return self.outcome

        def retain_for_diagnosis(self, outcome):
            self.retained.append(outcome)

        def record(self, name, **fields):
            self.rows.append((name, fields))

    def outcome(returncode, output):
        return runner.Outcome(
            ('daecore', 'update'), returncode, output, '', 3.0, accept=(2,),
        )

    exact = Drive(outcome(
        2,
        'this runtime was installed from file:///candidate.whl, not from a '
        'package index; pass --source <local-tree>',
    ))
    assert lifecycle._exercise_update_provenance(exact) is True
    assert exact.retained == []

    recorded = Drive(outcome(2, 'this runtime came from an exact artifact; '
                              'pass --source <local-tree> to choose an update source'))
    assert lifecycle._exercise_update_provenance(recorded) is True
    assert recorded.retained == []

    unrelated_usage = Drive(outcome(2, 'invalid option; see --source in help'))
    assert lifecycle._exercise_update_provenance(unrelated_usage) is False
    assert unrelated_usage.retained == [unrelated_usage.outcome]

    malformed = Drive(outcome(1, 'update failed after starting'))
    assert lifecycle._exercise_update_provenance(malformed) is False
    assert malformed.retained == [malformed.outcome]


@pytest.mark.parametrize('defect', [None, 'wrong-mapping', 'unavailable', 'no-memory', 'missing-package-mapping'])
def test_relevance_proof_requires_the_installed_mapping_and_a_delivered_result(defect):
    records = {}
    expected = 'a' * 64

    class Drive:
        def active_runtime_python(self):
            return 'installed-python'

        def probe_python(self, script, **kwargs):
            assert kwargs['python'] == 'installed-python'
            payload = {} if defect == 'missing-package-mapping' else {'calibration_id': expected, 'runtime_sha256': 'b' * 64}
            return runner.Outcome(('probe',), 0, json.dumps(payload), '', 1.0)

        def run(self, *args, **kwargs):
            assert args == ('search', 'marker', '--type', 'memory', '--json')
            payload = {'ok': True, 'items': [] if defect == 'no-memory' else [{'channel': 'memory', 'excerpt': 'marker'}],
                       'selection': {'status': 'calibration_unavailable' if defect == 'unavailable' else 'low_confidence_best_available',
                                     'calibration_id': 'c' * 64 if defect == 'wrong-mapping' else expected}}
            return runner.Outcome(args, 0, json.dumps(payload), '', 1.0)

        def record(self, name, **fields):
            records[name] = fields

        def retain_for_diagnosis(self, outcome):
            pass

    assert memory_readback.record_relevance_mapping(Drive(), mode='metal', token='marker', deadline_sec=0) is (defect is None)
    assert records['qualified_relevance_mapping']['status'] == ('passed' if defect is None else 'failed')


def test_the_sync_check_reads_the_policy_from_the_sources_report(verify_installation) -> None:
    class Drive:
        def __init__(self, report):
            self.report = report
            self.commands = []
            self.retained = []
            self.rows = []

        def run(self, *args, **_kwargs):
            self.commands.append(args)
            return runner.Outcome(('daecore', *args), 0, self.report if args == ('sources',) else '', '', 1.0)

        def retain_for_diagnosis(self, outcome):
            self.retained.append(outcome)

        def record(self, name, **fields):
            self.rows.append((name, fields['status']))

        def step(self, *_args, **_kwargs):
            pass

    rendered = Drive('automatic sync on · 1 workspace · 0 agent memory sources')
    lifecycle._exercise_sync(rendered)
    assert rendered.commands == [('sources',), ('sync',)]
    assert rendered.rows == [('sync_status', verify_installation.STATUS_PASSED)]
    assert rendered.retained == []

    empty = Drive('')
    lifecycle._exercise_sync(empty)
    assert empty.rows == [('sync_status', verify_installation.STATUS_FAILED)]
    assert len(empty.retained) == 1


@pytest.mark.parametrize('platform', ['win32', 'darwin'])
def test_release_key_storage_requires_a_readable_strong_backend(
    tmp_path,
    verify_installation,
    monkeypatch,
    platform,
) -> None:
    from daecore.security.key_material import ProviderId

    monkeypatch.setattr(lifecycle, 'sys', SimpleNamespace(platform=platform))
    home = tmp_path / 'home'
    if lifecycle.sys.platform == 'win32':
        sealed = home / '.keystore' / 'windows-dpapi.sealed'
        sealed.parent.mkdir(parents=True)
        sealed.write_bytes(b'sealed-not-key-bytes')

    class Drive:
        box = SimpleNamespace(home=home)

        def __init__(self, backend):
            self.backend = backend
            self.rows = []
            self.retained = []

        def probe_key_storage(self):
            return (
                runner.Outcome(('python', '-c'), 0, '{}', '', 1.0),
                {'backend': self.backend, 'key_present': True},
            )

        def retain_for_diagnosis(self, outcome):
            self.retained.append(outcome)

        def record(self, name, **fields):
            self.rows.append((name, fields))

    strong = Drive(
        ProviderId.WINDOWS_DPAPI.value
        if lifecycle.sys.platform == 'win32'
        else ProviderId.OS_KEYCHAIN.value
    )
    weak = Drive(ProviderId.MACHINE_DERIVED.value)

    assert lifecycle._exercise_platform_key_storage(strong) is True
    assert lifecycle._exercise_platform_key_storage(weak) is False
    assert dict(strong.rows)['platform_key_storage']['status'] == 'passed'
    assert dict(weak.rows)['platform_key_storage']['status'] == 'failed'
    assert len(weak.retained) == 1


def test_lifecycle_runs_one_full_doctor_before_intake_and_one_after_daemon_readiness(
    tmp_path, monkeypatch, verify_installation,
) -> None:
    events = []
    workspace = tmp_path / 'workspace'
    workspace.mkdir()

    class Receipt:
        payload = {'measurements': [], 'open_claims': []}

        def environment_policy(self, **_fields):
            return None

        def open_claim(self, **fields):
            self.payload['open_claims'].append(fields)

    class Drive:
        box = SimpleNamespace(
            workspace=workspace,
            root=tmp_path,
            home=tmp_path / 'home',
            port=61999,
        )
        receipt = Receipt()

        def run(self, *args, **_kwargs):
            events.append(('run', args))
            if args == ('update',):
                return runner.Outcome(
                    args,
                    2,
                    'this runtime was installed from file:///candidate.whl, '
                    'not from a package index; pass --source <local-tree>',
                    '',
                    1.0,
                    accept=(2,),
                )
            if args == ('status', '--json'):
                return runner.Outcome(args, 0, json.dumps(_published_status()), '', 1.0)
            if args == ('search', 'zarvintel', '--type', 'memory', '--json'):
                return runner.Outcome(args, 0, json.dumps({'ok': True, 'items': [
                    {'channel': 'memory', 'excerpt': 'zarvintel'},
                ]}), '', 1.0)
            return runner.Outcome(args, 0, 'zarvintel', '', 1.0)

        def step(self, name, *_args, **_kwargs):
            events.append(('step', name))

        def record(self, *_args, **_kwargs):
            return None

        def assert_names(self, *_args, **_kwargs):
            return None

        def retain_for_diagnosis(self, _outcome):
            return None

        def store_provisioned(self):
            return True

    monkeypatch.setattr(
        checkpoint_restore, 'exercise_checkpoint_restore', lambda _drive: events.append(('custody',)) or True,
    )

    def daemon_exercise(_drive, _args, *, index_published):
        events.append(('daemon_lifecycle', index_published))
        return True, True

    monkeypatch.setattr(
        daemon_lifecycle, 'exercise_daemon_lifecycle', daemon_exercise,
    )
    monkeypatch.setattr(
        lifecycle, '_exercise_sync',
        lambda _drive: events.append(('sync',)),
    )
    monkeypatch.setattr(
        lifecycle, '_exercise_forget',
        lambda _drive: events.append(('forget',)),
    )
    monkeypatch.setattr(
        verify_installation.runner, 'free_memory_mb', lambda: 7000.0,
    )
    monkeypatch.setattr(
        verify_installation.runner, 'directory_bytes', lambda _root: 0,
    )

    assert lifecycle.exercise_lifecycle(
        Drive(), SimpleNamespace(repeats=1),
    ) is True

    # Profile transitions seal a checkpoint and therefore require the key
    # custody that normal first-run setup establishes.
    bootstrap = events.index(('run', ('setup', '--yes', '--host', 'codex')))
    transition = events.index(('run', ('setup', '--accelerator', 'cpu')))
    assert bootstrap < transition

    # The lifecycle lane learns whether an index was published so it can
    # decide what the cold recall may bank.
    daemon_index = events.index(('daemon_lifecycle', True))
    doctor_runs = [
        index for index, event in enumerate(events)
        if event[0] == 'run' and event[1][:1] == ('doctor',)
    ]
    assert len(doctor_runs) == 2
    intake_index = events.index(('run', ('add', '--yes')))
    assert doctor_runs[0] < intake_index < daemon_index < doctor_runs[1]
    assert intake_index < events.index(('custody',)) < daemon_index
    assert [event[1] for event in events if event[0] == 'step' and event[1].startswith('doctor')] == [
        'doctor_before_intake', 'doctor_provisioned',
    ]


def test_an_unchanged_tree_is_measured_as_a_cache_aware_rebuild(
    verify_installation,
) -> None:
    measured = []

    class Receipt:
        payload = {'measurements': [], 'open_claims': []}

        def open_claim(self, **fields):
            self.payload['open_claims'].append(fields)

    class Drive:
        receipt = Receipt()

        def measure(self, name, **_kwargs):
            measured.append(name)
            self.receipt.payload['measurements'].append({'name': name})

        def measure_outcome(self, name, *_args, **_kwargs):
            measured.append(name)
            self.receipt.payload['measurements'].append({'name': name})

        def run(self, *args):
            return runner.Outcome(tuple(args), 0, 'zarvintel', '', 1.0)

        def assert_names(self, *_args, **_kwargs):
            return SimpleNamespace(status='passed')

        def record(self, *_args, **_kwargs):
            return None

    measurements.measure_envelope(
        Drive(),
        SimpleNamespace(
            repeats=1,
            measurement_obligations=(
                'status_warm',
                'memory_write_ack',
                'version_probe',
                'recall_first',
                'recall_warm',
                'refresh_warm_rebuild',
            ),
        ),
        index_published=True,
    )

    assert 'refresh_warm_rebuild' in measured
    assert 'refresh_noop' not in measured
    assert 'delta_refresh' not in measured
    assert 'recall_first' in measured
    opened = {row['name'] for row in Drive.receipt.payload['open_claims']}
    assert 'measurement:delta_refresh' not in opened


def test_memory_write_measurements_use_distinct_records(
    verify_installation,
) -> None:
    commands = []

    class Receipt:
        payload = {'measurements': [], 'open_claims': []}

        def open_claim(self, **fields):
            self.payload['open_claims'].append(fields)

    class Drive:
        receipt = Receipt()

        def measure(self, name, *, args, repeats, **_kwargs):
            if name == 'memory_write_ack':
                commands.extend(args(index) for index in range(repeats))
            self.receipt.payload['measurements'].append({'name': name})

        def run(self, *args):
            return runner.Outcome(tuple(args), 0, 'zarvintel', '', 1.0)

        def assert_names(self, *_args, **_kwargs):
            return SimpleNamespace(status='passed')

        def measure_outcome(self, name, *_args, **_kwargs):
            self.receipt.payload['measurements'].append({'name': name})

        def record(self, *_args, **_kwargs):
            return None

    obligations = (
        'status_warm', 'memory_write_ack', 'version_probe', 'recall_first',
        'recall_warm', 'refresh_warm_rebuild',
    )
    measurements.measure_envelope(
        Drive(),
        SimpleNamespace(repeats=3, measurement_obligations=obligations),
        index_published=True,
    )

    assert len(commands) == 3
    assert len(set(commands)) == 3
