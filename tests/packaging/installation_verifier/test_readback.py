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
    profiles,
    runner,
    sandbox,
)

import _daecore_entry as entry
from tests._helpers.status import status_snapshot
from tests._helpers.wheels import minimal_wheel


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


_RC_EXCLUSION = (
    '  ✗ New version not installed · 3.2s\n      Using CPython\n'
    '      error: No solution found when resolving dependencies\n'
    '      hint: Pre-releases are available for `daecore` in the requested range (e.g., 0.3.0rc1), '
    "but pre-releases weren't enabled (try: `--prerelease=allow`)"
)


def _first_memory_inspection(reference, content):
    return json.dumps({'ok': True, 'inspection': {
        'id': reference, 'record': {'id': reference, 'content': content},
    }})


@pytest.mark.parametrize(('version', 'exit_code', 'stderr', 'changed', 'passes'), [
    ('0.3.0rc1', 1, _RC_EXCLUSION, None, True),
    ('0.3.0rc1', 1, '  ✗ New version not installed · 3.2s — error reading the index', None, False),
    ('0.3.0rc1', 1, _RC_EXCLUSION.split('\n      hint:')[0], None, False),
    ('0.3.0rc1', 1, _RC_EXCLUSION.replace('0.3.0rc1', '0.3.0rc2'), None, False),
    ('0.3.0rc1', 1, 'setup failed before resolution', None, False),
    ('0.3.0rc1', 2, _RC_EXCLUSION, None, False),
    ('0.3.0rc1', 1, _RC_EXCLUSION, 'target', False),
    ('0.3.0rc1', 1, _RC_EXCLUSION, 'payload', False),
    ('0.3.0rc1', 1, _RC_EXCLUSION, 'memory', False),
    ('0.4.0rc2', 1, None, None, True),
    ('0.4.0rc2', 1, _RC_EXCLUSION, None, False),
    ('0.3.0', 0, 'Daecore is already up to date (v0.3.0)', None, True),
    ('0.3.0', 1, _RC_EXCLUSION, None, False),
], ids=['rc-excluded', 'broken-index', 'generic-no-solution', 'different-rc', 'setup-failed',
        'wrong-exit', 'target-moved', 'payload-replaced', 'memory-changed', 'second-rc-through-uv',
        'second-rc-rejects-first-rc-diagnostic', 'stable-current', 'stable-rejected'])
def test_isolated_update_requires_expected_selection_and_unchanged_state(
    tmp_path, monkeypatch, capsys, version, exit_code, stderr, changed, passes,
) -> None:
    wheel = minimal_wheel(tmp_path, 'daecore', version, files={
        'daecore/_handover.py': 'raise AssertionError("the prerelease was selected")',
    })
    runtime = tmp_path / 'active' / 'Scripts' / 'python.exe'
    other = tmp_path / 'other' / 'Scripts' / 'python.exe'
    for python in (runtime, other):
        payload = python.parent.parent / 'Lib' / 'site-packages' / 'daecore' / '__init__.py'
        payload.parent.mkdir(parents=True)
        payload.write_bytes(b'verified')
    reference = 'mem_test'

    class Drive:
        box = SimpleNamespace(root=tmp_path)
        rows = {}
        updated = False
        retained = []

        def run(self, *args, **kwargs):
            if args == ('update',):
                self.updated = True
                index = tmp_path / 'update-candidate-index'
                assert kwargs['environment'] == {
                    'UV_INDEX': f'verifier={index.as_uri()}', 'UV_INDEX_STRATEGY': 'first-index',
                    'UV_NO_CONFIG': '1',
                }
                assert list(index.iterdir()) == [index / 'daecore']
                assert list((index / 'daecore').glob('*.whl')) == [index / 'daecore' / wheel.name]
                if changed == 'payload':
                    payload = runtime.parent.parent / 'Lib' / 'site-packages' / 'daecore' / '__init__.py'
                    payload.write_bytes(b'replaced')
                if stderr is None:
                    for name, value in kwargs['environment'].items():
                        monkeypatch.setenv(name, value)
                    # PyPI stays out of a unit test; the candidate index alone answers for daecore.
                    empty = tmp_path / 'no-default-index'
                    empty.mkdir()
                    monkeypatch.setenv('UV_DEFAULT_INDEX', empty.as_uri())
                    monkeypatch.setenv('UV_CACHE_DIR', str(tmp_path / 'uv-cache'))
                    home = tmp_path / 'home'
                    home.mkdir()
                    code = entry.hand_over(home, list(args), 'update', {'kind': 'index', 'version': None})
                    captured = capsys.readouterr()
                    assert code == exit_code
                    return runner.Outcome(args, code, captured.out, captured.err, 3.0, accept=kwargs['accept'])
                return runner.Outcome(args, exit_code, '', stderr, 3.0, accept=kwargs['accept'])
            assert args == ('search', '--inspect', reference, '--json')
            content = 'Wrong body' if self.updated and changed == 'memory' else lifecycle._FIRST_MEMORY
            return runner.Outcome(args, 0, _first_memory_inspection(reference, content), '', 1.0)

        def active_runtime_python(self):
            return other if self.updated and changed == 'target' else runtime

        def retain_for_diagnosis(self, outcome):
            self.retained.append(outcome)

        def record(self, name, **fields):
            self.rows[name] = fields

    drive = Drive()
    assert lifecycle._exercise_isolated_update(drive, wheel, reference) is passes
    scenario = profiles.ISOLATED_UPDATE_SCENARIO
    assert scenario in profiles.resolve(profiles.RELEASE).scenarios
    assert drive.rows[scenario]['status'] == ('passed' if passes else 'failed')
    assert bool(drive.retained) is (not passes and changed not in {'target', 'payload'})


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


@pytest.mark.parametrize('update_verified', [True, False])
def test_lifecycle_runs_doctor_before_intake_and_after_daemon_readiness_when_update_passes(
    tmp_path, monkeypatch, verify_installation, update_verified,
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
    monkeypatch.setattr(lifecycle, '_exercise_isolated_update', lambda *_args: update_verified)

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
        Drive(), SimpleNamespace(repeats=1), candidate_wheel=tmp_path / 'candidate.whl',
    ) is (True if update_verified else None)

    # Profile transitions seal a checkpoint and therefore require the key
    # custody that normal first-run setup establishes.
    bootstrap = events.index(('run', ('setup', '--yes', '--host', 'codex')))
    transition = events.index(('run', ('setup', '--accelerator', 'cpu')))
    assert bootstrap < transition

    doctor_runs = [
        index for index, event in enumerate(events)
        if event[0] == 'run' and event[1][:1] == ('doctor',)
    ]
    if not update_verified:
        assert len(doctor_runs) == 1
        assert ('run', ('add', '--yes')) not in events
        assert ('daemon_lifecycle', True) not in events
        assert {'post_update_operations', 'index_build_and_recall'} <= {
            claim['name'] for claim in Drive.receipt.payload['open_claims']
        }
        return
    assert len(doctor_runs) == 2
    # The lifecycle lane learns whether an index was published so it can
    # decide what the cold recall may bank.
    daemon_index = events.index(('daemon_lifecycle', True))
    intake_index = events.index(('run', ('add', '--yes')))
    assert doctor_runs[0] < intake_index < daemon_index < doctor_runs[1]
    assert intake_index < events.index(('custody',)) < daemon_index
    assert [event[1] for event in events if event[0] == 'step' and event[1].startswith('doctor')] == [
        'doctor_before_intake', 'doctor_provisioned',
    ]


_MODEL_TEST, _STORAGE = 'models.inference.health', 'storage.integrity-signals.health'
_REFUSED = {'available': False, 'reason_code': 'model_probe_unavailable', 'evidence_digest': None, 'observed_at': None}


def _doctor_json(failed, *, persisted=True) -> str:
    """What Doctor prints with ``--json`` when only the ``failed`` checks failed."""
    from dataclasses import replace

    from daecore.doctor.contracts import DoctorVerdict, ScanCompleteness
    from tests._helpers.doctor import doctor_result

    healthy = [check for area in doctor_result().areas for check in area.checks]
    assert failed.keys() <= {check.check_id for check in healthy}
    checks = tuple(replace(check, verdict=DoctorVerdict.FAILED, **failed[check.check_id])
                   if check.check_id in failed else check for check in healthy)
    complete = all(check.available for check in checks)
    return json.dumps(doctor_result(
        checks=checks, evidence_persisted=persisted,
        completeness=ScanCompleteness.COMPLETE if complete else ScanCompleteness.PARTIAL).as_dict())


@pytest.mark.parametrize('failed, persisted, repeats', [
    pytest.param({_MODEL_TEST: _REFUSED}, True, True, id='refused-for-now'),
    pytest.param({_MODEL_TEST: _REFUSED, _STORAGE: {'reason_code': 'damaged'}}, True, False, id='something-else-failed-too'),
    pytest.param({_MODEL_TEST: {'reason_code': 'model_functional_probe_failed'}}, True, False, id='the-model-is-broken'),
    pytest.param({_MODEL_TEST: _REFUSED}, False, False, id='a-check-that-does-not-count'),
    pytest.param({}, True, False, id='no-check-says-why'),
])
def test_doctor_runs_once_more_only_when_a_model_test_was_refused_for_now(failed, persisted, repeats) -> None:
    from installation_verifier import doctor_readback

    calls = []

    class Drive:
        def run(self, *args, **_kwargs):
            calls.append(args)
            if len(calls) == 1:
                return runner.Outcome(args, 1, _doctor_json(failed, persisted=persisted), '', 1.0)
            return runner.Outcome(args, 0, _doctor_json({}), '', 1.0)

        def probe_python(self, script, **_kwargs):
            calls.append('wait')
            assert 'wait_until_models_run' in script
            return runner.Outcome(('python',), 0, '', '', 1.0)

    outcome, evidence = doctor_readback.doctor_when_models_can_run(Drive())
    doctor = ('doctor', '--json')
    assert calls == ([doctor, 'wait', doctor] if repeats else [doctor])
    assert outcome.accepted is repeats
    # The receipt keeps the refusal, so a run that had to wait never looks like one that did not.
    assert set(evidence) == ({'refused_for_now', 'model_wait'} if repeats else set())


def test_release_stops_when_the_runtime_and_memory_cannot_be_verified(
    verify_installation, monkeypatch, tmp_path,
) -> None:
    monkeypatch.setattr(lifecycle, 'exercise_lifecycle', lambda *_args, **_kwargs: None)
    claims = []
    receipt = SimpleNamespace(payload={}, open_claim=lambda **claim: claims.append(claim))
    drive = SimpleNamespace(receipt=receipt)
    args = SimpleNamespace(measurement_obligations=profiles.resolve(profiles.RELEASE).measurements)

    verify_installation._EXERCISES[profiles.RELEASE](
        drive, args, verify_installation._ExerciseResult(),
        tooling_root=tmp_path / 'tooling', candidate_wheel=tmp_path / 'candidate.whl',
    )

    assert [claim['name'] for claim in claims] == [
        *(f'measurement:{name}' for name in args.measurement_obligations), *profiles.FULL_REMOVAL_SCENARIOS,
    ]
    assert {claim['status'] for claim in claims} == {'not_run'}


@pytest.mark.parametrize('fault', [None, 'initialize', 'health', 'readiness', 'first', 'warm', 'no-index'])
def test_release_measures_search_only_while_a_ready_host_holds_the_daemon(tmp_path, monkeypatch, fault):
    from installation_verifier import daemon_readiness, relay_session
    from installation_verifier.receipt import Receipt

    box = SimpleNamespace(mcp_exe=tmp_path / 'daecore-mcp', workspace=tmp_path)
    receipt = Receipt(path=tmp_path / 'receipt.json', profile='release', run_id='measure',
                      started_at='2026-12-13T00:00:00Z', roles={})
    drive = runner.Runner(box, receipt)
    from installation_verifier import host_wiring

    configured = ('registered-python', 'mcp_relay.py')
    monkeypatch.setattr(host_wiring, 'host_mcp_command', lambda _: (configured, {'DAECORE_DAEMON_PORT': '61234'}))
    monkeypatch.setattr(drive, 'child_environment', lambda *, environment: {'DAECORE_HOME': 'sandbox', **environment})
    connected = ready = False
    writes, searches, launches = [], [], []

    def close():
        nonlocal connected
        connected = False

    def connect(server, environment, *, cwd, timeout):
        nonlocal connected
        assert server == configured and cwd == box.workspace
        assert environment == {'DAECORE_HOME': 'sandbox', 'DAECORE_DAEMON_PORT': '61234'}
        launches.append(server)
        if fault == 'initialize':
            return None
        connected = True
        return SimpleNamespace(answers=lambda **_: fault != 'health', close=close)

    def run(*args, **kwargs):
        nonlocal ready
        if args == ('status', '--json'):
            assert connected
            ready = fault != 'readiness'
            status = {'daemon': {'state': 'running', 'recall_ready': ready}}
            return runner.Outcome(args, 0, json.dumps(status), '', 500.0)
        if args[0] == 'remember':
            writes.append(args)
        if args[0] == 'search':
            assert args == ('search', runner.SEEDED_RECALL_QUERY)
            searches.append(args)
            if not connected or not ready:
                return runner.Outcome(args, 1, '', 'daemon draining', 15.0)
            if fault == 'first' and len(searches) == 1:
                return runner.Outcome(args, 0, 'no matching document', '', 15.0)
            if fault == 'warm' and len(searches) == 2:
                return runner.Outcome(args, 1, '', 'models warming', 15.0)
        return runner.Outcome(args, 0, 'zarvintel', '', 10.0)

    monkeypatch.setattr(relay_session, 'open_relay', connect)
    monkeypatch.setattr(drive, 'run', run)
    if fault == 'readiness':
        # Use the real readiness check with no time for a second status read.
        from functools import partial
        monkeypatch.setattr(daemon_readiness, 'wait_for_daemon_readiness',
                            partial(daemon_readiness.wait_for_daemon_readiness, timeout=0))
    args = SimpleNamespace(repeats=3, measurement_obligations=(
        'status_warm', 'memory_write_ack', 'version_probe', 'recall_first',
        'recall_warm', 'refresh_warm_rebuild',
    ))
    try:
        measurements.measure_envelope(drive, args, index_published=fault != 'no-index')
        verdict = receipt.finish(finished_at='2026-12-13T00:01:00Z')
    finally:
        receipt.close()
    assert not connected
    assert len(writes) == len(set(writes)) == 3
    rows = {row['name']: row for row in receipt.payload['measurements']}
    assert 'refresh_noop' not in rows and 'delta_refresh' not in rows
    opened = {row['name'] for row in receipt.payload['open_claims']}
    assert 'measurement:delta_refresh' not in opened
    if fault == 'no-index':
        assert not launches and not searches and 'refresh_warm_rebuild' not in rows
        assert 'measurement:recall_first' in opened
        return
    assert len(launches) == 1
    assert 'refresh_warm_rebuild' in rows
    if fault in ('initialize', 'health', 'readiness'):
        assert verdict == 'failed' and not searches
        assert {'measurement:recall_first', 'measurement:recall_warm'} <= opened
        assert 'recall_first' not in rows and 'recall_warm' not in rows
        return
    assert len(searches) == 4
    assert rows['recall_first']['raw'] == ([] if fault == 'first' else [10.0])
    assert rows['recall_warm']['extra']['attempted'] == 3
    assert rows['recall_warm']['raw'] == [10.0] * (2 if fault == 'warm' else 3)
    assert verdict == {'first': 'failed', 'warm': 'degraded', None: 'passed'}[fault]
