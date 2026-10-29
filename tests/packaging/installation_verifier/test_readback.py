"""Installed verification trusts machine-readable state, not exit zero."""
import json
from types import SimpleNamespace

import pytest
from installation_verifier import runner, scenarios

from tests._helpers.status import status_snapshot


def _published_status():
    snapshot = status_snapshot()
    snapshot.inventory['corpus']['data']['chunks'] = 2
    return {'schema_version': snapshot.schema_version, 'ok': True, **snapshot.as_dict()}


@pytest.mark.parametrize('defect', [None, 'empty', 'boolean', 'missing', 'retained',
                                  'unavailable', 'error', 'generation', 'schema', 'old-schema', 'failed'])
def test_only_a_positive_current_status_count_proves_publication(defect):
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
        payload['schema_version'] -= 1  # a predecessor's result is not read; rehearse from a current build
    elif defect == 'failed':
        payload['ok'] = False
    outcome = runner.Outcome(('daecore', 'status', '--json'), 0, json.dumps(payload), '', 3.0)
    assert scenarios.published_index_chunks(outcome) == (2 if defect is None else None)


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
    assert verify_installation._exercise_update_provenance(exact) is True
    assert exact.retained == []

    unrelated_usage = Drive(outcome(2, 'invalid option; see --source in help'))
    assert verify_installation._exercise_update_provenance(unrelated_usage) is False
    assert unrelated_usage.retained == [unrelated_usage.outcome]

    malformed = Drive(outcome(1, 'update failed after starting'))
    assert verify_installation._exercise_update_provenance(malformed) is False
    assert malformed.retained == [malformed.outcome]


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
    verify_installation._exercise_sync(rendered)
    assert rendered.commands == [('sources',), ('sync',)]
    assert rendered.rows == [('sync_status', verify_installation.STATUS_PASSED)]
    assert rendered.retained == []

    empty = Drive('')
    verify_installation._exercise_sync(empty)
    assert empty.rows == [('sync_status', verify_installation.STATUS_FAILED)]
    assert len(empty.retained) == 1


def test_release_key_storage_requires_a_readable_strong_backend(
    tmp_path,
    verify_installation,
) -> None:
    home = tmp_path / 'home'
    if verify_installation.sys.platform == 'win32':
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
        'windows-dpapi'
        if verify_installation.sys.platform == 'win32'
        else 'os_keychain'
    )
    weak = Drive('machine_derived')

    assert verify_installation._exercise_platform_key_storage(strong) is True
    assert verify_installation._exercise_platform_key_storage(weak) is False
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
        verify_installation, '_exercise_custody', lambda _drive: True,
    )

    def daemon_lifecycle(_drive, _args, *, index_published):
        events.append(('daemon_lifecycle', index_published))
        return True, True

    monkeypatch.setattr(
        verify_installation, '_exercise_daemon_lifecycle', daemon_lifecycle,
    )
    monkeypatch.setattr(
        verify_installation, '_exercise_sync',
        lambda _drive: events.append(('sync',)),
    )
    monkeypatch.setattr(
        verify_installation, '_exercise_forget',
        lambda _drive: events.append(('forget',)),
    )
    monkeypatch.setattr(
        verify_installation.runner, 'free_memory_mb', lambda: 7000.0,
    )
    monkeypatch.setattr(
        verify_installation.runner, 'directory_bytes', lambda _root: 0,
    )

    assert verify_installation._exercise_lifecycle(
        Drive(), SimpleNamespace(repeats=1),
    ) is True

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

    verify_installation._measure_envelope(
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
    verify_installation._measure_envelope(
        Drive(),
        SimpleNamespace(repeats=3, measurement_obligations=obligations),
        index_published=True,
    )

    assert len(commands) == 3
    assert len(set(commands)) == 3
