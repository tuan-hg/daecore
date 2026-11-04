"""The update profile's rollback rehearsal, driven by a scripted runner."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from installation_verifier import (
    daemon_readiness,
    payload_identity,
    runner,
    sandbox,
    update_drills,
    update_pipeline,
)
from installation_verifier.receipt import STATUS_FAILED, STATUS_PASSED
from test_update_pipelines import complete_pipeline

JOURNAL_IDS = [f'{index:032x}' for index in range(1, 5)]
REQUEST_SHA256 = 'e' * 64


def _outcome(stdout: str = '', returncode: int = 0, accept=(0,), stderr: str = '') -> runner.Outcome:
    return runner.Outcome(
        command=('daecore',), returncode=returncode, stdout=stdout, stderr=stderr,
        duration_ms=1.0, accept=accept,
    )


def _predecessor_state() -> dict:
    state = complete_pipeline()
    # The predecessor probe does not check vectors or place classifiers.
    state.update(valid_corpus_vectors=None, classifier_placements=None)
    return state


# Written by two writers on Windows: the first lines with CRLF, the rest LF.
CONFIG = b'schema_version = 2\r\n\r\n[daemon]\r\nkeep_running = true\r\n[workspace."ws-a"]\n'
# The isolated host runs the stable relay under the base interpreter.
HOST_CONFIG = (
    '[mcp_servers.daecore]\n'
    'command = "C:/Python312/python.exe"\n'
    'args = ["C:/home/relay/mcp_relay.py"]\n'
    'env = { DAECORE_DAEMON_PORT = "61234", DAECORE_SPAWN_TIMEOUT = "60" }\n'
)
HOST_COMMAND = ('C:/Python312/python.exe', 'C:/home/relay/mcp_relay.py')
HOST_ENV = {'DAECORE_DAEMON_PORT': '61234', 'DAECORE_SPAWN_TIMEOUT': '60'}
REMEDY = 'daecore relay: no daemon at 127.0.0.1:61234 and could not start one; run `daecore restart` and retry.'
# A relay that answers the host before its server has started names the remedy too.
ANSWERED_WITHOUT_TOOLS = (
    'daecore relay: Daecore is not answering at 127.0.0.1:61234 yet; its tools appear once it starts '
    '(run `daecore restart` if they do not).'
)
UPDATING = 'daecore relay: a daecore update is in progress; retry after it completes.'
SERVED = {
    'initialized': True, 'required_tools_present': True, 'first_call_started': 1,
    'first_call_completed': 1, 'first_call_ok': True, 'health_ok': True,
}
# The running predecessor holds every shared lock; the candidate takes none.
EXCLUDED = {
    'runtime_state': 'up', 'daemon_lock_taken': False,
    'predecessor_holds': {'update': True, 'lifecycle': True, 'host_config': True, 'telemetry': True},
    'candidate_took': {'update': False, 'lifecycle': False, 'host_config': False, 'telemetry': False},
}


class _Drive:
    """A runner whose update transaction restores the predecessor after each crash.

    By default the server a host request starts cannot recover an
    interrupted update, so the relay names ``daecore restart``, and the
    restart recovers; ``serve_recovers`` lets the server recover by itself,
    and ``answers_early`` lets the relay answer while that server still
    runs: it decides at once, or with ``acquires_late`` only once it takes
    the lock, and finishes against the configuration it reads when the
    drill next waits. With ``restore_late`` the relay reports an update in
    progress, naming no remedy, while the server a restore request starts
    takes the lock only after the drill's next looks and finishes during the
    request after them. ``host_changed_outcome`` is what such a server reaches
    with the configuration changed, where that differs from the restart.
    While the configuration differs from the bytes frozen at the crash,
    recovery decides rollback but cannot finish: it writes no result, the
    server refuses, and the restart exits 1. Once the exact bytes are back
    it restores the predecessor and later requests are served. The other
    attributes plant one defect each.
    """

    def __init__(self, tmp_path: Path, *, outcome: str = 'failed-restored') -> None:
        home = tmp_path / 'home'
        interpreter = ('Scripts', 'python.exe') if os.name == 'nt' else ('bin', 'python')
        self.predecessor = home.joinpath('runtime', 'daecore-predecessor', *interpreter)
        self.candidate = home.joinpath('runtime', 'daecore-candidate', *interpreter)
        for python in (self.predecessor, self.candidate):
            python.parent.mkdir(parents=True)
            python.touch()
        self.config = home / 'daecore.toml'
        self.config.write_bytes(CONFIG)
        profile = tmp_path / 'profile'
        (profile / 'codex').mkdir(parents=True)
        (profile / 'codex' / 'config.toml').write_text(HOST_CONFIG, encoding='utf-8')
        self.box = SimpleNamespace(home=home, root=tmp_path, port=61234, profile=profile)
        self.outcome = outcome
        self.changed_outcome = None
        self.host_changed_outcome = None
        self.serve_recovers = False
        self.answers_early = False
        self.acquires_late = False
        self.late = False
        self.restore_late = False
        self.pending = False
        self.recovering = False
        self.serve_while_changed = False
        self.serve_after_recovery = True
        self.relay_stderr_while_changed = self.relay_stderr_once_exact = REMEDY
        self.restart_decides = True
        self.restart_returncode = 0
        self.changed_restart_returncode = 1
        self.result_detail = 'RuntimeError: configuration changed during update; candidate cannot be certified'
        self.result_request_sha256 = REQUEST_SHA256
        self.result_id = None
        self.child_exit = 97
        self.decided = False
        self.journals = iter(JOURNAL_IDS)
        self.journal = None
        self.calls: list[tuple] = []
        self.servers: list[tuple] = []
        self.rows: list[tuple[str, dict]] = []

    def _journal(self, name: str) -> Path:
        return self.box.home / 'recovery' / 'updates' / self.journal / f'{name}.json'

    def _write(self, name: str, value: dict) -> None:
        self._journal(name).parent.mkdir(parents=True, exist_ok=True)
        self._journal(name).write_text(json.dumps(value), encoding='utf-8')

    def _recover(self, *, decide: bool = True, host: bool = False) -> bool:
        """One recovery of the interrupted update: whether it finished."""
        if self._journal('result').exists():
            return True
        status = self.outcome
        if self.config.read_bytes() != CONFIG:
            status = (self.host_changed_outcome or self.changed_outcome) if host else self.changed_outcome
            if status is None:
                if decide:
                    self._write('state', {'schema': 1, 'decision': 'rollback'})
                return False
        if status != 'committed':
            self._write('state', {'schema': 1, 'decision': 'rollback'})
        self._write('result', {
            'id': self.result_id or self.journal, 'request_sha256': self.result_request_sha256,
            'status': status, 'detail': self.result_detail, 'daemon_restarted': False,
        })
        return True

    def _finish_server(self) -> None:
        """A server the relay left running takes the lock, if it has not, and recovers to its end."""
        if self.late or self.recovering:
            self.late = self.recovering = False
            self._recover(host=True)

    def run(self, *args, **kwargs):
        if args[0] == 'restart':
            exact = self.config.read_bytes() == CONFIG
            self.calls.append(('restart', exact))
            if self.recovering:
                # The update lock belongs to the recovery still running.
                return _outcome(returncode=1, accept=kwargs.get('accept', (0,)))
            finished = self._recover(decide=self.restart_decides)
            returncode = (self.restart_returncode if finished else 1) if exact else self.changed_restart_returncode
            return _outcome(returncode=returncode, accept=kwargs.get('accept', (0,)))
        self.calls.append(args + ((('crash_at', kwargs['crash_at']),) if 'crash_at' in kwargs else ()))
        if args[0] == 'update':
            self.journal = next(self.journals)
            self._write('state', {'schema': 1, 'decision': 'forward'})
            self._write('request', {'id': self.journal, 'candidate': str(self.candidate.parent.parent)})
            (self.box.home / 'runtime-update.json').write_text(json.dumps({'id': self.journal}), encoding='utf-8')
            return _outcome(returncode=1, accept=kwargs.get('accept', (0,)))
        if args[:2] == ('search', 'promotaris'):
            return _outcome(json.dumps({
                'ok': True, 'items': [{'channel': 'memory', 'excerpt': 'promotaris'}],
            }))
        return _outcome()

    def probe_python(self, script, *, python=None, timeout=120.0):
        if 'psutil' in script:
            assert python == self.predecessor, 'the sandbox is read in the predecessor'
            assert repr(str(self.box.root)) in script, 'the wait watches this sandbox'
            self.calls.append(('await_quiet', self.config.read_bytes() == CONFIG))
            self._finish_server()
            return _outcome(json.dumps({'quiet': True, 'processes': []}))
        if 'update_in_progress' in script:
            assert python == self.predecessor, 'the lock is read in the predecessor'
            assert repr(str(self._journal('result').parent)) in script, "the wait reads this request's journal"
            self.calls.append(('await_recovery', self.config.read_bytes() == CONFIG))
            self._finish_server()
            reached = self._journal('result').exists()
            return _outcome(json.dumps({'reached': reached, 'ended': reached}))
        self.calls.append(('probe_python', python, 'acquire_exclusive' in script))
        if 'child-exit.json' in script:
            assert python == self.candidate, 'recovery reads the journal in the candidate'
            assert 'read_request' in script and 'read_state' in script, 'a journal recovery refuses must not read as proven'
            return _outcome(json.dumps({
                'id': self.journal, 'child_exit': self.child_exit, 'maintenance_active': True,
                'decided': self.decided, 'request_sha256': REQUEST_SHA256,
            }))
        assert repr(str(self.predecessor)) in script, 'the holder must run the predecessor'
        return _outcome(json.dumps(copy.deepcopy(EXCLUDED)))

    def probe_mcp(self, **kwargs):
        exact = self.config.read_bytes() == CONFIG
        self.calls.append(('probe_mcp', kwargs['first_call'], exact))
        self.servers.append((kwargs.get('server'), kwargs.get('server_env'), kwargs.get('spawn_timeout')))
        if self.recovering:
            return _outcome(returncode=1, stderr=UPDATING), {'initialized': False, 'first_call_started': 0}
        if self.restore_late and exact:
            if self.pending:
                self.pending = False
                self._recover(host=True)
            elif not self._journal('result').exists():
                self.pending = True
                return _outcome(returncode=1, stderr=UPDATING), {'initialized': False, 'first_call_started': 0}
        if self.answers_early and not self._journal('result').exists():
            if self.acquires_late and not exact:
                self.late = True
            else:
                self.recovering = True
                self._write('state', {'schema': 1, 'decision': 'rollback'})
            return _outcome(returncode=1, stderr=ANSWERED_WITHOUT_TOOLS), {
                'initialized': True, 'required_tools_present': False, 'first_call_started': 1,
            }
        recovered = self._journal('result').exists() or (self.serve_recovers and self._recover())
        if (recovered and self.serve_after_recovery) or (self.serve_while_changed and not exact):
            return _outcome('{}'), dict(SERVED)
        # The server refuses while the update is unrecovered.
        stderr = self.relay_stderr_once_exact if exact else self.relay_stderr_while_changed
        return _outcome(returncode=1, stderr=stderr), {'initialized': False, 'first_call_started': 0}

    def active_runtime_python(self):
        return self.predecessor

    def record(self, name, **fields):
        self.rows.append((name, fields))

    def retain_for_diagnosis(self, *_args, **_kwargs):
        return None


@pytest.fixture
def rehearsal(tmp_path, monkeypatch):
    drive = _Drive(tmp_path)
    payloads = {drive.predecessor: 'p' * 64, drive.candidate: 'c' * 64}
    manifests = {tmp_path / 'baseline.json': 'p' * 64, tmp_path / 'candidate.json': 'c' * 64}
    states = []

    def readback(_drive, *, python=None, verify_vectors=True, **_kwargs):
        assert verify_vectors is False
        states.append(python)
        return _outcome('{}'), _predecessor_state()

    monkeypatch.setattr(update_pipeline, 'update_pipeline_readback', readback)
    monkeypatch.setattr(payload_identity, 'installed_payload_identity', lambda python: payloads.get(python))
    monkeypatch.setattr(payload_identity, 'manifest_payload_identity', lambda manifest: manifests.get(manifest))
    monkeypatch.setattr(
        payload_identity, 'runtime_fingerprint_readback', lambda _drive, _python: (_outcome(), 'f' * 32),
    )
    monkeypatch.setattr(
        sandbox, 'wait_for_owned_daemon',
        lambda _box: {'pid': 4242, 'runtime_fingerprint': 'f' * 32},
    )
    monkeypatch.setattr(daemon_readiness, 'stable_relay_readback', lambda _drive, _python: (True, {}))
    return SimpleNamespace(drive=drive, states=states, tmp_path=tmp_path)


def _rehearse(rehearsal) -> dict | None:
    return update_drills.exercise_forced_rollbacks(
        rehearsal.drive, source=rehearsal.tmp_path / 'source',
        baseline_manifest=rehearsal.tmp_path / 'baseline.json',
        candidate_manifest=rehearsal.tmp_path / 'candidate.json',
        predecessor=rehearsal.drive.predecessor, before_state=_predecessor_state(),
    )


def test_every_switch_boundary_rolls_back_to_a_serving_unchanged_predecessor(rehearsal):
    drive = rehearsal.drive

    state = _rehearse(rehearsal)

    assert state == _predecessor_state()
    assert [name for name, _fields in drive.rows] == [
        'candidate_rollback_restores_predecessor:update-checkpoint-sealed',
        'predecessor_candidate_lock_exclusion',
        'candidate_rollback_restores_predecessor:update-projection-converged',
        'candidate_rollback_restores_predecessor:update-runtime-selected',
        'candidate_rollback_restores_predecessor:update-data-verified',
        'predecessor_memory_after_rollbacks',
    ]
    assert all(fields['status'] == STATUS_PASSED for _name, fields in drive.rows)
    crashes = [call for call in drive.calls if call[0] == 'update']
    assert [call[-1] for call in crashes] == [
        ('crash_at', boundary) for boundary in update_drills.ROLLBACK_BOUNDARIES
    ]
    # Each phase sends the host's request first and runs the remedy the
    # relay names only when the server cannot recover: once with the
    # configuration changed, once with its exact bytes back; then a host
    # request is served.
    assert [call for call in drive.calls if call[0] in {'probe_mcp', 'await_quiet', 'await_recovery', 'restart'}] == [
        ('probe_mcp', 'health', False), ('await_quiet', False), ('restart', False), ('await_quiet', False),
        ('probe_mcp', 'health', True), ('await_recovery', True), ('restart', True), ('await_recovery', True),
        ('probe_mcp', 'health', True), ('await_recovery', True),
    ] * 4
    # Each request runs the host's configured relay, not the launcher, with
    # the host's environment and a longer spawn wait.
    assert drive.servers == [(HOST_COMMAND, HOST_ENV, update_drills._RECOVERY_SPAWN_TIMEOUT_SEC)] * 12
    assert drive.config.read_bytes() == CONFIG
    # The candidate read back each interrupted journal, and the predecessor every state.
    assert drive.calls.count(('probe_python', drive.candidate, False)) == 4
    assert rehearsal.states == [drive.predecessor] * 5
    # The candidate's code probed the locks, with the predecessor as holder.
    assert ('probe_python', drive.candidate, True) in drive.calls
    first = drive.rows[0][1]['data']
    decided, recovered = first['decision_with_changed_configuration'], first['recovery_with_exact_configuration']
    assert (decided['decision'], decided['decided_through'], recovered['recovered_through']) == (
        'rollback', 'restart', 'restart',
    )
    assert decided['held_closed'] is True and decided['update_status'] is None
    assert decided['host_request']['relay_named_restart_remedy'] is True
    assert recovered['host_request']['relay_named_restart_remedy'] is True
    assert decided['restart']['returncode'] == 1 and recovered['restart']['returncode'] == 0
    assert first['host_request_after_recovery']['relay_named_restart_remedy'] is False
    assert first['update_result']['status'] == 'failed-restored'
    assert first['update_result']['bound_to_request'] is True
    # Product error text never enters the receipt, only its digest.
    assert 'detail' not in first['update_result'] and first['update_result']['detail_sha256']
    assert first['selected_runtime'] == first['predecessor_runtime'] == 'daecore-predecessor'
    assert first['problems'] == []
    assert 'records' not in first['state']


def test_a_server_that_recovers_by_itself_needs_no_remedy(rehearsal):
    drive = rehearsal.drive
    drive.serve_recovers = True

    assert _rehearse(rehearsal) == _predecessor_state()

    assert all(fields['status'] == STATUS_PASSED for _name, fields in drive.rows)
    assert not [call for call in drive.calls if call[0] == 'restart']
    drills = [fields['data'] for name, fields in drive.rows if name.startswith('candidate_rollback')]
    assert len(drills) == 4
    for data in drills:
        assert data['decision_with_changed_configuration']['decided_through'] == 'host_relay'
        assert data['recovery_with_exact_configuration']['recovered_through'] == 'host_relay'
        assert data['decision_with_changed_configuration']['restart'] is None


def test_a_recovery_the_relay_leaves_running_ends_before_it_is_judged(rehearsal):
    drive = rehearsal.drive
    drive.answers_early = True

    assert _rehearse(rehearsal) == _predecessor_state()

    assert all(fields['status'] == STATUS_PASSED for _name, fields in drive.rows)
    # The recovery a request leaves running ends before the configuration
    # is restored, and again before the result is read; no remedy runs.
    assert [call for call in drive.calls if call[0] in {'probe_mcp', 'await_quiet', 'await_recovery', 'restart'}] == [
        ('probe_mcp', 'health', False), ('await_quiet', False),
        ('probe_mcp', 'health', True), ('await_recovery', True), ('probe_mcp', 'health', True),
        ('await_recovery', True),
    ] * 4
    drills = [fields['data'] for name, fields in drive.rows if name.startswith('candidate_rollback')]
    for data in drills:
        decided, recovered = data['decision_with_changed_configuration'], data['recovery_with_exact_configuration']
        assert decided['sandbox_quiet'] is True and decided['held_closed'] is True
        assert recovered['recovery_ended'] is True and recovered['recovered_through'] == 'host_relay'


def test_a_restore_that_ends_during_the_next_request_is_judged_after_it(rehearsal):
    drive = rehearsal.drive
    drive.restore_late = True

    assert _rehearse(rehearsal) == _predecessor_state()

    assert all(fields['status'] == STATUS_PASSED for _name, fields in drive.rows)
    # Both looks before the request miss the late server; the look after it sees it end.
    drills = [fields['data'] for name, fields in drive.rows if name.startswith('candidate_rollback')]
    assert [data['recovery_with_exact_configuration']['recovery_ended'] for data in drills] == [True] * 4
    assert ('restart', True) not in drive.calls


def test_a_server_that_takes_the_lock_after_the_first_look_is_seen_to_end(rehearsal):
    drive = rehearsal.drive
    drive.answers_early = drive.acquires_late = True

    assert _rehearse(rehearsal) == _predecessor_state()

    assert all(fields['status'] == STATUS_PASSED for _name, fields in drive.rows)
    # The server decides only after the request returns; the drill waits it
    # out, so no remedy runs and the host path is credited with the decision.
    assert not [call for call in drive.calls if call[0] == 'restart']
    drills = [fields['data'] for name, fields in drive.rows if name.startswith('candidate_rollback')]
    assert [data['decision_with_changed_configuration']['decided_through'] for data in drills] == (
        ['host_relay'] * 4
    )


def test_the_result_wait_reads_the_journal_before_the_lock(tmp_path):
    journal = tmp_path / 'journal'
    journal.mkdir()
    package = tmp_path / 'stub' / 'daecore'
    package.mkdir(parents=True)
    (package / '__init__.py').write_text('', encoding='utf-8')
    (package / 'paths.py').write_text('def home():\n    return None\n', encoding='utf-8')
    # The lock reads free while the result appears: a free lock seen before
    # the result says nothing about the recovery that wrote it.
    (package / 'relay.py').write_text(
        'from pathlib import Path\n'
        'def update_in_progress(_home):\n'
        f'    Path({str(journal / "result.json")!r}).write_text("{{}}")\n'
        '    return False\n',
        encoding='utf-8',
    )
    script = update_drills._RECOVERY_ENDED.format(journal=str(journal), seconds=5)
    env = {**os.environ, 'PYTHONPATH': str(package.parent)}

    def wait():
        ran = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True, check=True)
        return json.loads(ran.stdout)

    assert wait() == {'reached': False, 'ended': False}
    # Read again, the result now precedes the free lock.
    assert wait() == {'reached': True, 'ended': True}


@contextmanager
def _waiting_process(command, *, env=None):
    """Keep a real helper alive until its input closes, independent of scan time."""
    process = subprocess.Popen(command, stdin=subprocess.PIPE, env=env)
    try:
        yield process
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)
        process.stdin.close()


def test_the_quiet_wait_counts_every_process_inside_the_sandbox(tmp_path):
    box, neighbour = tmp_path / 'box', tmp_path / 'box-neighbour'
    box.mkdir()
    neighbour.mkdir()
    waiter = 'import sys; sys.stdin.buffer.read()'

    def quiet(seconds):
        script = update_drills._SANDBOX_QUIET.format(root=str(box), seconds=seconds)
        ran = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=True)
        return json.loads(ran.stdout)

    # A sibling sharing the sandbox's name only as a prefix is not inside it.
    with _waiting_process([sys.executable, '-c', waiter, str(box / 'relay.py')]) as inside, \
            _waiting_process([sys.executable, '-c', waiter, str(neighbour / 'relay.py')]) as beside:
        assert quiet(0)['processes']
        inside.stdin.close()
        inside.wait(timeout=10)
        assert beside.poll() is None
        assert quiet(30) == {'quiet': True, 'processes': []}
        assert beside.poll() is None


def test_the_quiet_wait_sees_a_spawn_by_its_launcher_variable(tmp_path):
    box = tmp_path / 'box'
    box.mkdir()
    # The package starts its daemon with the base interpreter; only this
    # variable names the sandbox runtime, never the arguments.
    waiting = (
        [os.environ['COMSPEC'], '/c', 'set /p DAECORE_TEST_WAIT='] if os.name == 'nt' else ['cat']
    )
    with _waiting_process(waiting, env={**os.environ, '__PYVENV_LAUNCHER__': str(box / 'python.exe')}):
        script = update_drills._SANDBOX_QUIET.format(root=str(box), seconds=0)
        ran = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, check=True)
        assert json.loads(ran.stdout)['processes']


def test_one_empty_scan_never_counts_as_quiet(tmp_path):
    box = tmp_path / 'box'
    stub = tmp_path / 'stub'
    stub.mkdir()
    # A parent that has exited before its child appears leaves one empty scan.
    (stub / 'psutil.py').write_text(
        'from types import SimpleNamespace\n'
        'class NoSuchProcess(Exception):\n'
        '    pass\n'
        'scans = []\n'
        f'CHILD = {{"pid": 1, "name": "child", "exe": {str(box / "python.exe")!r}, "cmdline": [], "environ": None}}\n'
        'class Process:\n'
        '    def __init__(self, pid):\n'
        '        self.pid = pid\n'
        '    def as_dict(self, _attrs):\n'
        '        return dict(CHILD)\n'
        'def pids():\n'
        '    return [1]\n'
        'def process_iter(_attrs):\n'
        '    scans.append(1)\n'
        '    if len(scans) == 1:\n'
        '        return iter([])\n'
        '    return iter([SimpleNamespace(info=dict(CHILD))])\n',
        encoding='utf-8',
    )
    script = update_drills._SANDBOX_QUIET.format(root=str(box), seconds=2)
    env = {**os.environ, 'PYTHONPATH': str(stub)}
    ran = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True, check=True)
    assert json.loads(ran.stdout) == {'quiet': False, 'processes': ['child']}


def test_an_empty_scan_while_processes_change_never_counts_as_quiet(tmp_path):
    stub = tmp_path / 'stub'
    stub.mkdir()
    # Every scan finds nothing, but a process starts or exits during each one:
    # a handoff could have happened between its id snapshot and its reads.
    (stub / 'psutil.py').write_text(
        'class NoSuchProcess(Exception):\n'
        '    pass\n'
        'calls = []\n'
        'def pids():\n'
        '    calls.append(1)\n'
        '    return [len(calls)]\n'
        'class Process:\n'
        '    def __init__(self, pid):\n'
        '        raise NoSuchProcess(pid)\n'
        'def process_iter(_attrs):\n'
        '    return iter([])\n',
        encoding='utf-8',
    )
    script = update_drills._SANDBOX_QUIET.format(root=str(tmp_path / 'box'), seconds=2)
    env = {**os.environ, 'PYTHONPATH': str(stub)}
    ran = subprocess.run([sys.executable, '-c', script], env=env, capture_output=True, text=True, check=True)
    assert json.loads(ran.stdout) == {'quiet': False, 'processes': []}


def test_processes_started_outside_after_each_snapshot_do_not_prevent_quiet(tmp_path):
    stub = tmp_path / 'stub'
    stub.mkdir()
    # On a busy machine a new outside process appears after every pass's ID
    # snapshot. Reading it individually lets the pass complete.
    (stub / 'psutil.py').write_text(
        'class NoSuchProcess(Exception):\n'
        '    pass\n'
        'started = [0]\n'
        'def process_iter(_attrs):\n'
        '    started[0] += 1\n'
        '    return iter([])\n'
        'def pids():\n'
        '    return [started[0]]\n'
        'class Process:\n'
        '    def __init__(self, pid):\n'
        '        self.pid = pid\n'
        '    def as_dict(self, _attrs):\n'
        '        return {"pid": self.pid, "name": "outside", "exe": "/outside/python", "cmdline": [], "environ": {}}\n',
        encoding='utf-8',
    )
    script = update_drills._SANDBOX_QUIET.format(root=str(tmp_path / 'box'), seconds=3)
    ran = subprocess.run([sys.executable, '-c', script], env={**os.environ, 'PYTHONPATH': str(stub)},
                         capture_output=True, text=True, check=True)
    assert json.loads(ran.stdout) == {'quiet': True, 'processes': []}


def test_unrelated_process_turnover_does_not_prevent_sandbox_quiet(tmp_path):
    stub = tmp_path / 'stub'
    stub.mkdir()
    # Each scan inspects a new outside process and an old one. The old one
    # exits before the final PID list; every survivor has still been read.
    (stub / 'psutil.py').write_text(
        'from types import SimpleNamespace\n'
        'generation = 0\n'
        'def pids():\n'
        '    return [generation]\n'
        'def process_iter(_attrs):\n'
        '    global generation\n'
        '    generation += 1\n'
        '    return iter(SimpleNamespace(info={"pid": pid, "name": "outside",\n'
        '        "exe": "/outside/python", "cmdline": [], "environ": {}})\n'
        '        for pid in (generation - 1, generation))\n',
        encoding='utf-8',
    )
    script = update_drills._SANDBOX_QUIET.format(root=str(tmp_path / 'box'), seconds=3)
    ran = subprocess.run([sys.executable, '-c', script], env={**os.environ, 'PYTHONPATH': str(stub)},
                         capture_output=True, text=True, check=True)
    assert json.loads(ran.stdout) == {'quiet': True, 'processes': []}


def test_the_configuration_is_restored_when_a_host_request_raises(rehearsal):
    drive = rehearsal.drive

    def probe_mcp(**_kwargs):
        raise RuntimeError('probe crashed')

    drive.probe_mcp = probe_mcp

    with pytest.raises(RuntimeError, match='probe crashed'):
        _rehearse(rehearsal)
    assert drive.config.read_bytes() == CONFIG


@pytest.mark.parametrize('defect', [
    'crash_not_injected', 'decided_at_crash', 'no_host_command',
    'committed_while_changed', 'restored_while_changed', 'restored_while_changed_by_a_late_server',
    'served_while_changed',
    'remedy_succeeded_while_changed', 'never_decided', 'recovery_outlived_the_change',
    'relay_failed_otherwise_while_changed', 'relay_failed_otherwise_once_exact',
    'rolled_forward', 'remedy_failed', 'recovery_never_ended', 'not_served', 'result_for_another_request', 'result_for_another_id',
    'rolled_back_for_another_cause', 'rolled_back_at_preparation',
    'candidate_still_active', 'pointer_deleted', 'another_runtime_selected',
    'payload_mismatch', 'no_expected_payload', 'state_changed', 'candidate_daemon', 'stale_relay',
])
def test_a_drill_fails_unless_the_predecessor_is_fully_restored(rehearsal, monkeypatch, defect):
    drive = rehearsal.drive
    if defect == 'crash_not_injected':
        # The child exited on its own, not at the boundary's crash point.
        drive.child_exit = 0
    elif defect == 'rolled_forward':
        drive.outcome = 'committed'
    elif defect == 'restored_while_changed':
        # The rollback finished against a configuration its identity never froze.
        drive.changed_outcome = 'failed-restored'
    elif defect == 'served_while_changed':
        # The server decided rollback, then served before recovery could finish.
        drive.serve_recovers = drive.serve_while_changed = True
    elif defect == 'restored_while_changed_by_a_late_server':
        # Only the host's late server restores with the change in place; the
        # restart refuses, so a drill that does not wait the server out misses it.
        drive.answers_early = drive.acquires_late = True
        drive.host_changed_outcome = 'failed-restored'
    elif defect == 'remedy_succeeded_while_changed':
        drive.changed_restart_returncode = 0
    elif defect == 'never_decided':
        # Nothing decided rollback while the configuration was changed.
        drive.restart_decides = False
    elif defect.startswith('relay_failed_otherwise'):
        # A relay that breaks without naming the remedy gets no restart.
        broken = 'Traceback (most recent call last):\nOSError: relay copy missing'
        if defect.endswith('while_changed'):
            drive.relay_stderr_while_changed = broken
        else:
            drive.relay_stderr_once_exact = broken
    elif defect == 'recovery_outlived_the_change':
        # A process the request started never exits.
        original = drive.probe_python

        def probe_python(script, *, python=None, timeout=120.0):
            if 'psutil' in script:
                return _outcome(json.dumps({'quiet': False, 'processes': ['python.exe']}))
            return original(script, python=python, timeout=timeout)

        drive.probe_python = probe_python
    elif defect == 'remedy_failed':
        # The restart restored the predecessor but did not bring it up.
        drive.restart_returncode = 1
    elif defect == 'recovery_never_ended':
        # The recovery the relay left running wrote its result but still
        # holds the update lock.
        drive.answers_early = True
        original = drive.probe_python

        def probe_python(script, *, python=None, timeout=120.0):
            outcome = original(script, python=python, timeout=timeout)
            if 'update_in_progress' in script:
                return _outcome(json.dumps({'reached': True, 'ended': False}))
            return outcome

        drive.probe_python = probe_python
    elif defect == 'not_served':
        drive.serve_after_recovery = False
    elif defect == 'no_host_command':
        (drive.box.profile / 'codex' / 'config.toml').unlink()
    elif defect == 'decided_at_crash':
        drive.decided = True
    elif defect == 'result_for_another_request':
        drive.result_request_sha256 = 'f' * 64
    elif defect == 'result_for_another_id':
        # The same request bytes under another journal id are another request.
        drive.result_id = 'f' * 32
    elif defect == 'rolled_back_for_another_cause':
        drive.result_detail = 'RuntimeError: candidate models failed verification'
    elif defect == 'rolled_back_at_preparation':
        # Fence entry refusing a changed configuration is not the candidate's check.
        drive.result_detail = 'ConfigError: configuration changed during update preparation; retry the update'
    elif defect == 'committed_while_changed':
        drive.changed_outcome = 'committed'
    elif defect == 'payload_mismatch':
        monkeypatch.setattr(payload_identity, 'installed_payload_identity', lambda _python: 'q' * 64)
    elif defect == 'no_expected_payload':
        # Nothing to compare against: an unreadable manifest must not pass as a match.
        monkeypatch.setattr(payload_identity, 'manifest_payload_identity', lambda _manifest: None)
        monkeypatch.setattr(payload_identity, 'installed_payload_identity', lambda _python: None)
    elif defect == 'candidate_still_active':
        drive.active_runtime_python = lambda: drive.candidate
    elif defect == 'pointer_deleted':
        # The pipx seed would serve the same payload without a selection.
        drive.active_runtime_python = lambda: None
    elif defect == 'another_runtime_selected':
        # Same payload in another folder: only the exact selection catches it.
        drive.active_runtime_python = lambda: drive.predecessor.parents[2] / 'daecore-copy' / 'python'
        monkeypatch.setattr(payload_identity, 'installed_payload_identity', lambda _python: 'p' * 64)
    elif defect == 'state_changed':
        changed = _predecessor_state()
        changed['records']['mem_a']['content'] = 'e' * 64
        monkeypatch.setattr(
            update_pipeline, 'update_pipeline_readback',
            lambda _drive, **_kwargs: (_outcome('{}'), copy.deepcopy(changed)),
        )
    elif defect == 'candidate_daemon':
        monkeypatch.setattr(
            sandbox, 'wait_for_owned_daemon',
            lambda _box: {'pid': 4242, 'runtime_fingerprint': 'a' * 32},
        )
    else:
        monkeypatch.setattr(daemon_readiness, 'stable_relay_readback', lambda _drive, _python: (False, {}))

    assert _rehearse(rehearsal) is None
    name, fields = drive.rows[-1]
    assert name == 'candidate_rollback_restores_predecessor:update-checkpoint-sealed'
    assert fields['status'] == STATUS_FAILED
    if defect == 'state_changed':
        assert fields['data']['problems'] == ["record mem_a changed ['content']"]


@pytest.mark.parametrize('lock', ['update', 'lifecycle', 'host_config'])
def test_a_candidate_that_can_take_a_shared_lock_fails_the_rehearsal(rehearsal, lock):
    drive = rehearsal.drive
    original = drive.probe_python

    def probe_python(script, *, python=None, timeout=120.0):
        outcome = original(script, python=python, timeout=timeout)
        if 'acquire_exclusive' in script:
            evidence = json.loads(outcome.stdout)
            evidence['candidate_took'][lock] = True
            return _outcome(json.dumps(evidence))
        return outcome

    drive.probe_python = probe_python

    assert _rehearse(rehearsal) is None
    assert drive.rows[-1][0] == 'predecessor_candidate_lock_exclusion'
    assert drive.rows[-1][1]['status'] == STATUS_FAILED


def _evidence(**changes):
    evidence = copy.deepcopy(EXCLUDED)
    for key, value in changes.items():
        if isinstance(value, dict):
            evidence[key].update(value)
        else:
            evidence[key] = value
    return evidence


@pytest.mark.parametrize(('evidence', 'excluded'), [
    (_evidence(), True),
    (_evidence(runtime_state='down'), False),
    (_evidence(daemon_lock_taken=True), False),
    (_evidence(predecessor_holds={'update': False}), False),
    (_evidence(predecessor_holds={'lifecycle': False}), False),
    (_evidence(predecessor_holds={'host_config': False}), False),
    (_evidence(predecessor_holds={'telemetry': False}), False),
    (_evidence(candidate_took={'telemetry': True}), False),
    ({'runtime_state': 'up', 'daemon_lock_taken': False}, False),
], ids=['excluded', 'daemon-down', 'daemon-lock', 'update-free', 'lifecycle-free', 'host-config-free',
        'telemetry-free', 'telemetry-taken', 'no-evidence'])
def test_lock_exclusion_needs_every_shared_lock_held_by_the_predecessor(tmp_path, evidence, excluded):
    class Drive:
        def probe_python(self, script, *, python=None, timeout=120.0):
            return _outcome(json.dumps(evidence))

    _outcome_, verdict, _evidence_ = update_drills._lock_exclusion_readback(
        Drive(), candidate=tmp_path / 'candidate', predecessor=tmp_path / 'predecessor',
    )

    assert verdict is excluded


def _runtime(root: Path, files: dict[str, bytes]) -> Path:
    for relative, data in files.items():
        path = root / 'Lib' / 'site-packages' / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return root


def _baseline_drive(tmp_path: Path, files: dict[str, bytes]):
    venv = _runtime(tmp_path / 'venv', files)
    rows = []
    drive = SimpleNamespace(
        box=SimpleNamespace(venv_python=venv / 'Scripts' / 'python.exe'),
        record=lambda name, **fields: rows.append((name, fields)),
    )
    return drive, rows


_BASELINE = {
    '_daecore_entry.py': b'def main():\n    pass\n',
    'daecore/__init__.py': b'VERSION = 1\n',
    'daecore_core/_native.pyd': b'\x00\x01compiled\r\n',
}


@pytest.mark.parametrize(('installed', 'status'), [
    ({**_BASELINE, 'daecore/__init__.py': b'VERSION = 1\r\n'}, STATUS_PASSED),
    ({**_BASELINE, 'daecore/__init__.py': b'VERSION = 2\n'}, STATUS_FAILED),
    # Line endings are ignored only for text; compiled bytes must match exactly.
    ({**_BASELINE, 'daecore_core/_native.pyd': b'\x00\x01compiled\n'}, STATUS_FAILED),
    ({**_BASELINE, 'daecore/extra.py': b''}, STATUS_FAILED),
    ({'_daecore_entry.py': _BASELINE['_daecore_entry.py'], 'daecore/__init__.py': b'VERSION = 1\n'},
     STATUS_FAILED),
    # The launcher stub every console script routes through is compared too.
    ({**_BASELINE, '_daecore_entry.py': b'def main():\n    return 1\n'}, STATUS_FAILED),
], ids=['line-endings', 'changed', 'compiled-bytes', 'extra', 'no-core', 'launcher-stub'])
def test_the_baseline_must_reproduce_the_installed_runtime(tmp_path, installed, status):
    drive, rows = _baseline_drive(tmp_path, _BASELINE)
    runtime = _runtime(tmp_path / 'installed' / 'daecore-0.2.0+src1234', installed)

    matched = payload_identity.record_baseline_matches_installed_runtime(drive, runtime)

    assert matched is (status == STATUS_PASSED)
    name, fields = rows[0]
    assert name == 'baseline_matches_installed_runtime' and fields['status'] == status
    assert fields['data']['installed_runtime'] == 'daecore-0.2.0+src1234'


@pytest.mark.parametrize('files', [
    {},
    {'_daecore_entry.py': _BASELINE['_daecore_entry.py'], 'daecore/__init__.py': b'VERSION = 1\n'},
], ids=['nothing-installed', 'no-compiled-core'])
def test_an_identical_but_incomplete_runtime_does_not_match(tmp_path, files):
    # Equal on both sides, yet nothing proves the compiled core the operator loads.
    drive, rows = _baseline_drive(tmp_path, files)
    runtime = _runtime(tmp_path / 'installed' / 'daecore-0.2.0+src1234', files)

    assert payload_identity.record_baseline_matches_installed_runtime(drive, runtime) is False
    assert rows[0][1]['status'] == STATUS_FAILED


def test_only_the_update_profile_takes_an_installed_runtime(verify_installation, tmp_path):
    with pytest.raises(SystemExit) as caught:
        verify_installation.main(['--profile', 'quick', '--installed-runtime', str(tmp_path)])
    assert caught.value.code == 2


@pytest.mark.parametrize(('runtime', 'message'), [
    (None, '--profile update requires --installed-runtime'),
    ('missing', 'no installed runtime directory at'),
])
def test_the_update_profile_refuses_to_start_without_an_installed_runtime(
    verify_installation, tmp_path, capsys, runtime, message,
):
    # It could not pass without one, so it refuses before a nine-minute run.
    arguments = ['--profile', 'update', '--baseline-manifest', str(tmp_path / 'baseline.json')]
    if runtime is not None:
        arguments += ['--installed-runtime', str(tmp_path / runtime)]
    with pytest.raises(SystemExit) as caught:
        verify_installation.main(arguments)
    assert caught.value.code == 2
    assert message in capsys.readouterr().err


def test_a_crash_that_left_no_pending_request_proves_nothing(tmp_path):
    """Without a request naming the candidate there is no journal to judge, so nothing is probed."""
    drive = SimpleNamespace(
        box=SimpleNamespace(home=tmp_path),
        run=lambda *_args, **_kwargs: _outcome(returncode=1, accept=(1,)),
        probe_python=lambda *_args, **_kwargs: pytest.fail('no candidate is known to read the journal'),
    )

    _crashed, evidence, proven = update_drills.interrupt_update(drive, tmp_path, 'update-data-verified')

    assert evidence == {} and proven is False
