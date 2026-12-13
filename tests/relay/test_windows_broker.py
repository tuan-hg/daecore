"""Windows Job Object escape for demand-started daemon processes."""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.relay._support import load_relay


def test_broker_uses_the_base_interpreter_not_a_venv_redirector(
    monkeypatch, tmp_path,
):
    relay = load_relay("daecore_mcp_relay_broker_python")
    base = tmp_path / "python.exe"
    windowless = tmp_path / "pythonw.exe"
    base.write_bytes(b"")
    windowless.write_bytes(b"")
    monkeypatch.setattr(relay.sys, "_base_executable", str(base))
    monkeypatch.setattr(relay.sys, "executable", str(tmp_path / "venv" / "python.exe"))

    assert relay._broker_python() == base
    monkeypatch.setattr(relay.sys, "_base_executable", str(windowless))
    assert relay._broker_python() == base
    if os.name == 'nt':
        named = tmp_path / "daecore-relay.exe"
        named.hardlink_to(windowless)
        monkeypatch.setattr(relay.sys, "_base_executable", str(named))
        assert relay._broker_python() == base


def test_spawn_request_creation_prunes_only_stale_owned_residue(
    monkeypatch, tmp_path,
):
    relay = load_relay("daecore_mcp_relay_request_cleanup")
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    directory = tmp_path / "relay"
    directory.mkdir()
    stale = directory / ".daemon-spawn-old.json"
    fresh = directory / ".daemon-spawn-current.json"
    foreign = directory / "operator.json"
    for path in (stale, fresh, foreign):
        path.write_text("{}", encoding="utf-8")
    old = relay.time.time() - relay._SPAWN_REQUEST_STALE_SEC - 1
    os.utime(stale, (old, old))

    next_path = relay._spawn_request_path()

    assert not stale.exists()
    assert fresh.exists()
    assert foreign.exists()
    assert next_path.parent == directory
    assert next_path.name.startswith(".daemon-spawn-")


@pytest.mark.skipif(os.name != 'nt', reason='the spawn broker for a process inside a job exists only on Windows')
def test_job_hosted_spawn_uses_the_wmi_broker(monkeypatch, tmp_path):
    relay = load_relay("daecore_mcp_relay_job_route")
    boot_log = tmp_path / "daemon-boot.log"
    handle = boot_log.open("ab")
    captured: dict = {}

    monkeypatch.setattr(relay, "_windows_process_in_job", lambda: True)

    broker_process = object()

    def broker(cmd, *, env, cwd, boot_log_path):
        captured.update(
            cmd=cmd, env=env, cwd=cwd, boot_log_path=boot_log_path,
        )
        return True, broker_process

    monkeypatch.setattr(relay, "_spawn_via_windows_broker", broker)
    monkeypatch.setattr(
        subprocess,
        "Popen",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("a job-hosted process must not spawn directly")
        ),
    )

    accepted, process = relay.spawn_daemon_process(
        ["daemon", "serve"],
        env={"DAECORE_HOME": str(tmp_path)},
        cwd=str(tmp_path),
        boot_log=handle,
    )

    assert accepted is True
    assert process.process is broker_process
    assert captured["env"].pop(relay.SPAWN_OUTCOME_ENV) == str(process.path)
    process.close()
    assert handle.closed
    assert captured == {
        "cmd": ["daemon", "serve"],
        "env": {"DAECORE_HOME": str(tmp_path)},
        "cwd": str(tmp_path),
        "boot_log_path": str(boot_log),
    }


def test_job_broker_preparation_failure_is_a_clean_spawn_refusal(
    monkeypatch, tmp_path,
):
    relay = load_relay("daecore_mcp_relay_job_refusal")
    handle = (tmp_path / "daemon-boot.log").open("ab")
    monkeypatch.setattr(relay, "_windows_process_in_job", lambda: True)
    monkeypatch.setattr(
        relay,
        "_spawn_via_windows_broker",
        lambda *_a, **_k: (_ for _ in ()).throw(OSError("home is unavailable")),
    )

    accepted, process = relay.spawn_daemon_process(
        ["daemon", "serve"], env={}, cwd=None, boot_log=handle,
    )

    assert accepted is False
    assert process is None
    assert handle.closed


@pytest.mark.skipif(os.name != 'nt', reason='the spawn broker for a process inside a job exists only on Windows')
def test_a_withdrawn_job_broker_request_reaches_the_caller(monkeypatch, tmp_path):
    relay = load_relay("daecore_mcp_relay_job_withdrawn")
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    handle = (tmp_path / "daemon-boot.log").open("ab")
    monkeypatch.setattr(relay, "_windows_process_in_job", lambda: True)
    withdrawn = relay.SpawnRequestWithdrawn("Windows did not answer, so the request was taken back")
    monkeypatch.setattr(
        relay, "_spawn_via_windows_broker", lambda *_a, **_k: (_ for _ in ()).throw(withdrawn),
    )

    with pytest.raises(relay.SpawnRequestWithdrawn) as raised:
        relay.spawn_daemon_process(
            ["daemon", "serve"], env={"DAECORE_HOME": str(tmp_path)}, cwd=None, boot_log=handle,
        )

    # Setup shows this reason at once; nothing can start, so the start's reservation is released.
    assert raised.value is withdrawn
    assert handle.closed
    assert not relay.pending_spawn_path(tmp_path).exists()


def test_wmi_command_exposes_only_the_private_request_path(
    monkeypatch, tmp_path,
):
    relay = load_relay("daecore_mcp_relay_wmi_request")
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    monkeypatch.setattr(relay, "find_executable", lambda name, **_k: str(tmp_path / "powershell.exe") if name == 'powershell.exe' else str(tmp_path / name))
    for name in relay.HANDOFF_ENV_VARS:
        monkeypatch.setenv(name, 'ambient-poison')
    observed: dict = {}

    def fake_run(args, **kwargs):
        request_files = list((tmp_path / "relay").glob(".daemon-spawn-*.json"))
        assert len(request_files) == 1
        observed["request"] = request_files[0]
        observed["payload"] = json.loads(
            request_files[0].read_text(encoding="utf-8")
        )
        observed["args"] = args
        observed["env"] = kwargs["env"]
        return SimpleNamespace(returncode=3)

    monkeypatch.setattr(subprocess, "run", fake_run)
    accepted, process = relay._spawn_via_windows_broker(
        ["daemon", "serve"],
        env={"DAECORE_PRIVATE_TEST_VALUE": "not-for-the-process-list"},
        cwd=str(tmp_path),
        boot_log_path=str(tmp_path / "daemon-boot.log"),
    )

    assert accepted is False
    assert process is None
    assert {name for name in relay.HANDOFF_ENV_VARS if name in observed['env']} == {'DAECORE_WMI_SPAWN_COMMAND'}
    assert observed['env']['DAECORE_WMI_SPAWN_COMMAND'] != 'ambient-poison'
    assert observed["payload"]["env"] == {
        "DAECORE_PRIVATE_TEST_VALUE": "not-for-the-process-list",
    }
    assert observed['payload']['schema'] == 2
    assert observed['payload']['reservation'] == str(relay.pending_spawn_path(tmp_path))
    visible = " ".join(observed["args"]) + observed["env"][
        "DAECORE_WMI_SPAWN_COMMAND"
    ]
    assert "not-for-the-process-list" not in visible
    assert not observed["request"].exists()
    startup = base64.b64decode(observed['args'][-1]).decode('utf-16-le')
    assert 'ErrorMode=[uint16]26' in startup


def test_broker_consumes_request_and_spawns_the_exact_child(
    monkeypatch, tmp_path,
):
    relay = load_relay("daecore_mcp_relay_broker_child")
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    boot_log = tmp_path / "daemon-boot.log"
    env = {"DAECORE_HOME": str(tmp_path), "TOKEN": "private"}
    attempt = relay.DaemonSpawnAttempt(env)
    attempt.reserve()
    request = relay._write_spawn_request(
        [sys.executable, "serve", "--port", "7424"],
        env=env,
        cwd=str(tmp_path),
        boot_log_path=str(boot_log),
    )
    captured: dict = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        assert kwargs["stderr"].closed is False
        return SimpleNamespace(pid=17)

    monkeypatch.setattr(subprocess, "Popen", fake_popen)

    assert relay._run_daemon_spawn_broker(request) == 0
    assert not request.exists(), "the environment-bearing request is one-shot"
    assert not relay._claimed_spawn_request_path(request).exists()
    result = json.loads(
        relay._spawn_result_path(request).read_text(encoding="utf-8")
    )
    assert result == {"schema": 2, "accepted": True, "pid": 17}
    assert captured["cmd"] == [sys.executable, "serve", "--port", "7424"]
    assert captured["kwargs"]["env"] == {
        "DAECORE_HOME": str(tmp_path), "TOKEN": "private",
        relay.SPAWN_OUTCOME_ENV: str(attempt.path),
    }
    assert captured["kwargs"]["cwd"] == str(tmp_path)
    assert captured["kwargs"]["stderr"].closed is True
    if os.name == "nt":
        flags = captured["kwargs"]["creationflags"]
        assert flags & subprocess.CREATE_NO_WINDOW
        assert flags & subprocess.CREATE_NEW_PROCESS_GROUP

    attempt.close()


def test_a_start_request_the_broker_claimed_cannot_be_taken_back(
    monkeypatch, tmp_path,
):
    relay = load_relay("daecore_mcp_relay_claimed_request")
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    env = {"DAECORE_HOME": str(tmp_path)}
    attempt = relay.DaemonSpawnAttempt(env)
    attempt.reserve()
    request = relay._write_spawn_request(
        [sys.executable, "serve"], env=env, cwd=str(tmp_path), boot_log_path=None,
    )
    real_replace = os.replace
    withdrawn = []

    def claim_then_race(source, target):
        real_replace(source, target)
        if Path(source) == request:
            # The starter's request times out just after the broker claimed it.
            withdrawn.append(relay._withdraw_spawn_request(request))

    monkeypatch.setattr(relay.os, "replace", claim_then_race)
    monkeypatch.setattr(subprocess, "Popen", lambda *_a, **_k: SimpleNamespace(pid=17))

    assert relay._run_daemon_spawn_broker(request) == 0
    assert withdrawn == [False]
    attempt.close()


def test_wmi_broker_returns_a_monitor_for_the_spawned_child(
    monkeypatch, tmp_path,
):
    relay = load_relay("daecore_mcp_relay_broker_monitor")
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    monkeypatch.setattr(relay, "find_executable", lambda name, **_k: str(tmp_path / "powershell.exe") if name == 'powershell.exe' else str(tmp_path / name))
    monkeypatch.setattr(
        relay,
        "_WindowsPidProcess",
        lambda pid: SimpleNamespace(pid=pid, poll=lambda: None),
    )

    def fake_run(*_args, **_kwargs):
        request = next((tmp_path / "relay").glob(".daemon-spawn-*.json"))
        request.unlink()
        relay._write_spawn_result(request, pid=41)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    accepted, process = relay._spawn_via_windows_broker(
        ["daemon", "serve"], env={}, cwd=None, boot_log_path=None,
    )

    assert accepted is True
    assert process.pid == 41
    assert not list((tmp_path / "relay").glob(".daemon-spawn-*.json"))


@pytest.mark.skipif(os.name != "nt", reason="the broker is a Windows spawner")
def test_a_brokered_child_runs_until_it_exits():
    relay = load_relay("daecore_mcp_relay_broker_poll")
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    monitor = relay._WindowsPidProcess(child.pid)
    try:
        assert monitor.poll() is None
    finally:
        child.kill()
        child.wait(timeout=60)
    assert monitor.poll() == 0


@pytest.mark.skipif(os.name != "nt", reason="the System process refuses inspection")
def test_a_brokered_child_that_cannot_be_inspected_reads_as_running():
    assert load_relay("daecore_mcp_relay_broker_denied")._WindowsPidProcess(4).poll() is None


def test_wmi_broker_keeps_no_monitor_for_a_pid_beyond_the_platform_range(
    monkeypatch, tmp_path,
):
    """The typed Windows PID argument wraps, so the monitor would watch another process."""
    relay = load_relay("daecore_mcp_relay_broker_wide_pid")
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    monkeypatch.setattr(relay, "find_executable", lambda name, **_k: str(tmp_path / "powershell.exe") if name == 'powershell.exe' else str(tmp_path / name))

    def fake_run(*_args, **_kwargs):
        request = next((tmp_path / "relay").glob(".daemon-spawn-*.json"))
        request.unlink()
        relay._write_spawn_result(request, pid=2**32 + 41)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert relay._spawn_via_windows_broker(
        ["daemon", "serve"], env={}, cwd=None, boot_log_path=None,
    ) == (True, None)


def test_broker_refuses_and_removes_a_malformed_request(tmp_path):
    relay = load_relay("daecore_mcp_relay_bad_broker_request")
    request = tmp_path / ".daemon-spawn-invalid.json"
    request.write_text('{"schema": 1, "cmd": []}', encoding="utf-8")

    assert relay._run_daemon_spawn_broker(request) == 2
    assert not request.exists()


@pytest.mark.parametrize('invalid', [
    'legacy-schema', 'missing-reservation', 'extra-key', 'relative-reservation',
    'home-reservation', 'wrong-name', 'wrong-type',
])
def test_broker_refuses_invalid_reservation_requests(monkeypatch, tmp_path, invalid):
    relay = load_relay('daecore_mcp_relay_invalid_reservation')
    home = tmp_path / 'home'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    request = relay._write_spawn_request(
        [sys.executable, 'serve'], env={}, cwd=None, boot_log_path=None,
    )
    payload = json.loads(request.read_text(encoding='utf-8'))
    if invalid == 'legacy-schema':
        payload['schema'] = 1
    elif invalid == 'missing-reservation':
        del payload['reservation']
    elif invalid == 'extra-key':
        payload['unexpected'] = None
    elif invalid == 'relative-reservation':
        payload['reservation'] = 'control/spawn-pending.json'
    elif invalid == 'home-reservation':
        payload['reservation'] = str(home / 'control' / 'spawn-pending.json')
    elif invalid == 'wrong-name':
        payload['reservation'] = str(tmp_path / 'control' / 'other.json')
    else:
        payload['reservation'] = None
    request.write_text(json.dumps(payload), encoding='utf-8')
    monkeypatch.setattr(subprocess, 'Popen', lambda *_a, **_k: pytest.fail('invalid request dispatched'))
    assert relay._run_daemon_spawn_broker(request) == 2
    assert not request.exists()


@pytest.mark.skipif(os.name != 'nt', reason='the spawn broker exists only on Windows, and its process numbers exceed the POSIX range')
@pytest.mark.parametrize('reservation', ['current', 'removed', 'replaced'])
def test_broker_uses_requesters_control_namespace(monkeypatch, tmp_path, reservation):
    relay = load_relay('daecore_mcp_relay_broker_namespace')
    home = tmp_path / 'home'
    requester_base = tmp_path / 'requester-control'
    broker_base = tmp_path / 'broker-control'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('LOCALAPPDATA', str(requester_base))
    monkeypatch.setenv('XDG_STATE_HOME', str(requester_base))
    monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
    env = dict(os.environ)
    attempt = relay.DaemonSpawnAttempt(env)
    attempt.reserve()
    request = relay._write_spawn_request(
        [sys.executable, 'serve'], env=env, cwd=str(home),
        boot_log_path=str(home / 'daemon-boot.log'),
    )
    launches = []

    def fake_popen(cmd, **kwargs):
        launches.append((cmd, kwargs))
        return SimpleNamespace(pid=0xFFFFFFF0)

    monkeypatch.setattr(subprocess, 'Popen', fake_popen)
    if reservation == 'removed':
        attempt.pending_path.unlink()
    elif reservation == 'replaced':
        pending = json.loads(attempt.pending_path.read_text(encoding='utf-8'))
        pending['attempt'] = 'f' * 32
        attempt.pending_path.write_text(json.dumps(pending), encoding='utf-8')
    try:
        # WMI supplies its service environment to the broker, not the caller's.
        with monkeypatch.context() as service:
            service.setenv('DAECORE_HOME', str(tmp_path / 'broker-home'))
            service.setenv('LOCALAPPDATA', str(broker_base))
            service.setenv('XDG_STATE_HOME', str(broker_base))
            service.setenv('XDG_RUNTIME_DIR', str(broker_base))
            assert relay._run_daemon_spawn_broker(request) == (0 if reservation == 'current' else 1)
        assert not broker_base.exists(), 'the broker must not write into its own control namespace'
        assert not (tmp_path / 'broker-home').exists()
        assert not request.exists()
        assert len(launches) == (1 if reservation == 'current' else 0)
        result = json.loads(relay._spawn_result_path(request).read_text(encoding='utf-8'))
        assert result['accepted'] is (reservation == 'current')
        if launches:
            assert launches[0][1]['env'] == env
            state = json.loads(attempt.state_path.read_text(encoding='utf-8'))
            assert state['children'][0]['pid'] == 0xFFFFFFF0
    finally:
        attempt.close()


def test_broker_process_uses_request_paths_and_child_environment(monkeypatch, tmp_path):
    relay = load_relay('daecore_mcp_relay_broker_process')
    home = tmp_path / 'home'
    requester_base = tmp_path / 'requester-control'
    broker_base = tmp_path / 'broker-control'
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.setenv('LOCALAPPDATA', str(requester_base))
    monkeypatch.setenv('XDG_STATE_HOME', str(requester_base))
    monkeypatch.delenv('XDG_RUNTIME_DIR', raising=False)
    env = dict(os.environ)
    attempt = relay.DaemonSpawnAttempt(env)
    attempt.reserve()
    output = tmp_path / 'child.json'
    python = getattr(sys, '_base_executable', sys.executable)
    command = [
        python, '-I', '-c',
        'import json, os, sys; from pathlib import Path; '
        'Path(sys.argv[1]).write_text(json.dumps({key: os.environ[key] for key in '
        '("DAECORE_HOME", "LOCALAPPDATA", "XDG_STATE_HOME")}))',
        str(output),
    ]
    request = relay._write_spawn_request(
        command, env=env, cwd=str(home), boot_log_path=str(home / 'daemon-boot.log'),
    )
    service_env = dict(env)
    service_env.pop(relay.SPAWN_OUTCOME_ENV)
    service_env.update({
        'DAECORE_HOME': str(tmp_path / 'broker-home'),
        'LOCALAPPDATA': str(broker_base), 'XDG_STATE_HOME': str(broker_base),
        'XDG_RUNTIME_DIR': str(broker_base),
    })
    try:
        # Exercise the actual standalone broker in a separate process with the
        # service-shaped environment, without requiring WMI access on the host.
        done = subprocess.run(
            [python, '-I', str(Path(relay.__file__).resolve()), relay._SPAWN_REQUEST_ARG, str(request)],
            env=service_env, capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        assert done.returncode == 0, (done.stdout, done.stderr, (home / 'daemon-boot.log').read_text())
        result = json.loads(relay._spawn_result_path(request).read_text(encoding='utf-8'))
        assert result['accepted'] is True
        state = json.loads(attempt.state_path.read_text(encoding='utf-8'))
        assert [child['pid'] for child in state['children']] == [result['pid']]
        deadline = time.monotonic() + 5
        while relay.process_start_token(result['pid']) != '' and time.monotonic() < deadline:
            time.sleep(.01)
        assert json.loads(output.read_text()) == {
            'DAECORE_HOME': str(home), 'LOCALAPPDATA': str(requester_base),
            'XDG_STATE_HOME': str(requester_base),
        }
        assert not broker_base.exists()
        assert not (tmp_path / 'broker-home').exists()
        assert not request.exists()
    finally:
        assert attempt.finish()


@pytest.mark.parametrize('cwd', [None, 'work'])
@pytest.mark.parametrize('launcher', ['absolute', 'relative', 'path'])
def test_broker_preserves_relative_path_overrides(monkeypatch, tmp_path, cwd, launcher):
    relay = load_relay('daecore_mcp_relay_relative_home')
    caller = tmp_path / 'caller'
    broker_directory = tmp_path / 'service'
    caller.mkdir()
    (caller / 'work').mkdir()
    broker_directory.mkdir()
    monkeypatch.chdir(caller)
    monkeypatch.setenv('DAECORE_HOME', 'state')
    monkeypatch.setenv('DAECORE_MODELS_HOME', 'models')
    env = dict(os.environ)
    attempt = relay.DaemonSpawnAttempt(env)
    attempt.reserve()
    output = tmp_path / 'paths.json'
    python = getattr(sys, '_base_executable', sys.executable)
    executable = python
    if launcher == 'relative':
        if Path(python).drive.lower() != caller.drive.lower():
            pytest.skip('a relative launcher path cannot reach an interpreter on another drive')
        executable = os.path.relpath(python, caller)
    elif launcher == 'path':
        executable = Path(python).name
        env['PATH'] = str(Path(python).parent)
    command = [
        executable, '-I', '-c',
        'import json, os, sys; from pathlib import Path; '
        'Path(sys.argv[1]).write_text(json.dumps({key: str(Path(os.environ[key]).resolve()) '
        'for key in ("DAECORE_HOME", "DAECORE_MODELS_HOME")}))', str(output),
    ]
    request = relay._write_spawn_request(command, env=env, cwd=cwd, boot_log_path='startup.log')
    try:
        payload = json.loads(request.read_text())
        assert payload['cmd'][0] == os.path.abspath(python)
        assert payload['boot_log'] == str(caller / 'startup.log')
        result = subprocess.run(
            [python, '-I', str(Path(relay.__file__).resolve()), relay._SPAWN_REQUEST_ARG, str(request)],
            env=env, cwd=broker_directory, capture_output=True, text=True, timeout=10,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        assert result.returncode == 0, result.stderr
        response = json.loads(relay._spawn_result_path(request).read_text())
        deadline = time.monotonic() + 5
        while relay.process_start_token(response['pid']) != '' and time.monotonic() < deadline:
            time.sleep(.01)
        expected = caller if cwd is None else caller / cwd
        assert json.loads(output.read_text()) == {
            'DAECORE_HOME': str(expected / 'state'),
            'DAECORE_MODELS_HOME': str(expected / 'models'),
        }
    finally:
        assert attempt.finish()
