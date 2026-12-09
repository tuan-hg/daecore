"""Real-process demand-lifetime drills: readiness boundary, grace, shutdown.

Every scenario runs a driver in a DAECORE-free child environment. The driver
spawns a real ``daecore serve`` as its own subprocess, talks to it over real
HTTPS (the relay-shaped legacy MCP flow plus the authenticated ``/attach*``
boundary), and reports one RESULT object. The daemon's fixed 30-second
final-detach grace and the 30-second lease TTL are product constants, so the
holding scenarios legitimately take minutes of wall clock.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from daecore.relay_support.protocol import PIDFILE_SCHEMA
from tests.e2e._drill_harness import describe, run_driver

pytestmark = pytest.mark.e2e


_DRIVER = r'''
import json, os, socket, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path
from daecore.daemon.pidfile import read_pidfile
from daecore.relay_support.identity import urlopen

home = Path(sys.argv[1])
scenario = sys.argv[2]
home.mkdir(parents=True, exist_ok=True)
(home / "memory").mkdir(exist_ok=True)
authority = "schema_version = 2\n"
if scenario in ("keep_running", "stop_request"):
    authority += "\n[daemon]\nkeep_running = true\n"
(home / "daecore.toml").write_text(authority, encoding="utf-8")

with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
pidfile = home / "daemon.pid"
out = {"scenario": scenario, "port": port}


def tcp_alive(timeout=0.4):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=timeout):
            return True
    except OSError:
        return False


def wait_until(predicate, budget, interval=0.1):
    deadline = time.monotonic() + budget
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def read_record():
    # A read can collide with a publish on Windows; the product's reader calls that no record.
    reads = []
    assert wait_until(lambda: reads.append(read_pidfile(pidfile)) or reads[-1], 60), "pidfile never published"
    return reads[-1].fields


def http(path, payload=None, headers=None, method="POST", timeout=65.0):
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        f"https://127.0.0.1:{port}{path}", data=body,
        headers={"Content-Type": "application/json", **(headers or {})},
        method=method,
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"{}"), dict(response.headers)
    except urllib.error.HTTPError as exc:
        from http.client import IncompleteRead
        try:
            raw = exc.read()
        except IncompleteRead as cut:
            raise AssertionError(f"{path} answered {exc.code}, then its body ended early "
                                 f"({cut!r}); headers={dict(exc.headers)}") from cut
        try:
            parsed = json.loads(raw or b"{}")
        except ValueError:
            parsed = {"raw": raw.decode("utf-8", "replace")[:200]}
        return exc.code, parsed, dict(exc.headers)


def sse_frames(raw):
    frames, data = [], []
    for line in raw.splitlines():
        line = line.rstrip("\r")
        if line == "":
            if data:
                try:
                    frames.append(json.loads("\n".join(data)))
                except ValueError:
                    pass
                data = []
            continue
        if line.startswith("data:"):
            data.append(line[5:].lstrip(" "))
    if data:
        try:
            frames.append(json.loads("\n".join(data)))
        except ValueError:
            pass
    return frames


def mcp_post(frame, session_id=None, timeout=60.0):
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    headers.update(auth())
    request = urllib.request.Request(
        f"https://127.0.0.1:{port}/mcp", data=json.dumps(frame).encode("utf-8"),
        headers=headers, method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        session = response.headers.get("Mcp-Session-Id") or session_id
        body = response.read().decode("utf-8", "replace")
        ctype = response.headers.get("Content-Type", "")
    if "text/event-stream" in ctype:
        return sse_frames(body), session
    return ([json.loads(body)] if body.strip() else []), session


t_spawn = time.monotonic()
relay_proc = None
proc = subprocess.Popen(
    [sys.executable, "-m", "daecore.cli", "serve", "--host", "127.0.0.1",
     "--port", str(port)],
    stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
)
try:
    record = read_record()
    out["pidfile_schema"] = record.get("schema")
    out["pidfile_state"] = record.get("state")
    out['tls_certificate_present'] = bool(record.get('tls_certificate'))
    if os.name == 'nt' or sys.platform.startswith('linux'):
        from daecore.relay_support.processes import process_start_token
        assert record.get('process_start_token') == process_start_token(record['pid'])
        assert record['process_start_token'], 'daemon published no native process identity'
    token = record.get("attach_token")
    out["token_present"] = bool(token)
    out["t_pidfile"] = round(time.monotonic() - t_spawn, 3)

    # The boundary is authenticated: no token and a wrong token are refused.
    status, body, _ = http("/attach/ready", {"wait_sec": 1})
    out["ready_without_token_status"] = status
    status, body, _ = http(
        "/attach/ready", {"wait_sec": 1}, headers={"Authorization": "Bearer wrong"},
    )
    out["ready_wrong_token_status"] = status

    from daecore.relay_support.identity import acquire_ticket_detail
    from daecore.relay_support.protocol import ticket_header

    def auth():
        # Every request needs its own single-use ticket minted through the
        # daemon's challenge; the raw secret never crosses the socket.
        ticket = acquire_ticket_detail("127.0.0.1", port, token, timeout=5.0)[0]
        assert ticket is not None, "daemon did not answer the credential challenge"
        return ticket_header(ticket)
    status, body, _ = http("/attach/ready", {"wait_sec": 55}, headers=auth())
    out["ready_status"] = status
    out["readiness"] = body.get("readiness")
    out["t_ready"] = round(time.monotonic() - t_spawn, 3)

    if scenario == "cold_start":
        session = None
        frames, session = mcp_post({
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "demand-drill", "version": "0"},
            },
        }, session)
        assert any(f.get("id") == 1 and "result" in f for f in frames), frames
        mcp_post({
            "jsonrpc": "2.0", "method": "notifications/initialized",
        }, session)
        out["t_initialized"] = round(time.monotonic() - t_spawn, 3)
        attempts = 0
        first_error = None
        for attempt in range(1, 4):
            attempts = attempt
            frames, session = mcp_post({
                "jsonrpc": "2.0", "id": 100 + attempt, "method": "tools/call",
                "params": {"name": "recent_context", "arguments": {}},
            }, session)
            reply = next(
                (f for f in frames if f.get("id") == 100 + attempt), None,
            )
            assert reply is not None, frames
            if "result" in reply and not reply["result"].get("isError"):
                break
            first_error = first_error or reply
            time.sleep(0.5)
        out["first_recall_attempts"] = attempts
        out["first_recall_error"] = first_error
        out["t_first_recall"] = round(time.monotonic() - t_spawn, 3)
        status, health, _ = http("/health", method="GET", headers=auth())
        out["health_attachments"] = (health or {}).get("attachments")
        out["health_readiness"] = (health or {}).get("readiness")
        # No lease is held and the requests finished: the fixed grace must
        # end this daemon on its own.
        t_detach = time.monotonic()
        exited = wait_until(lambda: proc.poll() is not None, 65, interval=0.25)
        out["daemon_exited"] = exited
        out["exit_code"] = proc.poll()
        out["t_shutdown_after_last_work"] = round(time.monotonic() - t_detach, 3)
        out["pidfile_removed"] = not pidfile.exists()
        out["port_released"] = not tcp_alive()

    elif scenario == "lease_holds":
        status, lease, _ = http(
            "/attach", {"kind": "conversation", "holder": "drill"}, headers=auth(),
        )
        assert status == 200, (status, lease)
        attachment_id = lease["attachment_id"]
        out["lease_expires_in"] = lease["expires_in_sec"]
        status, health, _ = http("/health", method="GET", headers=auth())
        out["held_counts"] = health["attachments"]["attachments"]
        # Survive well past the 30s grace, renewing at half the lease's 30s
        # lifetime so a slow renewal still lands before it expires.
        out["renew_statuses"] = []
        for _ in range(2):
            time.sleep(15)
            status, _renewed, _ = http(
                "/attach/renew", {"attachment_id": attachment_id}, headers=auth(),
            )
            out["renew_statuses"].append(status)
        time.sleep(15)
        out["alive_past_grace"] = proc.poll() is None and tcp_alive()
        # Release; reconnect mid-grace must cancel the pending shutdown.
        status, released, _ = http(
            "/attach/release", {"attachment_id": attachment_id}, headers=auth(),
        )
        out["released"] = released.get("released")
        time.sleep(10)
        status, lease2, _ = http(
            "/attach", {"kind": "conversation", "holder": "reconnected-drill"},
            headers=auth(),
        )
        out["reacquire_status"] = status
        # Check 10 s past the grace the reconnect cancelled, renewing the new
        # lease halfway so its own expiry cannot arm a fresh grace.
        time.sleep(15)
        status, _renewed2, _ = http(
            "/attach/renew", {"attachment_id": lease2["attachment_id"]},
            headers=auth(),
        )
        out["renew2_status"] = status
        time.sleep(15)
        out["alive_after_reconnect_cancels_grace"] = (
            proc.poll() is None and tcp_alive()
        )
        status, _released2, _ = http(
            "/attach/release", {"attachment_id": lease2["attachment_id"]},
            headers=auth(),
        )
        exited = wait_until(lambda: proc.poll() is not None, 65, interval=0.25)
        out["daemon_exited_after_final_release"] = exited
        out["exit_code"] = proc.poll()

    elif scenario == "relay_holds":
        source_root = Path(os.environ["PYTHONPATH"].split(os.pathsep)[0])
        relay_script = source_root / "daecore" / "relay.py"
        relay_proc = subprocess.Popen(
            [sys.executable, str(relay_script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        def relay_attached():
            try:
                status, health, _ = http("/health", method="GET", headers=auth(), timeout=2)
                return (
                    status == 200
                    and health["attachments"]["attachments"]["conversation"] == 1
                )
            except Exception:
                return False

        out["relay_attached"] = wait_until(relay_attached, 15)
        time.sleep(35)
        out["alive_while_stdio_open"] = proc.poll() is None and tcp_alive()
        assert relay_proc.stdin is not None
        relay_proc.stdin.close()
        relay_proc.wait(timeout=15)
        out["relay_exit_code"] = relay_proc.returncode
        if relay_proc.stderr is not None:
            out["relay_stderr_tail"] = relay_proc.stderr.read()[-2000:]
        exited = wait_until(lambda: proc.poll() is not None, 65, interval=0.25)
        out["daemon_exited_after_stdio_close"] = exited
        out["exit_code"] = proc.poll()

    elif scenario == "keep_running":
        time.sleep(45)
        out["alive_past_grace"] = proc.poll() is None and tcp_alive()
        status, health, _ = http("/health", method="GET", headers=auth())
        out["keep_running_flag"] = health["attachments"]["keep_running"]
        # A planned replacement still drains a resident daemon and the drain
        # advertises itself in the pidfile without losing identity fields.
        status, drained, _ = http("/admin/replace", {}, headers=auth())
        out["replace_status"] = status
        out["drain_state"] = drained.get("state")
        record = read_record()
        out["pidfile_state_after_drain"] = record.get("state")
        out["pidfile_port_after_drain"] = record.get("port")

    elif scenario == "stop_request":
        # The caller holds a drain and then asks the daemon to exit. Nothing
        # here signals the process, so only the daemon itself can end it.
        status, _drained, _ = http("/admin/replace", {}, headers=auth())
        out["replace_status"] = status
        status, body, _ = http("/admin/exit", {}, headers=auth())
        out["exit_status"] = status
        out["exit_state"] = body.get("state")
        out["daemon_exited"] = wait_until(lambda: proc.poll() is not None, 45, interval=0.25)
        out["exit_code"] = proc.poll()
        out["pidfile_removed"] = not pidfile.exists()

    elif scenario == "crash_expiry":
        status, lease, _ = http(
            "/attach", {"kind": "conversation", "holder": "crashy"}, headers=auth(),
        )
        assert status == 200, (status, lease)
        out["lease_expires_in"] = lease["expires_in_sec"]
        # Never renew: the client "crashed". TTL (30s) + grace (30s) + margin.
        t_crash = time.monotonic()
        exited = wait_until(lambda: proc.poll() is not None, 110, interval=0.5)
        out["daemon_exited"] = exited
        out["exit_code"] = proc.poll()
        out["t_expiry_shutdown"] = round(time.monotonic() - t_crash, 3)

    else:
        raise AssertionError(f"unknown scenario {scenario!r}")
finally:
    if relay_proc is not None and relay_proc.poll() is None:
        relay_proc.kill()
        relay_proc.wait(timeout=15)
    if proc.poll() is None:
        proc.kill()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass
    stderr_tail = ""
    if proc.stderr is not None:
        try:
            stderr_tail = proc.stderr.read()[-2000:]
        except Exception:
            pass
    out["daemon_stderr_tail"] = stderr_tail
    out["orphan_free"] = proc.poll() is not None and not tcp_alive()

print("RESULT " + json.dumps(out))
'''


def _run(tmp_path: Path, scenario: str, *, timeout: float = 240.0) -> dict:
    home = tmp_path / 'home'
    done = run_driver(_DRIVER, home, scenario, timeout=timeout, starts_service=True)
    assert done.returncode == 0, describe(done)
    for line in done.stdout.splitlines():
        if line.startswith('RESULT '):
            return json.loads(line[len('RESULT '):])
    raise AssertionError(f'driver emitted no result:\n{describe(done)}')


def _assert_boundary(result: dict) -> None:
    assert result['pidfile_schema'] == PIDFILE_SCHEMA, result
    assert result['token_present'] is True, result
    assert result['tls_certificate_present'] is True, result
    # A bound TCP port is not the boundary: unauthenticated and
    # wrong-token waits are refused.
    assert result['ready_without_token_status'] == 401, result
    assert result['ready_wrong_token_status'] == 401, result
    assert result['ready_status'] == 200, result
    readiness = result['readiness']
    assert readiness['phase'] == 'ready', result
    # These isolated homes never prepared models; the installed posture is
    # model-free and readiness says so instead of downloading anything.
    assert readiness['posture'] == 'model-free', result


def test_cold_start_first_recall_succeeds_without_retry_then_final_detach(tmp_path):
    result = _run(tmp_path, 'cold_start')
    _assert_boundary(result)
    assert result['first_recall_attempts'] == 1, result
    assert result['first_recall_error'] is None, result
    health_attachments = result['health_attachments']
    assert health_attachments is not None, result
    assert health_attachments['keep_running'] is False, result
    assert result['health_readiness']['phase'] == 'ready', result
    # Final detach: the fixed 30s grace plus drain, with margin for the
    # process to unwind — never a lingering daemon, never a stale pidfile.
    assert result['daemon_exited'] is True, result
    assert result['exit_code'] == 0, result
    assert 25.0 <= result['t_shutdown_after_last_work'] <= 65.0, result
    assert result['pidfile_removed'] is True, result
    assert result['port_released'] is True, result
    assert 'final-detach' in result['daemon_stderr_tail'], result
    assert result['orphan_free'] is True, result


def test_renewable_lease_holds_past_grace_and_reconnect_cancels_shutdown(tmp_path):
    result = _run(tmp_path, 'lease_holds', timeout=300.0)
    _assert_boundary(result)
    assert result['held_counts']['conversation'] == 1, result
    assert result['renew_statuses'] == [200, 200], result
    assert result['alive_past_grace'] is True, result
    assert result['released'] is True, result
    assert result['reacquire_status'] == 200, result
    assert result['renew2_status'] == 200, result
    assert result['alive_after_reconnect_cancels_grace'] is True, result
    assert result['daemon_exited_after_final_release'] is True, result
    assert result['exit_code'] == 0, result
    assert result['orphan_free'] is True, result


def test_shipped_stdio_relay_holds_until_its_pipe_closes(tmp_path):

    result = _run(tmp_path, 'relay_holds', timeout=180.0)
    _assert_boundary(result)
    assert result['relay_attached'] is True, json.dumps(result, indent=2)
    assert result['alive_while_stdio_open'] is True, result
    assert result['relay_exit_code'] == 0, result
    assert result['daemon_exited_after_stdio_close'] is True, result
    assert result['exit_code'] == 0, result
    assert result['orphan_free'] is True, result


def test_keep_running_suppresses_final_detach_and_drain_still_applies(tmp_path):
    result = _run(tmp_path, 'keep_running')
    _assert_boundary(result)
    assert result['alive_past_grace'] is True, result
    assert result['keep_running_flag'] is True, result
    assert result['replace_status'] == 200, result
    assert result['drain_state'] in ('drained', 'forced'), result
    assert result['pidfile_state_after_drain'] == 'draining', result
    # The drain transition preserved identity fields.
    assert result['pidfile_port_after_drain'] == result['port'], result


def test_a_stop_request_ends_a_drained_daemon_without_a_signal(tmp_path):
    result = _run(tmp_path, 'stop_request')
    _assert_boundary(result)
    assert result['replace_status'] == 200, result
    assert result['exit_status'] == 202, result
    assert result['exit_state'] == 'exiting', result
    # macOS cannot pin a PID, so this self-exit is how Daecore stops its daemon there.
    assert result['daemon_exited'] is True, result
    assert result['exit_code'] == 0, result
    assert result['pidfile_removed'] is True, result
    assert result['orphan_free'] is True, result


def test_crashed_client_lease_expires_and_daemon_shuts_down(tmp_path):
    result = _run(tmp_path, 'crash_expiry', timeout=300.0)
    _assert_boundary(result)
    # TTL (30s) then grace (30s): shutdown lands in that band, with unwind
    # margin — and never before the lease could have expired.
    assert result['daemon_exited'] is True, result
    assert result['exit_code'] == 0, result
    assert 50.0 <= result['t_expiry_shutdown'] <= 110.0, result
    assert result['orphan_free'] is True, result


_NO_SPAWN_DRIVER = r'''
import json, socket, subprocess, sys, time
from pathlib import Path

home = Path(sys.argv[1])
home.mkdir(parents=True, exist_ok=True)
(home / "daecore.toml").write_text("schema_version = 2\n", encoding="utf-8")
out = {"commands": {}}
for label, argv in (
    ("version", ["--version"]),
    ("status", ["status"]),
    ("search", ["search", "anything"]),
):
    done = subprocess.run(
        [sys.executable, "-m", "daecore.cli", *argv],
        capture_output=True, text=True, timeout=120,
    )
    out["commands"][label] = {
        "exit": done.returncode,
        "pidfile_after": (home / "daemon.pid").exists(),
    }
deadline = time.monotonic() + 65
while (home / "daemon.pid").exists() and time.monotonic() < deadline:
    time.sleep(0.1)
out["search_daemon_stopped"] = not (home / "daemon.pid").exists()
print("RESULT " + json.dumps(out))
'''


def test_model_free_commands_respect_the_daemon_demand_boundary(tmp_path):
    """Inspection stays offline; daemon-backed search starts then releases."""
    home = tmp_path / 'home'
    done = run_driver(_NO_SPAWN_DRIVER, home, timeout=240.0, starts_service=True)
    assert done.returncode == 0, describe(done)
    payload = None
    for line in done.stdout.splitlines():
        if line.startswith('RESULT '):
            payload = json.loads(line[len('RESULT '):])
    assert payload is not None, describe(done)
    assert payload['commands']['version'] == {
        'exit': 0, 'pidfile_after': False,
    }, payload
    assert payload['commands']['status'] == {
        'exit': 0, 'pidfile_after': False,
    }, payload
    assert payload['commands']['search'] == {
        'exit': 0, 'pidfile_after': True,
    }, payload
    assert payload['search_daemon_stopped'] is True, payload
