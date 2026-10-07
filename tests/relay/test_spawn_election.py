"""Real process races at the native-free relay's spawn boundary."""
from __future__ import annotations

import contextlib
import errno
import json
import os
import socket
import subprocess
import sys
import time

import pytest

from daecore.daemon import process_control
from tests._helpers.processes import kill_process_tree
from tests.relay._support import RELAY_FILE, load_relay

_LOAD = r'''
import contextlib, importlib.util, json, os, sys, time
from pathlib import Path
root = Path(os.environ['RELAY_TEST_ROOT'])
spec = importlib.util.spec_from_file_location('isolated_relay', os.environ['RELAY_TEST_SOURCE'])
relay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relay)
def wait_file(name):
    deadline = time.monotonic() + 30
    while not (root / name).exists():
        if time.monotonic() >= deadline:
            raise TimeoutError(name)
        time.sleep(.01)
'''

_RELAY = _LOAD + r'''
# Keep test children in the test runner's job. This exercises real process
# election and attachment; WMI escape and host-job survival are separate gates.
import subprocess
if os.name == 'nt':
    subprocess.CREATE_BREAKAWAY_FROM_JOB = 0
relay._windows_process_in_job = lambda: False
relay._daecore_serve_commands = lambda _selection: [[sys.executable, str(root / 'standin.py')]]
election = relay.daemon_spawn_election
@contextlib.contextmanager
def observe(home):
    with election(home) as elected:
        if not elected:
            (root / ('waiting-' + str(os.getpid()))).touch()
        yield elected
relay.daemon_spawn_election = observe
(root / ('arrived-' + str(os.getpid()))).touch()
wait_file('begin')
port = int(os.environ['RELAY_TEST_PORT'])
assert relay._maybe_spawn_daemon('127.0.0.1', port, 20)
credentials = relay._attachment_credentials('127.0.0.1', port)
assert credentials is not None
status, body = relay._post_attachment(*credentials[:2], '/attach', credentials[2],
                                     {'kind': 'conversation'}, timeout=2)
assert status == 200 and body['attachment_id']
print(json.dumps({'relay': os.getpid(), 'daemon': relay._read_pidfile()['pid']}), flush=True)
'''

_DAEMON = _LOAD + r'''
from http.server import BaseHTTPRequestHandler, HTTPServer
pid = os.getpid()
(root / ('started-' + str(pid))).write_text(str(os.getppid()), encoding='utf-8')
wait_file('release-daemon')
# The stand-in's lifetime lock makes the accepted parent-death residual
# observable: an extra child may start, but it must yield to one server.
fd = os.open(root / 'standin.lock', os.O_RDWR | os.O_CREAT, 0o600)
try:
    if os.name == 'nt':
        import msvcrt
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
except OSError:
    relay.publish_spawn_outcome('peer-startup')
    sys.exit(0)
secret = 'isolated-attachment-secret'
spent = set()
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def send(self, status, payload):
        body = json.dumps(payload).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        self.send(200, {'pid': pid, 'version': 'test', 'drain': {}})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path == '/attach/challenge':
            answer = relay.challenge_answer(secret, body['nonce'], relay.challenge_bucket(time.monotonic()))
            self.send(200, {'nonce': answer})
            return
        ticket = relay.parse_ticket(self.headers.get('Authorization', '').removeprefix('Bearer '))
        if ticket is None:
            self.send(401, {})
            return
        nonce, answer, mac = ticket
        if (not relay.challenge_answer_matches(secret, nonce, answer)
                or not relay.proof_matches(relay.client_ticket_mac(secret, nonce, answer), mac)
                or mac in spent):
            self.send(401, {})
            return
        spent.add(mac)
        attachment = str(len(spent))
        (root / ('attached-' + attachment)).touch()
        self.send(200, {'attachment_id': attachment})
port = int(os.environ['RELAY_TEST_PORT'])
server = HTTPServer(('127.0.0.1', port), Handler)
server.timeout = .1
home = relay.daecore_home()
home.mkdir(exist_ok=True)
temporary = home / 'publication.tmp'
temporary.write_text(json.dumps({'schema': 2, 'state': 'running', 'pid': pid,
    'process_start_token': relay.process_start_token(pid),
    'host': '127.0.0.1', 'port': port, 'attach_token': secret}), encoding='utf-8')
os.replace(temporary, home / 'daemon.pid')
(root / ('serving-' + str(pid))).touch()
try:
    deadline = time.monotonic() + 30
    while not (root / 'stop').exists() and time.monotonic() < deadline:
        server.handle_request()
finally:
    server.server_close()
    os.close(fd)
'''


def _wait_for(predicate, timeout=15):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(.02)
    assert predicate(), 'processes did not reach the expected boundary'


def _flags():
    return {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}


@contextlib.contextmanager
def _race(tmp_path, count):
    root = tmp_path
    (root / 'relay_worker.py').write_text(_RELAY, encoding='utf-8')
    (root / 'standin.py').write_text(_DAEMON, encoding='utf-8')
    with socket.socket() as reserved:
        reserved.bind(('127.0.0.1', 0))
        port = reserved.getsockname()[1]
    env = dict(os.environ)
    env.update({
        'DAECORE_HOME': str(root / 'home'),
        'LOCALAPPDATA': str(root / 'control'),
        'XDG_RUNTIME_DIR': str(root / 'control'),
        'XDG_STATE_HOME': str(root / 'state'),
        'RELAY_TEST_ROOT': str(root),
        'RELAY_TEST_SOURCE': str(RELAY_FILE),
        'RELAY_TEST_PORT': str(port),
    })
    processes = []
    try:
        for _ in range(count):
            processes.append(subprocess.Popen(
                [getattr(sys, '_base_executable', sys.executable), '-B', str(root / 'relay_worker.py')], env=env,
                cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, **_flags(),
            ))
        _wait_for(lambda: len(list(root.glob('arrived-*'))) == count)
        (root / 'begin').touch()
        yield processes
    finally:
        (root / 'release-daemon').touch()
        (root / 'stop').touch()
        for process in processes:
            if process.poll() is None:
                kill_process_tree(process)
            else:
                process.wait()
            if process.stdout:
                process.stdout.close()
            if process.stderr:
                process.stderr.close()
        # A relay may have exited before its detached stand-in. These are
        # only PIDs recorded by this fixture; verify the script before cleanup.
        import psutil

        for record in root.glob('started-*'):
            try:
                process = psutil.Process(int(record.name.removeprefix('started-')))
                if str(root / 'standin.py') in process.cmdline():
                    try:
                        process.wait(timeout=3)
                    except psutil.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=3)
            except psutil.NoSuchProcess:
                pass


def test_independent_relays_elect_one_start_and_all_attach(tmp_path):
    count = 6
    with _race(tmp_path, count) as processes:
        _wait_for(lambda: len(list(tmp_path.glob('started-*'))) == 1)
        _wait_for(lambda: len(list(tmp_path.glob('waiting-*'))) == count - 1)
        assert len(list(tmp_path.glob('started-*'))) == 1
        (tmp_path / 'release-daemon').touch()
        results = []
        for process in processes:
            out, err = process.communicate(timeout=20)
            assert process.returncode == 0, err
            results.append(json.loads(out))
        assert len({result['daemon'] for result in results}) == 1
        assert len(list(tmp_path.glob('started-*'))) == 1
        assert len(list(tmp_path.glob('attached-*'))) == count
        assert len(list(tmp_path.glob('serving-*'))) == 1


def test_elected_relay_death_after_launch_leaves_one_serving_daemon(tmp_path):
    with _race(tmp_path, 2) as processes:
        _wait_for(lambda: len(list(tmp_path.glob('started-*'))) == 1)
        _wait_for(lambda: len(list(tmp_path.glob('waiting-*'))) == 1)
        waiter_pid = int(next(tmp_path.glob('waiting-*')).name.removeprefix('waiting-'))
        leader = next(process for process in processes if process.pid != waiter_pid)
        # Kill only the relay, leaving its already-created child to compete.
        leader.kill()
        leader.wait(timeout=5)
        _wait_for(lambda: len(list(tmp_path.glob('started-*'))) == 2)
        (tmp_path / 'release-daemon').touch()
        waiter = next(process for process in processes if process.pid == waiter_pid)
        out, err = waiter.communicate(timeout=20)
        assert waiter.returncode == 0, err
        assert json.loads(out)['daemon']
        assert len(list(tmp_path.glob('serving-*'))) == 1


def test_relay_and_process_control_share_the_same_lock_in_both_directions():
    relay = load_relay()
    with process_control.spawn_lock(timeout_sec=.1) as held:
        assert held
        with relay.daemon_spawn_election(relay.daecore_home()) as elected:
            assert not elected
    with relay.daemon_spawn_election(relay.daecore_home()) as elected:
        assert elected
        with process_control.spawn_lock(timeout_sec=.01) as held:
            assert not held


def test_losing_relay_never_probes_the_lifecycle_lock(monkeypatch):
    relay = load_relay()
    monkeypatch.setattr(relay, '_local_daemon_identity', lambda *_a: False)
    monkeypatch.setattr(relay, '_native_lifecycle_spawn_refusal', lambda: pytest.fail('observer took lifecycle lock'))
    monkeypatch.setattr(relay, 'spawn_daemon_process', lambda *_a, **_k: pytest.fail('loser spawned'))
    with process_control.spawn_lock(timeout_sec=.1) as held:
        assert held
        assert not relay._maybe_spawn_daemon('127.0.0.1', 1234, .03)


def test_election_io_failure_never_authorizes_spawn(monkeypatch):
    relay = load_relay()

    @contextlib.contextmanager
    def broken(_home):
        raise OSError(errno.EIO, 'cannot lock filesystem')
        yield

    monkeypatch.setattr(relay, 'daemon_spawn_election', broken)
    monkeypatch.setattr(relay, '_spawn_elected_daemon', lambda *_a, **_k: pytest.fail('unguarded spawn'))
    assert not relay._maybe_spawn_daemon('127.0.0.1', 1234, .1)


@pytest.mark.parametrize('timeout', [float('inf'), 1e100], ids=['infinite', 'beyond-lock-range'])
def test_an_unwaitable_spawn_budget_does_not_overflow_the_election_wait(monkeypatch, timeout):
    """An infinite DAECORE_SPAWN_TIMEOUT used to raise from the election lock at cold start."""
    relay = load_relay()
    monkeypatch.setattr(relay, '_native_uninstall_spawn_refusal', lambda: {'reason': 'uninstalled'})
    assert relay._maybe_spawn_daemon('127.0.0.1', 1234, timeout) is False
