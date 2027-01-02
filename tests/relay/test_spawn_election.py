"""Real process races at the native-free relay's spawn boundary."""
from __future__ import annotations

import contextlib
import datetime
import errno
import importlib
import json
import os
import socket
import subprocess
import sys
import time

import psutil
import pytest

from daecore.daemon import spawning
from daecore.relay_support import spawn_tracking, startup
from tests._helpers.held_files import move_when_free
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
def observe(home, port):
    with election(home, port) as elected:
        if not elected:
            with (root / ('waiting-' + str(os.getpid()))).open('a') as turns:
                turns.write('.')
        yield elected
relay.daemon_spawn_election = observe
(root / ('arrived-' + str(os.getpid()))).touch()
wait_file('begin')
port = int(os.environ['RELAY_TEST_PORT'])
wait = float(os.environ['RELAY_TEST_WAIT'])
while not relay.maybe_spawn_daemon('127.0.0.1', port, wait):
    # Only a test that gives the relay a short time lets it connect again.
    assert wait < 20
    with (root / 'gave-up').open('a') as turns:
        turns.write('.')
# Like the relay's lease loop, retry while the shared stand-in is busy
# answering the other relays' health and attach requests.
deadline = time.monotonic() + 20
credentials = relay.attachment_credentials('127.0.0.1', port, timeout=2)
while credentials is None and time.monotonic() < deadline:
    time.sleep(.05)
    credentials = relay.attachment_credentials('127.0.0.1', port, timeout=2)
assert credentials is not None
from urllib.request import Request
headers = relay.credential_header(*credentials, timeout=2)
assert headers
request = Request(relay.http_url(*credentials[:2], '/attach'), data=b'{"kind":"conversation"}', headers=headers)
with relay.urlopen(request, timeout=2) as response:
    assert response.status == 200 and json.loads(response.read())['attachment_id']
print(json.dumps({'relay': os.getpid(), 'daemon': relay._read_pidfile_record()['fields']['pid']}), flush=True)
'''

_DAEMON = _LOAD + r'''
from http.server import BaseHTTPRequestHandler, HTTPServer
pid = os.getpid()
(root / ('started-' + str(pid))).write_text(str(os.getppid()), encoding='utf-8')
wait_file('release-daemon')
# As the service's own lock does, this one lets a single stand-in serve.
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
import ssl
context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
context.minimum_version = ssl.TLSVersion.TLSv1_3
context.load_cert_chain(root / 'certificate.pem', root / 'key.pem')
server.socket = context.wrap_socket(server.socket, server_side=True)
server.timeout = .1
home = relay.daecore_home()
home.mkdir(exist_ok=True)
temporary = home / 'publication.tmp'
temporary.write_text(json.dumps({'schema': 3, 'state': 'running', 'pid': pid,
    'tls_certificate': (root / 'certificate.pem').read_text(),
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
def _race(tmp_path, count, *, wait=20):
    from daecore.daemon.tls import generate_identity
    from daecore.private_files import open_private

    root = tmp_path
    certificate, key = generate_identity()
    for name, payload in (('certificate.pem', certificate.encode('ascii')), ('key.pem', key)):
        with os.fdopen(open_private(root / name), 'wb') as target:
            target.write(payload)
    (root / 'home').mkdir()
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
        'RELAY_TEST_WAIT': str(wait),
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


@pytest.mark.parametrize('start', ['goes on', 'crashes', 'hangs'])
def test_a_start_outlives_its_relay_until_it_ends_or_its_time_is_over(tmp_path, start):
    def starts():
        return {int(path.name.removeprefix('started-')) for path in tmp_path.glob('started-*')}

    with _race(tmp_path, 2) as processes:
        _wait_for(lambda: len(starts()) == 1)
        _wait_for(lambda: len(list(tmp_path.glob('waiting-*'))) == 1)
        [first], turns = starts(), next(tmp_path.glob('waiting-*'))
        waiter_pid = int(turns.name.removeprefix('waiting-'))
        leader, waiter = sorted(processes, key=lambda process: process.pid == waiter_pid)
        # Kill only the relay. Its child goes on by itself.
        leader.kill()
        leader.wait(timeout=5)
        seen = turns.stat().st_size
        _wait_for(lambda: turns.stat().st_size >= seen + 5)
        assert starts() == {first}, 'the waiting relay replaced a running start'
        if start == 'crashes':
            psutil.Process(first).kill()
        elif start == 'hangs':
            _let_the_time_of_the_start_run_out(tmp_path)
        if start != 'goes on':
            _wait_for(lambda: len(starts()) == 2)
        (tmp_path / 'release-daemon').touch()
        out, err = waiter.communicate(timeout=20)
        assert waiter.returncode == 0, err
        served = json.loads(out)['daemon']
        assert (served == first) is (start == 'goes on')
        assert [path.name for path in tmp_path.glob('serving-*')] == [f'serving-{served}']
        assert not list(tmp_path.rglob('spawn-pending.json')), 'the finished start kept its record'


@pytest.mark.parametrize('start', ['goes on', 'hangs'])
def test_a_start_slower_than_one_wait_goes_on_and_is_joined(tmp_path, start):
    """If the relay stopped a slow start, every new connection would start from the beginning and never get through."""
    def starts():
        return {int(path.name.removeprefix('started-')) for path in tmp_path.glob('started-*')}

    gave_up = tmp_path / 'gave-up'
    with _race(tmp_path, 1, wait=.5) as [relay]:
        _wait_for(lambda: gave_up.exists() and gave_up.stat().st_size >= 3)
        [first] = starts()
        assert psutil.Process(first).is_running(), 'the relay stopped a start that still worked'
        if start == 'hangs':
            _let_the_time_of_the_start_run_out(tmp_path)
            _wait_for(lambda: len(starts()) == 2)
        (tmp_path / 'release-daemon').touch()
        out, err = relay.communicate(timeout=20)
        assert relay.returncode == 0, err
        assert (json.loads(out)['daemon'] == first) is (start == 'goes on')
        assert len(starts()) == (1 if start == 'goes on' else 2)
        assert not list(tmp_path.rglob('spawn-pending.json')), 'the finished start kept its record'


def _let_the_time_of_the_start_run_out(root):
    [path] = root.rglob('spawn-pending.json')
    record = json.loads(path.read_text())
    aged = path.with_suffix('.aged')
    aged.write_text(json.dumps({**record, 'written_at': record['written_at'] - record['ready_within_sec']}))
    move_when_free(aged, path)


def test_relay_and_package_share_the_same_lock_in_both_directions():
    relay = load_relay()
    with spawning.spawn_lock(timeout_sec=.1) as held:
        assert held
        with relay.daemon_spawn_election(relay.daecore_home()) as elected:
            assert not elected
    with relay.daemon_spawn_election(relay.daecore_home()) as elected:
        assert elected
        with spawning.spawn_lock(timeout_sec=.01) as held:
            assert not held


def test_each_spawner_leaves_the_bytes_it_always_wrote():
    relay = load_relay()
    home = relay.daecore_home()
    path = relay.spawn_lock_path(home)
    # The relay records nothing, in a new file or over the package's record.
    with relay.daemon_spawn_election(home) as elected:
        assert elected
    assert path.read_bytes() == b''
    with spawning.spawn_lock(timeout_sec=.1) as held:
        assert held
    assert path.stat().st_size < 64, 'the record is written at the start of the file'
    record = path.read_bytes()
    pid, stamp, end = record.decode().split(os.linesep)
    assert (int(pid), end) == (os.getpid(), '')
    assert datetime.datetime.fromisoformat(stamp).utcoffset() == datetime.timedelta(0)
    with relay.daemon_spawn_election(home) as elected:
        assert elected
    assert path.read_bytes() == record


def test_a_refused_settlement_is_never_retried_as_contention(monkeypatch):
    relay = load_relay()
    attempts = []

    def refuse(_home, **_kwargs):
        # Settlement runs under the held lock: the relay cannot win meanwhile.
        with relay.daemon_spawn_election(relay.daecore_home()) as elected:
            attempts.append(elected)
        return False

    monkeypatch.setattr(spawn_tracking, 'settle_pending_spawn', refuse)
    with spawning.spawn_lock(timeout_sec=1.0) as held:
        assert held is False
    assert attempts == [False]


def test_only_contention_reads_as_a_lost_election(monkeypatch, tmp_path):
    platform_lock = importlib.import_module('msvcrt' if os.name == 'nt' else 'fcntl')
    refusals = iter([OSError(errno.EACCES, 'held'), OSError(errno.EIO, 'cannot lock filesystem')])

    def refuse(*_args):
        raise next(refusals)

    monkeypatch.setattr(platform_lock, 'locking' if os.name == 'nt' else 'flock', refuse)
    fd = os.open(tmp_path / 'spawn.lock', os.O_RDWR | os.O_CREAT)
    try:
        assert startup.take_spawn_lock(fd) is False
        with pytest.raises(OSError, match='cannot lock filesystem'):
            startup.take_spawn_lock(fd)
    finally:
        os.close(fd)


def test_a_record_fault_or_failed_settlement_releases_the_lock(monkeypatch, capsys):
    relay = load_relay()
    real_open, opened = os.fdopen, []

    class RecordFails:
        def __init__(self, handle):
            self.handle = handle

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def write(self, _text):
            raise OSError(errno.EIO, 'record unavailable')

    def keep(fd, mode, *args, **kwargs):
        handle = real_open(fd, mode, *args, **kwargs)
        if mode == 'r+':
            opened.append(handle)  # held here, so only an explicit close closes it
            return RecordFails(handle)
        return handle

    # The lock is already held when its record cannot be written.
    with monkeypatch.context() as patched:
        patched.setattr(os, 'fdopen', keep)
        with spawning.spawn_lock(timeout_sec=1.0) as held:
            assert held is False
    assert 'cannot acquire spawn lock' in capsys.readouterr().err
    assert opened and all(handle.closed for handle in opened)
    with relay.daemon_spawn_election(relay.daecore_home()) as elected:
        assert elected

    def broken(_home, **_kwargs):
        raise RuntimeError('settlement failed')

    with monkeypatch.context() as patched:
        patched.setattr(spawn_tracking, 'settle_pending_spawn', broken)
        with pytest.raises(RuntimeError, match='settlement failed'), spawning.spawn_lock(timeout_sec=1.0):
            pass
    with relay.daemon_spawn_election(relay.daecore_home()) as elected:
        assert elected


def test_a_failing_close_never_replaces_the_election_outcome(monkeypatch):
    real_open = os.fdopen

    class CloseFails:
        def __init__(self, handle):
            self.handle = handle

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            self.close()

        def close(self):
            self.handle.close()
            raise OSError(errno.EIO, 'close failed')

    def spawn_lock_open(fd, mode, *args, **kwargs):
        handle = real_open(fd, mode, *args, **kwargs)
        return CloseFails(handle) if mode == 'r+' else handle

    monkeypatch.setattr(os, 'fdopen', spawn_lock_open)
    with spawning.spawn_lock(timeout_sec=1.0) as held:
        assert held is True


def test_losing_relay_never_probes_the_lifecycle_lock(monkeypatch):
    relay = load_relay()
    monkeypatch.setattr(relay, '_local_daemon_identity', lambda *_a: False)
    monkeypatch.setattr(relay, '_native_lifecycle_spawn_refusal', lambda: pytest.fail('observer took lifecycle lock'))
    monkeypatch.setattr(relay, 'spawn_daemon_process', lambda *_a, **_k: pytest.fail('loser spawned'))
    with spawning.spawn_lock(timeout_sec=.1) as held:
        assert held
        assert not relay.maybe_spawn_daemon('127.0.0.1', 1234, .03)


def test_election_io_failure_never_authorizes_spawn(monkeypatch):
    relay = load_relay()

    @contextlib.contextmanager
    def broken(*_args):
        raise OSError(errno.EIO, 'cannot lock filesystem')
        yield

    monkeypatch.setattr(relay, 'daemon_spawn_election', broken)
    monkeypatch.setattr(relay, '_spawn_elected_daemon', lambda *_a, **_k: pytest.fail('unguarded spawn'))
    assert not relay.maybe_spawn_daemon('127.0.0.1', 1234, .1)


@pytest.mark.parametrize('timeout', [float('inf'), 1e100], ids=['infinite', 'beyond-lock-range'])
def test_an_unwaitable_spawn_budget_does_not_overflow_the_election_wait(monkeypatch, timeout):
    """An infinite DAECORE_SPAWN_TIMEOUT used to raise from the election lock at cold start."""
    relay = load_relay()
    monkeypatch.setattr(relay, '_native_uninstall_spawn_refusal', lambda: {'reason': 'uninstalled'})
    assert relay.maybe_spawn_daemon('127.0.0.1', 1234, timeout) is False
