"""The MCP host uses only stdio, the published process environment and process exit."""
from __future__ import annotations

import json
import os
import queue
import shlex
import subprocess
import sys
import threading
from contextlib import contextmanager
from pathlib import Path

from tests._helpers.processes import kill_process_tree

WAIT = 20  # Deadlock guard, never a performance assertion.


def result(rid, value):
    return {'jsonrpc': '2.0', 'id': rid, 'result': value}


def service_command(folder: Path, script: Path) -> Path:
    """A `daecore` command that runs the script, for a relay that starts its own service."""
    folder.mkdir(exist_ok=True)
    words = [sys.executable, str(script)]
    command = folder / ('daecore.cmd' if os.name == 'nt' else 'daecore')
    if os.name == 'nt':
        command.write_text(f'@{subprocess.list2cmdline(words)} %*\n', encoding='utf-8')
    else:
        command.write_text(f'#!/bin/sh\nexec {shlex.join(words)} "$@"\n', encoding='utf-8')
        command.chmod(0o700)
    return command


class Host:
    def __init__(self, process):
        self.process = process
        self.frames = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        for line in self.process.stdout:
            self.frames.put(line)
        self.frames.put(None)

    def raw(self, data: bytes):
        self.process.stdin.write(data)
        self.process.stdin.flush()

    def send(self, method, rid=None, **params):
        frame = {'jsonrpc': '2.0', 'method': method, 'params': params}
        if rid is not None:
            frame['id'] = rid
        self.raw(json.dumps(frame, ensure_ascii=False).encode('utf-8') + b'\n')

    def read(self, wait=WAIT):
        try:
            line = self.frames.get(timeout=wait)
        except queue.Empty:
            raise AssertionError(f'No reply, relay exit status {self.process.poll()}') from None
        assert line is not None, 'Relay closed stdout instead of answering'
        assert line.endswith(b'\n')
        return json.loads(line.decode('utf-8'))

    def call(self, method, rid, **params):
        self.send(method, rid, **params)
        response = self.read()
        assert type(response.get('id')) is type(rid) and response['id'] == rid, response
        return response


class Relay:
    def __init__(self, command, root: Path):
        self.command = command
        self.home = root / 'installation'
        self.home.mkdir(mode=0o700)
        self.workspace = root / 'project \u03b2'
        self.workspace.mkdir()

    def environment(self, url=None):
        # The command is absolute. A broken candidate must not discover a
        # developer's installed launcher while trying to recover a test peer.
        env = {**os.environ, 'DAECORE_HOME': str(self.home), 'PATH': str(self.home),
               'DAECORE_LAUNCHER_SPAWN_BUDGET_SEC': '0'}
        for key in ('DAECORE_DAEMON_URL', 'DAECORE_CLIENT_NAME', 'DAECORE_CLI'):
            env.pop(key, None)
        if url is not None:
            env['DAECORE_DAEMON_URL'] = url
        return env

    @contextmanager
    def connect(self, *, url=None, cwd=None, client=None, exit_code=0, use_pointer=False, command=None, broker=False,
                env=None):
        env = dict(env) if env is not None else self.environment(url)
        if broker and os.name == 'nt':
            # A cold start inside a Windows job requires the system broker.
            # Keep the user's installed Daecore and other PATH entries hidden.
            env['PATH'] = str(Path(os.environ['SystemRoot']) / 'System32' / 'WindowsPowerShell' / 'v1.0')
        if use_pointer:
            env.pop('DAECORE_HOME')
        if client is not None:
            env['DAECORE_CLIENT_NAME'] = client
        with (self.home / 'relay.stderr').open('a+b') as log:
            offset = log.tell()
            child = subprocess.Popen(
                command or self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                cwd=cwd or self.workspace, env=env,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0,
            )
            try:
                host = Host(child)
                yield host
                child.stdin.close()
                assert child.wait(timeout=WAIT) == exit_code
                host.reader.join(WAIT)
                assert not host.reader.is_alive()
                assert host.frames.get_nowait() is None, 'Unexpected or duplicate relay output'
            finally:
                if child.poll() is None:
                    kill_process_tree(child)
                if not child.stdin.closed:
                    child.stdin.close()
                child.stdout.close()
                log.seek(offset)
                self.diagnostics = log.read().decode('utf-8', errors='replace')
