"""Watch for orphaned connections and readiness checks that stall a host."""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path
from threading import Event

import psutil

from tests._helpers.processes import kill_process_tree
from tests.relay.contract._peer import serving
from tests.relay.contract._process import WAIT, Host, result


def test_host_death_ends_relay_despite_an_inherited_open_pipe(relay):
    with serving(relay) as peer, (relay.home / 'relay.stderr').open('wb') as log:
        parent = subprocess.Popen(
            [sys._base_executable, '-I', str(Path(__file__).with_name('_parent.py')), *relay.command],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
            cwd=relay.workspace, env=relay.environment(peer.url),
        )
        host = Host(parent)
        try:
            assert host.call('tools/list', 1) == result(1, {'echo': 1})
            assert peer.current.acquired.wait(WAIT)
            children = psutil.Process(parent.pid).children()
            assert len(children) == 1
            # End just the immediate owner. Pytest still has stdin open.
            parent.terminate()
            parent.wait(timeout=WAIT)
            host.reader.join(WAIT)
            assert not host.reader.is_alive()
            assert host.frames.get_nowait() is None
            _, alive = psutil.wait_procs(children, timeout=WAIT)
            assert not alive
        finally:
            if parent.poll() is None:
                kill_process_tree(parent)
            parent.stdin.close()
            parent.stdout.close()


def test_lost_renewal_releases_then_recovers_without_a_host_request(relay):
    with serving(relay, ttl=9) as peer:
        peer.drop_renewal = True
        g = peer.current
        with relay.connect(url=peer.url) as host:
            assert g.acquired.wait(WAIT)
            g.acquired.clear()
            assert g.released.wait(WAIT)
            assert g.acquired.wait(WAIT)
            original, replacement = g.leases
            assert original != replacement and g.releases == [original]
            assert g.count() == 1
            assert host.call('tools/list', 1) == result(1, {'echo': 1})
        assert g.releases == g.leases and g.count() == 0


def test_failed_readiness_is_diagnostic_and_does_not_block_initialize(relay):
    started, finish = Event(), Event()

    def readiness():
        started.set()
        assert finish.wait(WAIT)
        return {'phase': 'failed', 'detail': 'fixture failure', 'repair': 'daecore doctor'}

    with serving(relay) as peer:
        peer.readiness = readiness
        with relay.connect(url=peer.url) as host:
            try:
                assert started.wait(WAIT)
                assert 'serverInfo' in host.call('initialize', 1)['result']
            finally:
                finish.set()
            log = relay.home / 'relay.stderr'
            deadline = time.monotonic() + WAIT
            while b'daecore doctor' not in log.read_bytes():
                if time.monotonic() >= deadline:
                    raise AssertionError('missing readiness repair on stderr')
                time.sleep(0.05)
            assert host.call('ping', 2) == result(2, {})
        assert relay.diagnostics.count('fixture failure') == 1
