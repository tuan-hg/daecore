"""Watch for orphaned connections and readiness checks that stall a host."""
from __future__ import annotations

import socket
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
    with serving(relay, ttl=6) as peer, (relay.home / 'relay.stderr').open('wb') as log:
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
            peer.current.wait_count(0)
        finally:
            if parent.poll() is None:
                kill_process_tree(parent)
            parent.stdin.close()
            parent.stdout.close()


def test_quiet_pair_reattaches_without_an_extra_process_or_call(relay, reference_command):
    with serving(relay, ttl=6) as peer:
        original = peer.current
        with relay.connect(url=peer.url, command=reference_command) as first:
            original.wait_count(1)
            with relay.connect(url=peer.url) as second:
                original.wait_count(2)
                owners = [psutil.Process(h.process.pid) for h in (first, second)]
                assert len({p.pid for p in owners}) == 2
                assert all(p.is_running() and not p.children(recursive=True) for p in owners)
                for host in (first, second):
                    assert host.call('tools/list', 1) == result(1, {'echo': 1})
                assert len(set(original.lease_keys)) == 2
                peer.replace()
                successor = peer.current
                successor.wait_count(2)
                deadline = time.monotonic() + WAIT
                while len(set(successor.renewals)) < 2:
                    assert successor.renewed.wait(deadline - time.monotonic()), 'missing quiet renewal'
                    successor.renewed.clear()
                original.wait_count(0)
                assert not successor.frames
                assert set(successor.renewals) == set(successor.leases)
                assert len(successor.leases) == 2
                assert set(successor.leases).isdisjoint(original.leases)
                assert all(p.is_running() and not p.children(recursive=True) for p in owners)
                for host in (first, second):
                    assert host.call('tools/call', 2, name='recall') == result(2, {'echo': 2})
                episodes = [f['params']['_meta']['daecore/episode'] for f in peer.matching('tools/list')]
                assert len(set(episodes)) == 2
                assert [f['params']['_meta']['daecore/episode'] for f in peer.matching('tools/call')] == episodes
            # Each relay was waited for. A process list can still name a process just after that.
            assert successor.count() == 1 and second.process.returncode == 0
            assert first.call('tools/list', 3) == result(3, {'echo': 3})
        assert successor.count() == 0 and first.process.returncode == 0
        assert sorted(successor.releases) == sorted(successor.leases)


def test_lost_acquire_reply_recovers_the_same_live_lease(relay):
    with serving(relay) as peer:
        peer.drop_acquire_reply = True
        g = peer.current
        with relay.connect(url=peer.url) as host:
            assert g.acquired.wait(WAIT)
            first, retry = g.leases
            assert first == retry and g.count() == 1
            assert g.lease_keys[0] and g.lease_keys[0] == g.lease_keys[1]
            assert host.call('tools/call', 1, name='remember') == result(1, {'echo': 1})
        assert len(peer.matching('tools/call')) == 1
        assert g.releases == [first] and g.count() == 0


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


def test_a_port_that_another_program_holds_is_named_in_the_log(relay, monkeypatch):
    """The relay itself sees an open port and stays quiet, so its startup helper has to give the reason."""
    with socket.create_server(('127.0.0.1', 0)) as taken:
        address = f'127.0.0.1:{taken.getsockname()[1]}'
        monkeypatch.setenv('DAECORE_DAEMON_PORT', address.rpartition(':')[2])
        with relay.connect() as host:
            assert 'serverInfo' in host.call('initialize', 1)['result']
    assert relay.diagnostics.count(f'what answers at {address} did not prove that it is this Daecore') == 1
