"""Opt-in paired benchmark. Use pytest with -s and --native-relay or --relay-executable."""
from __future__ import annotations

import json
import math
import statistics
import sys
import threading
from collections import defaultdict
from contextlib import ExitStack
from time import perf_counter_ns

import psutil

from daecore.inference.memory_budget import private_resident_bytes
from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES
from tests.relay.contract._peer import serving
from tests.relay.contract._process import Relay, result
from tests.relay.contract.test_service import _model_free_service


def _private(processes):
    readings = [private_resident_bytes(p.pid) for p in processes]
    assert all(readings), readings
    return sum(readings) / (1024 * 1024)


def _peak(process, done, samples):
    # Keep process enumeration out of timed calls. Shorter peaks can fall
    # between samples, so report this as an observed lower bound.
    while not done.is_set():
        try:
            processes = [process, *process.children(recursive=True)]
            values = [private_resident_bytes(p.pid) for p in processes]
            if all(values):
                samples.append((sum(values) / (1024 * 1024), len(processes)))
        except psutil.NoSuchProcess:
            pass
        done.wait(0.004)


def _elapsed(start):
    return (perf_counter_ns() - start) / 1e6


def _summary(values):
    return {'n': len(values), 'mean': round(statistics.mean(values), 3),
            'median': round(statistics.median(values), 3),
            'p95': round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 3)}


def _report(rows):
    for key, values in sorted(rows.items()):
        print('MEASURE', key, json.dumps(_summary(values)))


def _order():
    return ['reference', 'candidate', 'candidate', 'reference',
            'candidate', 'reference', 'reference', 'candidate']


def _check_list(answer):
    tools = answer['result']['tools']
    assert sorted(t['name'] for t in tools) == sorted(PUBLIC_MCP_TOOL_NAMES)


def test_transport(tmp_path, relay_commands):
    rows = defaultdict(list)
    relay = Relay(relay_commands['reference'], tmp_path)
    tools = [{'name': name, 'description': 'A local test tool', 'inputSchema': {'type': 'object'}}
             for name in sorted(PUBLIC_MCP_TOOL_NAMES)]
    listing = {'tools': tools}
    reply = {'content': [{'type': 'text', 'text': '{"ok": true}'}], 'isError': False}

    def respond(handler, frame):
        if frame['method'] == 'tools/list':
            return handler.reply(result(frame['id'], listing))
        if frame['method'] == 'tools/call':
            assert frame['params']['name'] == 'health'
            return handler.reply(result(frame['id'], reply))
        return False

    with serving(relay) as peer:
        peer.respond = respond
        for arm in _order():
            relay.command = relay_commands[arm]
            with relay.connect(url=peer.url) as host:
                samples, done = [], threading.Event()
                watcher = threading.Thread(target=_peak, args=(psutil.Process(host.process.pid), done, samples))
                watcher.start()
                try:
                    _check_list(host.call('tools/list', 0))
                finally:
                    done.set()
                    watcher.join()
                rows[arm + '/launch_sample_peak_MiB'].append(max(v for v, _ in samples))
                rows[arm + '/launch_processes'].append(max(n for _, n in samples))

        for arm in _order():
            relay.command = relay_commands[arm]
            with ExitStack() as stack:
                hosts = []
                for population in [1, 2, 3, 10]:
                    while len(hosts) < population:
                        peer.current.acquired.clear()
                        before = perf_counter_ns()
                        host = stack.enter_context(relay.connect(url=peer.url))
                        first = host.call('tools/list', 0)
                        rows[arm + '/first_list_ms'].append(_elapsed(before))
                        _check_list(first)
                        assert peer.current.acquired.wait(20)
                        hosts.append(host)
                    assert peer.current.count() == population
                    prefix = f'{arm}/{population}/'
                    offset = len(peer.current.connections)
                    for i in range(24):
                        host = hosts[i % population]
                        before = perf_counter_ns()
                        listed = host.call('tools/list', 1)
                        delta = _elapsed(before)
                        assert listed == result(1, listing)
                        rows[arm + '/list_ms'].append(delta)
                        rows[prefix + 'list_ms'].append(delta)
                        before = perf_counter_ns()
                        answer = host.call('tools/call', 2, name='health', arguments={})
                        delta = _elapsed(before)
                        assert answer == result(2, reply)
                        rows[arm + '/call_ms'].append(delta)
                        rows[prefix + 'call_ms'].append(delta)
                    connections = peer.current.connections[offset:]
                    rows[arm + '/connections_per_48_requests'].append(len(connections))
                    processes = [psutil.Process(h.process.pid) for h in hosts]
                    children = [child for p in processes for child in p.children(recursive=True)]
                    assert not children, (arm, population, children)
                    rows[prefix + 'private_MiB'].append(_private(processes))
                    if sys.platform.startswith('linux'):
                        rows[prefix + 'pss_MiB'].append(
                            sum(p.memory_full_info().pss for p in processes) / (1024 * 1024)
                        )
                    rows[prefix + 'rss_MiB'].append(sum(p.memory_info().rss for p in processes) / (1024 * 1024))
            assert not peer.current.count()
        assert len(peer.matching('tools/call')) == len(_order()) * 4 * 24
    _report(rows)


def test_live_service(tmp_path, relay_commands):
    rows = defaultdict(list)
    relay = Relay(relay_commands['reference'], tmp_path)
    with _model_free_service(relay.home) as url:
        for arm in ['reference', 'candidate']:
            relay.command = relay_commands[arm]
            with relay.connect(url=url) as host:
                _check_list(host.call('tools/list', 1))
                assert not host.call('tools/call', 2, name='recent_context', arguments={})['result'].get('isError')
        for arm in _order():
            relay.command = relay_commands[arm]
            before = perf_counter_ns()
            with relay.connect(url=url) as host:
                first = host.call('tools/list', 0)
                rows[arm + '/service_first_list_ms'].append(_elapsed(before))
                _check_list(first)
                for _ in range(20):
                    before = perf_counter_ns()
                    listed = host.call('tools/list', 1)
                    rows[arm + '/service_list_ms'].append(_elapsed(before))
                    _check_list(listed)
                    before = perf_counter_ns()
                    actual = host.call('tools/call', 2, name='recent_context', arguments={})['result']
                    rows[arm + '/recent_context_ms'].append(_elapsed(before))
                    assert not actual.get('isError') and 'error' not in json.loads(actual['content'][0]['text'])
                rows[arm + '/service_client_MiB'].append(_private([psutil.Process(host.process.pid)]))
    _report(rows)
