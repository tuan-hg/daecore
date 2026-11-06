"""server/discover must not advertise change-delivery nothing emits.

MCPServer auto-registers ``subscriptions/listen``; the SDK's modern
capability branch derives ``subscribe``/``listChanged`` from that
registration alone, so an un-suppressed daemon advertises subscriptions it
never serves — and a long-lived listen stream would pin the in-flight
counter, wedging demand shutdown and drain. Daecore removes the handler at
boot; these tests pin both the removal and the honest advertisement.

A fresh interpreter verifies the SDK advertisements and tool list without
any test fixture patches to the application or its registrations.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from daecore import __version__

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'

_TRUTH_PROBE = r"""
import json, sys
import anyio
from daecore.server.application import _CACHE_HINTS, AgentFeatures, create_application
mcp = create_application(AgentFeatures(classifier_installed=True))

low = mcp._lowlevel_server
modern = low.get_capabilities(protocol_version='2026-07-28')
legacy = low.get_capabilities()


def _flag(caps, attr, flag):
    section = getattr(caps, attr, None)
    return bool(section and getattr(section, flag, False))


async def _names():
    return [t.name for t in (await mcp.list_tools())]

first = anyio.run(_names)
second = anyio.run(_names)

print(json.dumps({
    'mechanism': mcp.capability_truth_mechanism,
    'listen_registered': 'subscriptions/listen' in low._request_handlers,
    'prompt_handlers_registered': any(
        method in low._request_handlers for method in ('prompts/list', 'prompts/get')
    ),
    'modern': {
        'tools_lc': _flag(modern, 'tools', 'list_changed'),
        'res_sub': _flag(modern, 'resources', 'subscribe'),
        'res_lc': _flag(modern, 'resources', 'list_changed'),
        'prompts_present': getattr(modern, 'prompts', None) is not None,
        'prompts_lc': _flag(modern, 'prompts', 'list_changed'),
    },
    'legacy': {
        'tools_present': getattr(legacy, 'tools', None) is not None,
        'res_sub': _flag(legacy, 'resources', 'subscribe'),
    },
    'hints': {k: [v.ttl_ms, v.scope] for k, v in sorted(_CACHE_HINTS.items())},
    'server_info': low.server_info_stamp,
    'server_hint_ttl': low.cache_hints['tools/list'].ttl_ms,
    'tools_first': first,
    'tools_second': second,
}))
"""


def _run_truth_probe(tmp_path) -> dict:
    env = dict(os.environ)
    env['PYTHONPATH'] = str(SRC)
    env['DAECORE_HOME'] = str(tmp_path / 'home')
    proc = subprocess.run(
        [sys.executable, '-c', _TRUTH_PROBE],
        capture_output=True,
        timeout=120,
        env=env,
    )
    assert proc.returncode == 0, (
        f"probe failed: {proc.stderr.decode('utf-8', 'replace')}"
    )
    lines = [ln for ln in proc.stdout.decode('utf-8').splitlines() if ln.strip()]
    return json.loads(lines[-1])


class CapabilityTruthSubprocessTests:
    def test_discover_capabilities_honest_and_hints_live(self, tmp_path):
        report = _run_truth_probe(tmp_path)
        assert report['mechanism'] == 'listen-and-empty-prompts-removed'
        assert report['server_info']['name'] == 'daecore'
        assert report['server_info']['version'] == __version__
        assert report['listen_registered'] is False
        assert report['prompt_handlers_registered'] is False
        assert report['modern'] == {
            'tools_lc': False, 'res_sub': False,
            'res_lc': False, 'prompts_present': False, 'prompts_lc': False,
        }
        # Legacy handshake advertisement was already honest; unchanged.
        assert report['legacy'] == {'tools_present': True, 'res_sub': False}
        assert report['hints'] == {
            'resources/list': [300000, 'private'],
            'tools/list': [300000, 'private'],
        }
        assert report['server_hint_ttl'] == 300000
        # Repeated listing within one process is stable and non-empty (the
        # SDK returns registration order; this does NOT prove cross-process
        # ordering determinism and no such behavior is claimed).
        assert report['tools_first'] == report['tools_second']
        assert len(report['tools_first']) > 0


class CacheHintConstantTests:
    def test_hint_constants_in_process(self):
        from daecore.server.application import _CACHE_HINTS
        assert set(_CACHE_HINTS) == {'tools/list', 'resources/list'}
        for hint in _CACHE_HINTS.values():
            assert hint.ttl_ms == 300_000
            assert hint.scope == 'private'


@pytest.mark.parametrize('dispatch_state', ['inaccessible', 'partly-absent'])
def test_application_requires_provable_capabilities_before_it_can_serve(tmp_path, dispatch_state):
    code = '''
import sys
from mcp.server.mcpserver import MCPServer
initialize = MCPServer.__init__
def altered(self, *args, **kwargs):
    initialize(self, *args, **kwargs)
    if sys.argv[1] == 'inaccessible':
        self._lowlevel_server._request_handlers = None
    else:
        self._lowlevel_server._request_handlers.pop('prompts/list')
MCPServer.__init__ = altered
try:
    from daecore.server.application import AgentFeatures, create_application
    mcp = create_application(AgentFeatures(classifier_installed=True))
except RuntimeError as error:
    assert sys.argv[1] == 'inaccessible' and 'capabilities' in str(error), error
else:
    assert sys.argv[1] == 'partly-absent'
    assert {'subscriptions/listen', 'prompts/list', 'prompts/get'}.isdisjoint(
        mcp._lowlevel_server._request_handlers
    )
'''
    result = subprocess.run(
        [sys.executable, '-c', code, dispatch_state], capture_output=True, text=True,
        timeout=30, env={**os.environ, 'DAECORE_HOME': str(tmp_path)},
    )
    assert result.returncode == 0, result.stderr
