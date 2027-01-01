"""Independently read the connections that setup wrote: every host, both Copilot locations and the file for programs."""
from __future__ import annotations

import json
import os
import tomllib
from pathlib import Path

from installation_verifier import sandbox
from installation_verifier.managed_relay import ManagedRelay

HOSTS = ('claude', 'codex', 'grok', 'copilot', 'opencode', 'antigravity', 'devin', 'hermes')
PROGRAMS = 'programs'
_APPROVALS = ('recall', 'recent_context', 'inspect', 'browse', 'explore_link', 'fetch_stats', 'health', 'remember')


def paths(box: sandbox.Sandbox) -> dict[str, tuple[Path, ...]]:
    home = box.profile
    return {
        'codex': (home / 'codex/config.toml',),
        'claude': (home / '.claude.json',),
        'grok': (home / '.cursor/mcp.json',),
        'copilot': (home / 'copilot/mcp-config.json', home / '.copilot/mcp-config.json'),
        'antigravity': (home / '.gemini/config/mcp_config.json',),
        'opencode': (home / '.config/opencode/opencode.json',),
        'devin': (home / ('Roaming' if os.name == 'nt' else 'config') / 'devin/mcp_config.json',),
        'hermes': (home / ('Local/hermes' if os.name == 'nt' else '.hermes') / 'config.yaml',),
        PROGRAMS: (sandbox.managed_python_root(box).with_name('mcp.json'),),
    }


def _unique(entries):
    values = dict(entries)
    if len(values) != len(entries):
        raise ValueError('duplicate host setting')
    return values


def _entry(host: str, path: Path) -> dict:
    for directory in (path, *path.parents):
        if directory.is_symlink() or getattr(directory.lstat(), 'st_reparse_tag', 0):
            raise ValueError('linked host registration')
    if path.stat().st_nlink != 1 or not path.is_file():
        raise ValueError('expected an independent host file')
    raw = path.read_text(encoding='utf-8')
    if host == 'codex':
        configuration = tomllib.loads(raw)
    elif host == 'hermes':
        from ruamel.yaml import YAML
        from ruamel.yaml.error import YAMLError

        try:
            configuration = YAML(typ='safe').load(raw)
        except YAMLError as exc:
            raise ValueError('unreadable Hermes settings') from exc
    else:
        # Fresh registrations must be JSON. The preservation drill covers user-edited JSONC.
        configuration = json.loads(raw, object_pairs_hook=_unique)
    section = {'codex': 'mcp_servers', 'hermes': 'mcp_servers', 'opencode': 'mcp'}.get(host, 'mcpServers')
    table = configuration.get(section) if isinstance(configuration, dict) else None
    entry = table.get('daecore') if isinstance(table, dict) else None
    if not isinstance(entry, dict):
        raise ValueError(f'missing {host} registration')
    return entry


def registration(box: sandbox.Sandbox, host: str) -> tuple[tuple[str, ...], dict[str, str]]:
    """Exact launch contract for a clean managed installation. Reject superseding options."""
    command = ManagedRelay.command(box)
    env = {'DAECORE_CLI': box.seed_daecore_exe.as_posix(), 'DAECORE_DAEMON_PORT': str(box.port)}
    if host != 'codex':
        env['DAECORE_SPAWN_TIMEOUT'] = '60'
    if host == 'devin':
        env['DAECORE_CLIENT_NAME'] = 'devin'
    if host == PROGRAMS:
        env['DAECORE_PROGRAM'] = '1'
    expected = {'command': command[0], 'args': list(command[1:]), 'env': env}
    if host == 'opencode':
        expected = {'command': list(command), 'environment': env, 'type': 'local', 'enabled': True, 'timeout': 120000}
    if host == 'copilot':
        expected.update(type='stdio', tools=['*'])
    if host == 'codex':
        expected.update(startup_timeout_sec=60, tool_timeout_sec=60,
                        tools={tool: {'approval_mode': 'approve'} for tool in _APPROVALS})
    else:
        # Grok Build keeps Cursor's marker so setup can refresh existing registrations.
        owner = 'cursor' if host == 'grok' else host
        expected['_daecore_owned'] = f'{owner}.mcp.daecore@1'
    for path in paths(box)[host]:
        entry = _entry(host, path)
        if entry != expected or (host == 'opencode' and entry['enabled'] is not True):
            raise ValueError(f'{host} has a different command, arguments, environment or transport policy')
    if host == 'opencode':
        return tuple(entry['command']), entry['environment']
    return (entry['command'], *entry['args']), entry['env']


def verify_all(drive) -> dict:
    """This proves registration and payload identity. A reader still has to exercise each connection."""
    expected, active = drive.managed_relay, drive.active_runtime_python()
    if expected is None or active is None:
        raise ValueError('a managed relay must be selected before checking the hosts')
    evidence = expected.verify(drive.box, active)
    files = paths(drive.box)
    for host in files:
        registration(drive.box, host)
    return {**evidence, 'registrations': {host: len(paths) for host, paths in files.items()}}
