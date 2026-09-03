"""Packaged does not mean shipped: the unpublished mechanisms stay unreachable.

The proactive Salience engine remains packaged with its direct evaluation
adapter for a later redesign. The near-duplicate shadow sink and session
token-budget calculator are gone. No supported production path may reach any
of them; packaging the evaluation module is not publication.

The static guards read the packaged source: no production module may import
``daecore.salience`` or ``daecore.eval``, and no module may import the deleted sinks. The
process guards run each entry point in a FRESH interpreter and assert on
``sys.modules`` — an in-process check would be contaminated by whichever earlier
test imported the package, so it would pass while production imported it too.

``DAECORE_SHOW_DEV`` gets its own case because it is the one switch that widens
what the CLI advertises; it must widen help for finished advanced commands and
nothing else.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from functools import cache
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / 'src'
PKG = SRC / 'daecore'

_UNSHIPPED_PACKAGES = ('daecore.salience', 'daecore.eval')
_DELETED_MODULES = (
    'daecore.observability.salience_audit',
    'daecore.observability.near_dup_shadow',
    'daecore.server.budget',
    'daecore.cli.salience_commands',
    'daecore.cli.near_dup_shadow_commands',
)
_SALIENCE_EVAL_ADAPTER = 'daecore.eval.salience_corpus'


def _module_name(path: Path) -> str:
    parts = path.relative_to(PKG).with_suffix('').parts
    if parts[-1] == '__init__':
        parts = parts[:-1]
    return '.'.join(('daecore', *parts))


@cache
def _imported_modules(path: Path) -> frozenset[str]:
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    importer = _module_name(path)
    package = importer if path.stem == '__init__' else importer.rpartition('.')[0]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split('.')
                keep = len(parts) - (node.level - 1)
                if keep < 1:
                    continue
                base_parts = parts[:keep]
                if node.module:
                    base_parts.extend(node.module.split('.'))
                base = '.'.join(base_parts)
            else:
                base = node.module or ''
            if base:
                found.add(base)
                found.update(
                    f'{base}.{alias.name}'
                    for alias in node.names
                    if alias.name != '*'
                )
        elif isinstance(node, ast.Call) and node.args:
            value = node.args[0]
            if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
                continue
            func_name = (
                node.func.id if isinstance(node.func, ast.Name)
                else node.func.attr if isinstance(node.func, ast.Attribute)
                else ''
            )
            if func_name in {'import_module', '__import__'}:
                found.add(value.value)
            elif func_name in {'LazyHandler', 'lazy'}:
                module = value.value
                found.add(
                    module if module.startswith('daecore.')
                    else f'daecore.cli.{module}'
                )
    return frozenset(found)


def _imports_package(name: str, package: str) -> bool:
    return name == package or name.startswith(f'{package}.')


def _fresh_process(code: str, env: dict[str, str] | None = None) -> set[str]:
    """Run ``code`` in a clean interpreter; return the daecore modules it loaded."""
    run_env = os.environ.copy()
    run_env.pop('DAECORE_SHOW_DEV', None)
    run_env['PYTHONPATH'] = str(SRC)
    if env:
        run_env.update(env)
    probe = (
        f'{code}\n'
        'import json, sys\n'
        "print('@@' + json.dumps(sorted(\n"
        "    n for n in sys.modules if n.startswith('daecore')\n"
        ')))\n'
    )
    result = subprocess.run(
        [sys.executable, '-c', probe],
        cwd=REPO, env=run_env, text=True, encoding='utf-8',
        capture_output=True, check=False,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    marker = result.stdout.rindex('@@')
    return set(json.loads(result.stdout[marker + 2 :]))


def test_no_production_module_imports_an_unshipped_package():
    offenders: list[str] = []
    for path in sorted(PKG.rglob('*.py')):
        importer = _module_name(path)
        for imported in _imported_modules(path):
            for package in _UNSHIPPED_PACKAGES:
                if not _imports_package(imported, package):
                    continue
                allowed = _imports_package(importer, package)
                if package == 'daecore.salience' and importer == _SALIENCE_EVAL_ADAPTER:
                    allowed = True
                if not allowed:
                    offenders.append(f'{importer} -> {imported}')
    assert not offenders, (
        'production modules importing an unshipped package: '
        f'{offenders}'
    )


def test_sync_consent_domain_import_does_not_load_the_cli():
    modules = _fresh_process('import daecore.sync.consent')

    assert not any(_imports_package(name, 'daecore.cli') for name in modules)


def test_no_module_imports_a_retired_sink():
    retired = set(_DELETED_MODULES)
    offenders = sorted(
        f'{_module_name(path)} -> {name}'
        for path in sorted(PKG.rglob('*.py'))
        for name in _imported_modules(path)
        if name in retired
    )
    assert not offenders, f'imports of retired modules survive: {offenders}'


def test_retired_sink_modules_are_absent_from_the_package():
    present = [name for name in _DELETED_MODULES
               if (SRC / (name.replace('.', '/') + '.py')).exists()]
    assert not present, f'retired modules still packaged: {present}'


@pytest.mark.parametrize(
    ('label', 'code', 'env'),
    [
        (
            'cli-parser',
            'from daecore.cli.parser import build_parser; build_parser()',
            None,
        ),
        (
            'cli-parser-show-dev',
            'from daecore.cli.parser import build_parser; build_parser()',
            {'DAECORE_SHOW_DEV': '1'},
        ),
        (
            'mcp-server-import',
            'import daecore.server',
            None,
        ),
        (
            'daemon-serve-module',
            'import daecore.cli.daemon_commands.serve',
            None,
        ),
        (
            'setup-plan',
            'import daecore.setup, daecore.setup.hosts',
            None,
        ),
        (
            'config-load-path',
            'import daecore.config, daecore.config.authority, daecore.envconf',
            None,
        ),
    ],
)
def test_entry_points_never_import_an_unshipped_mechanism(label, code, env):
    loaded = _fresh_process(code, env)
    reached = sorted(
        name for name in loaded
        if any(_imports_package(name, package) for package in _UNSHIPPED_PACKAGES)
        or name in set(_DELETED_MODULES)
    )
    assert not reached, f'{label} imported {reached}'


def test_no_environment_variable_or_config_field_can_activate_them():
    """The registries carry no switch for a mechanism with no entry point."""
    from daecore import envconf
    from daecore.config import authority, schema

    banned = ('salience', 'near_dup_shadow', 'advisory_token_budget', 'nudge')
    leaked = sorted(
        name for name in envconf.REGISTRY
        if any(token in name.lower() for token in banned)
    )
    assert not leaked, f'environment switches survive: {leaked}'

    tables = set(authority.GLOBAL_TABLE_NAMES)
    assert 'salience' not in tables
    assert 'retrieval' not in tables
    assert {'salience', 'retrieval'} <= set(authority._RETIRED_TOP_LEVEL_TABLES)
    assert not hasattr(schema.Config, 'salience')
    assert 'salience' not in {f for f in schema.Config.__dataclass_fields__}


def test_no_registered_operation_or_public_tool_names_them():
    from daecore.cli import machine
    from daecore.operations import registry
    from daecore.server import tool_inventory

    assert 'daecore_session_token_budget' not in tool_inventory.PUBLIC_MCP_TOOL_NAMES
    assert 'daecore_session_token_budget' not in registry.MCP_ENTRYPOINT_OPERATION_TYPES
    assert 'refresh_archive' not in tool_inventory.PUBLIC_MCP_TOOL_NAMES
    assert 'refresh_archive' not in registry.MCP_ENTRYPOINT_OPERATION_TYPES
    assert not [p for p in registry.HTTP_ENTRYPOINT_OPERATION_TYPES if 'salience' in p]
    assert not [p for p in registry.CLI_ENTRYPOINT_OPERATION_TYPES if 'near-dup' in p]
    every_machine_row = (
        machine.CONTRACTED | machine.DIRECT_CONTRACTED | machine.UNSTABLE
    )
    assert not [row for row in every_machine_row if 'near-dup' in row]


def test_setup_contains_no_unshipped_hook_identity():
    from daecore.setup.hosts import HOST_INTEGRATIONS

    assert not [
        artifact
        for integration in HOST_INTEGRATIONS
        for artifact in integration.artifacts
        if 'salience' in artifact.template
        or any('salience' in sentinel for sentinel in artifact.removal.sentinels)
    ]


def test_retired_hook_templates_are_gone_from_the_packaged_tree():
    templates = PKG / 'setup' / 'templates'
    leftovers = sorted(
        str(path.relative_to(templates))
        for path in templates.rglob('*.js')
        if 'salience' in path.name
    )
    assert not leftovers, f'retired hook templates still packaged: {leftovers}'
