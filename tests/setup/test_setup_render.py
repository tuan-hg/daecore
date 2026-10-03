"""Template rendering — the parameter set, the substitution rules, and the
MCP invocation baked into every host config."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from daecore.agent_use.constitution import render_constitution
from daecore.setup import render as render_mod
from daecore.setup import template_root
from daecore.setup.render import build_render_params, render

ROOT = Path(__file__).resolve().parents[2]

# Placeholders the merge engines stamp AFTER `render` runs: the planner
# substitutes the host root, and each engine stamps its own marker hashes.
_ENGINE_STAGE_PLACEHOLDERS = {'host_root', 'template_hash', 'installed_hash'}
_PLACEHOLDER_RE = re.compile(r'\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}')


def _load_setup_template(*parts: str) -> str:
    return template_root().joinpath(*parts).read_text(encoding='utf-8')


def _load_claude_mcp_template() -> str:
    return _load_setup_template('claude-code', 'mcp.json.patch')


# === Parameter set ===


def test_render_mapping_carries_the_constitution_in_both_shapes():
    """Markdown surfaces embed the text; the Cursor hook embeds the same text
    as a JSON literal. Both must come from one renderer, or a host could ship
    a stale copy of the contract."""
    mapping = build_render_params(daecore_version='0.0.0-test').as_mapping()

    assert mapping['continuity_constitution'] == render_constitution()
    assert json.loads(mapping['constitution_json']) == render_constitution()


def test_as_mapping_returns_an_isolated_copy():
    params = build_render_params(daecore_version='0.0.0-test')
    first = params.as_mapping()
    first['daecore_version'] = 'mutated'

    assert params.as_mapping()['daecore_version'] == '0.0.0-test'


@pytest.mark.parametrize('relpath', sorted(
    path.relative_to(template_root()).as_posix()
    for path in template_root().rglob('*')
    if path.is_file()
))
def test_every_packaged_template_resolves_all_of_its_placeholders(relpath):
    """A template naming a retired parameter renders the literal `{{...}}`
    into the operator's host config instead of failing — so the parameter set
    and the shipped templates must agree exactly."""
    rendered = render(
        _load_setup_template(*relpath.split('/')),
        build_render_params(daecore_version='0.0.0-test'),
    )

    leftover = set(_PLACEHOLDER_RE.findall(rendered))
    assert leftover <= _ENGINE_STAGE_PLACEHOLDERS, (relpath, sorted(leftover))


@pytest.mark.parametrize('template,expected_fragment', [
    ('version: {{daecore_version}}', 'version: 0.0.0-test'),
    ('port: {{daemon_port}}', 'port: 7424'),
])
def test_render_substitutes_known_keys(template, expected_fragment):
    params = build_render_params(daecore_version='0.0.0-test')

    assert expected_fragment in render(template, params)


def test_render_leaves_unknown_placeholders_intact():
    params = build_render_params(daecore_version='0.0.0-test')

    # Unknown placeholders round-trip verbatim so a typo doesn't silently
    # drop content; downstream verify/install layers catch the literal text.
    assert render('value: {{not_a_real_key}}', params) == 'value: {{not_a_real_key}}'


# === Rendered MCP host config ===


def test_claude_mcp_config_uses_the_installed_console_script(monkeypatch, tmp_path):
    """Rendered MCP config must not bake a source-checkout launcher path.

    Forces the console-script fallback (non-venv install) by stubbing the
    relay resolvers absent; the relay branch has its own test below.
    """
    monkeypatch.setattr(render_mod.sys, 'platform', 'linux')
    mcp_script = (tmp_path / 'daecore-mcp.exe').as_posix()
    monkeypatch.setattr(render_mod, '_base_python_executable', lambda: None)
    monkeypatch.setattr(render_mod, '_resolve_relay_path', lambda: None)
    monkeypatch.setattr(
        render_mod, '_console_script',
        lambda name: (
            mcp_script if name == 'daecore-mcp'
            else (tmp_path / f'{name}.exe').as_posix()
        ),
    )
    rendered = render(
        _load_claude_mcp_template(),
        build_render_params(daecore_version='0.0.0-test'),
    )

    value = json.loads(rendered)['patches'][0]['value']
    env = value['env']
    assert value['command'] == mcp_script
    assert value['args'] == []
    assert env['DAECORE_DAEMON_PORT'] == '7424'
    assert env['DAECORE_SPAWN_TIMEOUT'] == '60', (
        'DAECORE_SPAWN_TIMEOUT must be present so users inherit the 60s default '
        'rather than the 15s registry default that predates this fix'
    )
    assert env['DAECORE_MCP_RATE_LIMIT_PER_MIN'] == '180'
    assert 'DAECORE_CONFIG' not in env
    for retired in (
        'DAECORE_EMBED_MODEL',
        'DAECORE_RERANKER',
        'DAECORE_LORA_ONNX_DIR',
        'DAECORE_LORA_RERANKER_DIR',
    ):
        assert retired not in env, 'MCP host env must not carry a retired selector'


def test_claude_mcp_template_renders_relay_and_daecore_cli(monkeypatch, tmp_path):
    """With the relay resolvers active, the template must render the non-venv
    relay command against the STABLE relay path plus the DAECORE_CLI env so
    the relay can cold-start the daemon."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'dhome'))
    base = tmp_path / 'base'
    base.mkdir()
    (base / 'pythonw.exe').touch()
    base_python = str(base / 'pythonw.exe')
    versioned_relay = (tmp_path / 'mcp_relay.py').as_posix()
    daecore_cli = (tmp_path / 'daecore.exe').as_posix()
    monkeypatch.setattr(render_mod, '_base_python_executable', lambda: base_python)
    monkeypatch.setattr(render_mod, '_resolve_relay_path', lambda: versioned_relay)
    monkeypatch.setattr(render_mod.shutil, 'which', lambda _name: None)
    monkeypatch.setattr(
        render_mod, '_console_script',
        lambda name: daecore_cli if name == 'daecore' else None,
    )
    rendered = render(
        _load_claude_mcp_template(),
        build_render_params(daecore_version='0.0.0-test'),
    )

    value = json.loads(rendered)['patches'][0]['value']
    assert value['command'] == Path(base_python).as_posix()
    assert value['args'] == [str(render_mod.relay_script_path())]
    assert value['args'] != [versioned_relay], (
        'must not bake the versioned-runtime relay path'
    )
    assert value['env']['DAECORE_CLI'] == daecore_cli
    assert 'DAECORE_CONFIG' not in value['env']


# === Interpreter and relay resolution ===


# The relay branch itself (base interpreter + STABLE relay path) is pinned by
# `test_setup_render_relay_stability.py`; only the fallbacks live here.


def test_mcp_invocation_falls_back_to_console_script_without_base_python(
    monkeypatch, tmp_path,
):
    """On a non-venv install (no base interpreter to escape to), the legacy
    console-script path is correct -- there is no sweep to dodge."""
    monkeypatch.setattr(render_mod.sys, 'platform', 'linux')
    mcp_script = (tmp_path / 'daecore-mcp.exe').as_posix()
    monkeypatch.setattr(render_mod, '_base_python_executable', lambda: None)
    monkeypatch.setattr(
        render_mod, '_resolve_relay_path',
        lambda: (tmp_path / 'mcp_relay.py').as_posix(),
    )
    monkeypatch.setattr(
        render_mod, '_console_script',
        lambda name: mcp_script if name == 'daecore-mcp' else None,
    )

    command, args = render_mod._mcp_invocation('ignored')

    assert command == mcp_script
    assert args == []


def test_mcp_invocation_falls_back_to_the_module_launcher(monkeypatch, tmp_path):
    monkeypatch.setattr(render_mod.sys, 'platform', 'linux')
    monkeypatch.setattr(render_mod, '_base_python_executable', lambda: None)
    monkeypatch.setattr(render_mod, '_resolve_relay_path', lambda: None)
    monkeypatch.setattr(render_mod, '_console_script', lambda _name: None)

    command, args = render_mod._mcp_invocation(str(tmp_path / 'python.exe'))

    assert command == str(tmp_path / 'python.exe')
    assert args == ['-m', 'daecore.scripts.mcp_launcher']


def test_base_python_executable_none_when_not_venv(monkeypatch):
    """No venv (base_prefix == prefix) means no sweep to escape -> None."""
    monkeypatch.setattr(render_mod.sys, 'base_prefix', render_mod.sys.prefix)

    assert render_mod._base_python_executable() is None


def test_resolve_relay_path_finds_the_selected_relay():
    path = render_mod._resolve_relay_path()

    assert path is not None
    assert path.replace('\\', '/').endswith('daecore/relay.py')
    assert Path(path).is_file()


def test_build_render_params_uses_base_pythonw_for_windows_mcp(monkeypatch, tmp_path):
    scripts = tmp_path / 'venv' / 'Scripts'
    scripts.mkdir(parents=True)
    (scripts / 'python.exe').write_text('', encoding='utf-8')
    (scripts / 'pythonw.exe').write_text('', encoding='utf-8')
    base = tmp_path / 'base'
    base.mkdir()
    (base / 'python.exe').touch()
    (base / 'python').touch()  # Also model the base when this Windows policy test runs on POSIX.
    (base / 'pythonw.exe').touch()
    (scripts.parent / 'pyvenv.cfg').write_text(f'home = {base}\n')
    monkeypatch.setattr(render_mod.sys, 'platform', 'win32')
    monkeypatch.setattr(render_mod.sys, 'executable', str(scripts / 'python.exe'))
    monkeypatch.setattr(render_mod, '_base_python_executable', lambda: None)
    monkeypatch.setattr(render_mod, '_resolve_relay_path', lambda: 'relay.py')
    monkeypatch.setattr(render_mod, '_console_script', lambda _name: None)

    params = build_render_params(daecore_version='0.0.0-test')

    assert params.mcp_command == str(base / 'pythonw.exe')


@pytest.mark.parametrize('fault', ['missing-config', 'missing-base', 'missing-base-windowless'])
def test_windows_host_configuration_refuses_interactive_fallbacks(monkeypatch, tmp_path, fault):
    scripts = tmp_path / 'venv' / 'Scripts'
    scripts.mkdir(parents=True)
    (scripts / 'python.exe').write_text('', encoding='utf-8')
    (scripts / 'pythonw.exe').touch()
    base = tmp_path / 'base'
    base.mkdir()
    if fault != 'missing-config':
        (scripts.parent / 'pyvenv.cfg').write_text(f'home = {base}\n')
    if fault == 'missing-base-windowless':
        (base / 'python.exe').touch()
    monkeypatch.setattr(render_mod.sys, 'platform', 'win32')
    monkeypatch.setattr(render_mod.sys, 'executable', str(scripts / 'python.exe'))
    monkeypatch.setattr(render_mod, '_base_python_executable', lambda: None)
    monkeypatch.setattr(render_mod, '_resolve_relay_path', lambda: None)
    monkeypatch.setattr(render_mod, '_console_script', lambda _name: None)

    with pytest.raises(RuntimeError, match='repair'):
        build_render_params(daecore_version='0.0.0-test')


# === Runtime-origin detection (the editable-runtime guard's input) ===


def test_editable_project_location_reads_direct_url(monkeypatch, tmp_path):
    dist_info = {'dir_info': {'editable': True}, 'url': tmp_path.as_uri()}

    class FakeDist:
        def read_text(self, name):
            assert name == 'direct_url.json'
            return json.dumps(dist_info)

    monkeypatch.setattr(render_mod, 'distribution', lambda _name: FakeDist())

    assert render_mod.editable_project_location() == tmp_path


def test_runtime_project_location_detects_source_tree_import(monkeypatch):
    monkeypatch.setattr(
        render_mod, 'editable_project_location', lambda _name='daecore': None,
    )

    assert render_mod.runtime_project_location() == ROOT


def test_references_stable_relay_matches_the_rendered_escaping(monkeypatch, tmp_path):
    """The predicate decides which planned writes a failed relay copy blocks,
    so it must match rendered output byte-for-byte on both platforms."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'dhome'))
    needle = json.dumps(str(render_mod.relay_script_path()))

    assert render_mod.references_stable_relay(f'args = {needle}')
    assert not render_mod.references_stable_relay('args = []')
