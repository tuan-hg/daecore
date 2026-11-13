"""Template rendering — the parameter set, the substitution rules, and the
MCP invocation baked into every host config."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from daecore.agent_use.constitution import render_constitution
from daecore.config import SetupConfig
from daecore.daemon import runtime
from daecore.setup import render as render_mod
from daecore.setup import template_root
from daecore.setup.render import build_render_params, render
from tests.setup._rendering import interpreter_layout


@pytest.fixture
def _setup_from_this_checkout():
    """Rendering reads the real source-checkout detection; no test here wires an agent app."""


ROOT =Path(__file__).resolve().parents[2]

# Placeholders the merge engines stamp AFTER `render` runs: the planner
# substitutes the host root, and each engine stamps its own marker hashes.
_ENGINE_STAGE_PLACEHOLDERS = {'host_root', 'template_hash', 'installed_hash'}
_PLACEHOLDER_RE = re.compile(r'\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}')


def _load_setup_template(*parts: str) -> str:
    return template_root().joinpath(*parts).read_text(encoding='utf-8')


def _load_claude_mcp_template() -> str:
    return _load_setup_template('claude-code', 'mcp.json.patch')


# === Parameter set ===


def test_render_defaults_match_the_settings_catalogue():
    mapping = build_render_params(daecore_version='0.0.0-test').as_mapping()
    defaults = SetupConfig()

    assert mapping['daemon_port'] == str(defaults.daemon_port)
    assert mapping['codex_approval_mode'] == defaults.codex_approval_mode


def test_render_mapping_carries_the_constitution_in_both_shapes():
    """Markdown surfaces embed the text; the Cursor hook embeds the same text
    as a JSON literal. Both must come from one renderer, or a host could ship
    a stale copy of the contract."""
    mapping = build_render_params(daecore_version='0.0.0-test').as_mapping()

    assert mapping['continuity_constitution'] == render_constitution()
    assert json.loads(mapping['constitution_json']) == render_constitution()


def test_generic_connection_entry_passes_each_argument_as_a_string():
    """The connect-any-host guide must give hosts the same flat argument list
    the managed host files receive, not a list nested inside a list."""
    params = build_render_params(daecore_version='0.0.0-test')
    entry = json.loads(params.as_mapping()['mcp_entry_json'])

    assert entry['args'] == json.loads(params.mcp_json_args)
    assert all(isinstance(argument, str) for argument in entry['args'])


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
    """A non-venv fallback renders the installed launcher and its complete env."""
    interpreter = interpreter_layout(monkeypatch, tmp_path, platform='linux')
    interpreter.base_prefix = interpreter.prefix
    mcp_script = Path(interpreter.executable).with_name('daecore-mcp')
    mcp_script.touch()

    def missing_relay():
        raise runtime.RuntimeCustodyError('missing relay')

    monkeypatch.setattr(runtime, 'selected_relay_source', missing_relay)
    rendered = render(_load_claude_mcp_template(), build_render_params(daecore_version='0.0.0-test'))
    value = json.loads(rendered)['patches'][0]['value']
    env = value['env']
    assert value['command'] == mcp_script.as_posix()
    assert value['args'] == []
    assert env['DAECORE_DAEMON_PORT'] == '7424'
    assert env['DAECORE_SPAWN_TIMEOUT'] == '60'
    assert 'DAECORE_MCP_RATE_LIMIT_PER_MIN' not in env
    assert 'DAECORE_CONFIG' not in env
    for retired in ('DAECORE_EMBED_MODEL', 'DAECORE_RERANKER',
                    'DAECORE_LORA_ONNX_DIR', 'DAECORE_LORA_RERANKER_DIR'):
        assert retired not in env


def test_claude_mcp_template_renders_relay_and_daecore_cli(monkeypatch, tmp_path, relay_renderer):
    """A real venv layout renders a stable relay and the CLI's installed script."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'dhome'))
    versioned_relay = tmp_path / 'mcp_relay.py'
    monkeypatch.setattr(runtime, 'selected_relay_source', lambda: versioned_relay)
    name = 'daecore.exe' if render_mod.sys.platform == 'win32' else 'daecore'
    daecore_cli = Path(render_mod.sys.executable).with_name(name)
    daecore_cli.touch()
    rendered = render(_load_claude_mcp_template(), build_render_params(daecore_version='0.0.0-test'))
    value = json.loads(rendered)['patches'][0]['value']
    assert value['command'] == relay_renderer.as_posix()
    assert value['args'] == [str(render_mod.relay_script_path())]
    assert value['args'] != [str(versioned_relay)]
    assert value['env']['DAECORE_CLI'] == daecore_cli.as_posix()
    assert 'DAECORE_CONFIG' not in value['env']


# === Interpreter and relay resolution ===


# The relay branch itself (base interpreter + STABLE relay path) is pinned by
# `test_setup_render_relay_stability.py`; only the fallbacks live here.


def test_mcp_invocation_falls_back_to_console_script_without_base_python(monkeypatch, tmp_path):
    """An existing relay cannot require a base interpreter outside a non-venv."""
    interpreter = interpreter_layout(monkeypatch, tmp_path, platform='linux')
    interpreter.base_prefix = interpreter.prefix
    mcp_script = Path(interpreter.executable).with_name('daecore-mcp')
    mcp_script.touch()
    monkeypatch.setattr(runtime, 'selected_relay_source', lambda: tmp_path / 'relay.py')

    params = build_render_params(daecore_version='test')

    assert params.mcp_command == str(mcp_script)
    assert json.loads(params.mcp_json_args) == []


def test_mcp_invocation_falls_back_to_the_module_launcher(monkeypatch, tmp_path):
    interpreter = interpreter_layout(monkeypatch, tmp_path, platform='linux')
    interpreter.base_prefix = interpreter.prefix

    def missing_relay():
        raise runtime.RuntimeCustodyError('missing relay')

    monkeypatch.setattr(runtime, 'selected_relay_source', missing_relay)
    params = build_render_params(daecore_version='test')

    assert params.mcp_command == interpreter.executable
    arguments = json.loads(params.mcp_json_args)
    assert '-I' in arguments
    assert 'daecore.scripts.mcp_launcher' in arguments[arguments.index('-c') + 1]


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
    interpreter_layout(monkeypatch, tmp_path, platform='win32')
    monkeypatch.setattr(render_mod.sys, 'executable', str(scripts / 'python.exe'))
    monkeypatch.setattr(render_mod.sys, 'base_prefix', render_mod.sys.prefix)
    monkeypatch.setattr(runtime, 'selected_relay_source', lambda: tmp_path / 'relay.py')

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
    interpreter_layout(monkeypatch, tmp_path, platform='win32')
    monkeypatch.setattr(render_mod.sys, 'executable', str(scripts / 'python.exe'))
    monkeypatch.setattr(render_mod.sys, 'base_prefix', render_mod.sys.prefix)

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
