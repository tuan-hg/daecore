"""Tests for template rendering — specifically the Claude Code mcp.json.patch."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.setup import render as render_mod  # noqa: E402
from daecore.setup.render import build_render_params, render  # noqa: E402


def _load_claude_mcp_template() -> str:
    template_path = (
        ROOT / "src" / "daecore" / "setup" / "templates" / "claude-code" / "mcp.json.patch"
    )
    return template_path.read_text(encoding="utf-8")


def _load_agents_template() -> str:
    template_path = ROOT / "src" / "daecore" / "setup" / "templates" / "AGENTS.md.tmpl"
    return template_path.read_text(encoding="utf-8")


def _load_session_daemon_template() -> str:
    template_path = (
        ROOT / "src" / "daecore" / "setup" / "templates" / "claude-code"
        / "hooks" / "session" / "session-start-daecore-daemon.js"
    )
    return template_path.read_text(encoding="utf-8")


def _load_setup_template(*parts: str) -> str:
    template_path = ROOT / "src" / "daecore" / "setup" / "templates" / Path(*parts)
    return template_path.read_text(encoding="utf-8")


def test_claude_mcp_command_uses_installed_console_script(monkeypatch, tmp_path):
    """Rendered Claude Code MCP config must not bake a source-checkout launcher path.

    Forces the console-script fallback (non-venv install) by stubbing the relay
    resolvers to absent so the assertion targets the legacy path; the relay path
    has its own dedicated test below.
    """
    mcp_script = (tmp_path / 'daecore-mcp.exe').as_posix()
    monkeypatch.setattr(render_mod, '_base_python_executable', lambda: None)
    monkeypatch.setattr(render_mod, '_resolve_relay_path', lambda: None)
    monkeypatch.setattr(
        render_mod,
        '_console_script',
        lambda name: mcp_script if name == 'daecore-mcp' else (tmp_path / f'{name}.exe').as_posix(),
    )
    config_path = ROOT / "daecore.toml"
    params = build_render_params(
        daecore_version="0.0.0-test",
        config_path=str(config_path),
    )
    template = _load_claude_mcp_template()
    rendered = render(template, params)

    # Path values use forward slashes (render.py normalises them for JSON safety).
    data = json.loads(rendered)
    patches = data["patches"]
    assert len(patches) >= 1, "expected at least one patch entry"

    value = patches[0]["value"]
    command = value["command"]
    args = value.get("args", [])
    env = value.get("env", {})

    assert command == mcp_script
    assert Path(command.replace("/", "\\") if sys.platform == "win32" else command).is_absolute()

    assert args == []
    assert env["DAECORE_CONFIG"] == str(config_path).replace("\\", "/")
    assert env["DAECORE_DAEMON_PORT"] == "7424"
    assert env["DAECORE_SPAWN_TIMEOUT"] == "60", (
        "DAECORE_SPAWN_TIMEOUT must be present in the rendered mcp.json env block "
        "so users inherit the 60s default rather than hitting the 15s registry "
        "default that predates this fix"
    )
    assert env["DAECORE_MCP_RATE_LIMIT_PER_MIN"] == "180"
    assert "DAECORE_EMBED_MODEL" not in env, (
        "MCP host env must not shadow daecore.toml's [embedder].model; "
        "env wins over toml and would rebuild shared indexes under the wrong model"
    )
    assert "DAECORE_RERANKER" not in env
    assert "DAECORE_LORA_ONNX_DIR" not in env
    assert "DAECORE_LORA_RERANKER_DIR" not in env


# === Render-helper coverage (LFC-009 backfill) ===


@pytest.mark.parametrize(
    'template,expected_fragment',
    [
        ('version: {{daecore_version}}', 'version: 0.0.0-test'),
        ('host: {{daemon_bind_host}}', 'host: 127.0.0.1'),
        ('port: {{daemon_port}}', 'port: 7424'),
    ],
)
def test_render_substitutes_known_keys(template, expected_fragment):
    params = build_render_params(daecore_version='0.0.0-test')
    rendered = render(template, params)
    assert expected_fragment in rendered


def test_render_leaves_unknown_placeholders_intact():
    params = build_render_params(daecore_version='0.0.0-test')
    rendered = render('value: {{not_a_real_key}}', params)
    # Unknown placeholders must round-trip verbatim so a typo doesn't
    # silently drop content; downstream verify/install layers can catch
    # the literal placeholder text.
    assert rendered == 'value: {{not_a_real_key}}'


def test_render_leaves_host_time_dollar_references_intact():
    params = build_render_params(daecore_version='0.0.0-test')
    # ${VAR} is host-time substitution territory (e.g. shell expansion
    # by Claude Code's hook chain); render() must not touch these.
    rendered = render('cmd: ${CLAUDE_PROJECT_DIR}/.claude/hooks/x.js', params)
    assert rendered == 'cmd: ${CLAUDE_PROJECT_DIR}/.claude/hooks/x.js'


def test_agents_template_uses_stable_setup_status_text():
    params = build_render_params(daecore_version='0.0.0-test')
    rendered = render(_load_agents_template(), params)

    assert '{{installed_at}}' not in rendered
    assert 'This section is managed by `daecore setup` for Daecore version 0.0.0-test.' in rendered


def test_instruction_templates_render_the_truthful_host_capability_policy():
    receipt_capable_templates = [
        ('AGENTS.md.tmpl',),
        ('CLAUDE.md.tmpl',),
    ]
    fallback_templates = [
        ('cursor', 'rules', '00-daecore-memory-layer.mdc'),
        ('copilot', 'instructions-section.md'),
    ]
    params = build_render_params(daecore_version='0.0.0-test')
    for parts in receipt_capable_templates:
        text = render(_load_setup_template(*parts), params)
        assert 'agent-use.v3' in text, parts
        assert 'conversation receipt' in text, parts
        assert 'AUP-4' in text, parts
        assert 'remember' in text, parts
        assert 'brief' in text, parts
        assert 'No new durable information' in text, parts
    for parts in fallback_templates:
        text = render(_load_setup_template(*parts), params)
        assert 'agent-use.v3' in text, parts
        assert 'session receipt delivery is not proven' in text, parts
        assert 'Do not assume broad orientation was established' in text, parts
        assert 'AUP-4' in text, parts


def test_shared_session_hook_renders_context_bind_adapter():
    parts = ('shared', 'host-context-bind.js')
    text = render(
        _load_setup_template(*parts),
        build_render_params(daecore_version='0.0.0-test'),
    )

    assert "policy_id: 'agent-use.v3'" in text
    assert "['_context-bind']" in text
    assert "hookEventName: 'SessionStart'" in text
    assert 'additionalContext: context' in text
    assert 'Buffer.byteLength(value.release_notice' in text
    assert 'raw_host_session_id: sessionId' in text


def test_core_instruction_templates_preserve_authority_and_uncertainty():
    templates = [
        ('AGENTS.md.tmpl',),
        ('CLAUDE.md.tmpl',),
        ('cursor', 'rules', '00-daecore-memory-layer.mdc'),
        ('copilot', 'instructions-section.md'),
    ]
    for parts in templates:
        text = render(
            _load_setup_template(*parts),
            build_render_params(daecore_version='0.0.0-test'),
        )
        flat = ' '.join(text.lower().split())
        assert 'aup-6' in flat, parts
        assert 'canon has higher default authority' in flat, parts
        assert 'canon has higher default authority but may be stale' in flat, parts
        assert 'generated memory may be fresher but lower-trust' in flat, parts


def test_subagent_hook_renders_only_the_parent_owned_recall_boundary():
    parts = ('claude-code', 'hooks', 'pre', 'pre-daecore-subagent-reminder.js')
    text = render(
        _load_setup_template(*parts),
        build_render_params(daecore_version='0.0.0-test'),
    )
    assert 'AUP-7' in text
    assert 'targeted recall-only' in text
    assert 'parent remains writer of record' in text
    assert 'mcp__daecore__remember' not in text
    assert 'readFileSync(0' in text
    assert "subagentType === 'Explore'" in text
    assert "subagentType === 'Plan'" in text


def test_render_normalises_backslash_paths_in_substituted_values():
    # config_path may arrive with Windows backslashes; the rendered
    # output (JSON / TOML target) must use forward slashes regardless
    # so the file parses on every host.
    config_path = Path(r'C:\Users\op\daecore.toml')
    params = build_render_params(
        daecore_version='0.0.0-test',
        config_path=str(config_path),
    )
    rendered = render('cfg: {{config_path}}', params)
    assert '\\' not in rendered
    assert 'C:/Users/op/daecore.toml' in rendered


def test_build_render_params_prefers_pythonw_for_windows_mcp(monkeypatch, tmp_path):
    scripts = tmp_path / 'Scripts'
    scripts.mkdir()
    python = scripts / 'python.exe'
    pythonw = scripts / 'pythonw.exe'
    python.write_text('', encoding='utf-8')
    pythonw.write_text('', encoding='utf-8')

    monkeypatch.setattr(render_mod.sys, 'platform', 'win32')
    monkeypatch.setattr(render_mod.sys, 'executable', str(python))

    params = build_render_params(daecore_version='0.0.0-test')

    assert params.python_executable == str(pythonw)


def test_session_daemon_template_defaults_autostart_off(monkeypatch, tmp_path):
    scripts = tmp_path / 'Scripts'
    scripts.mkdir()
    python = scripts / 'python.exe'
    pythonw = scripts / 'pythonw.exe'
    python.write_text('', encoding='utf-8')
    pythonw.write_text('', encoding='utf-8')

    monkeypatch.setattr(render_mod.sys, 'platform', 'win32')
    monkeypatch.setattr(render_mod.sys, 'executable', str(python))
    monkeypatch.setattr(render_mod.shutil, 'which', lambda _name: None)
    monkeypatch.setattr(
        render_mod,
        '_console_script',
        lambda name: 'C:/bin/daecore.exe' if name == 'daecore' else None,
    )

    params = build_render_params(daecore_version='0.0.0-test')
    rendered = render(_load_session_daemon_template(), params)

    assert "const RENDERED_DAECORE = 'C:/bin/daecore.exe';" in rendered
    assert 'function cliCandidates' in rendered
    assert 'function daemonAutostartEnabled' in rendered
    assert 'if (!daemonAutostartEnabled()) return null;' in rendered
    assert 'function pythonwSibling' not in rendered
    assert "DAECORE_MCP_RATE_LIMIT_PER_MIN: process.env.DAECORE_MCP_RATE_LIMIT_PER_MIN || MCP_RATE_LIMIT_PER_MIN" in rendered


def test_build_render_params_keeps_python_when_pythonw_missing(monkeypatch, tmp_path):
    scripts = tmp_path / 'Scripts'
    scripts.mkdir()
    python = scripts / 'python.exe'
    python.write_text('', encoding='utf-8')

    monkeypatch.setattr(render_mod.sys, 'platform', 'win32')
    monkeypatch.setattr(render_mod.sys, 'executable', str(python))

    params = build_render_params(daecore_version='0.0.0-test')

    assert params.python_executable == str(python)


def test_editable_project_location_reads_direct_url(monkeypatch, tmp_path):
    dist_info = {
        'dir_info': {'editable': True},
        'url': tmp_path.as_uri(),
    }

    class FakeDist:
        def read_text(self, name):
            assert name == 'direct_url.json'
            return json.dumps(dist_info)

    monkeypatch.setattr(render_mod, 'distribution', lambda _name: FakeDist())

    assert render_mod.editable_project_location() == tmp_path


def test_runtime_project_location_detects_source_tree_import(monkeypatch):
    monkeypatch.setattr(render_mod, 'editable_project_location', lambda _name='daecore': None)

    assert render_mod.runtime_project_location() == ROOT


# === Native-free relay invocation (Windows update-sweep survival) ===


def test_mcp_invocation_prefers_non_venv_relay(monkeypatch, tmp_path):
    """When a base (non-venv) interpreter and the relay script both resolve, the
    rendered MCP command must be `<base_python> <stable_relay_path>` -- NOT the
    venv `daecore-mcp` console script (which the update sweep would kill and
    which file-locks a native .pyd) and NOT the versioned runtime's own relay
    copy `_resolve_relay_path` located (the side-by-side updater's keep-2 GC
    can sweep that path after two version flips, dangling a wired host)."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'dhome'))
    base_python = (tmp_path / 'base-python.exe').as_posix()
    relay_script = (tmp_path / 'mcp_relay.py').as_posix()
    monkeypatch.setattr(render_mod, '_base_python_executable', lambda: base_python)
    monkeypatch.setattr(render_mod, '_resolve_relay_path', lambda: relay_script)
    # If the relay path is chosen, the console-script resolver must NOT be the
    # source of the command.
    monkeypatch.setattr(
        render_mod, '_console_script',
        lambda name: (tmp_path / f'{name}.exe').as_posix(),
    )

    command, args = render_mod._mcp_invocation('ignored')
    assert command == base_python
    assert args == [str(render_mod.relay_script_path())]
    assert args != [relay_script], 'must not bake the versioned-runtime relay path'


def test_mcp_invocation_falls_back_to_console_script_without_base_python(monkeypatch, tmp_path):
    """On a non-venv install (no base interpreter to escape to), the legacy
    console-script path is correct -- there is no sweep to dodge."""
    mcp_script = (tmp_path / 'daecore-mcp.exe').as_posix()
    monkeypatch.setattr(render_mod, '_base_python_executable', lambda: None)
    monkeypatch.setattr(render_mod, '_resolve_relay_path', lambda: (tmp_path / 'mcp_relay.py').as_posix())
    monkeypatch.setattr(
        render_mod, '_console_script',
        lambda name: mcp_script if name == 'daecore-mcp' else None,
    )

    command, args = render_mod._mcp_invocation('ignored')
    assert command == mcp_script
    assert args == []


def test_base_python_executable_none_when_not_venv(monkeypatch):
    """No venv (base_prefix == prefix) means no sweep to escape -> None."""
    monkeypatch.setattr(render_mod.sys, 'base_prefix', render_mod.sys.prefix)
    assert render_mod._base_python_executable() is None


def test_resolve_relay_path_finds_source_tree_relay():
    """The relay script must be locatable in the source tree."""
    path = render_mod._resolve_relay_path()
    assert path is not None
    assert path.replace('\\', '/').endswith('daecore/scripts/mcp_relay.py')
    assert Path(path).is_file()


def test_claude_mcp_template_renders_relay_and_daecore_cli(monkeypatch, tmp_path):
    """The full Claude template, with the relay resolvers active, must render the
    non-venv relay command against the STABLE relay path + the DAECORE_CLI env
    so the relay can cold-start the daemon."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'dhome'))
    base_python = (tmp_path / 'base-python.exe').as_posix()
    relay_script = (tmp_path / 'mcp_relay.py').as_posix()
    daecore_cli = (tmp_path / 'daecore.exe').as_posix()
    monkeypatch.setattr(render_mod, '_base_python_executable', lambda: base_python)
    monkeypatch.setattr(render_mod, '_resolve_relay_path', lambda: relay_script)
    monkeypatch.setattr(render_mod.shutil, 'which', lambda _name: None)
    monkeypatch.setattr(
        render_mod, '_console_script',
        lambda name: daecore_cli if name == 'daecore' else None,
    )
    config_path = ROOT / 'daecore.toml'
    params = build_render_params(daecore_version='0.0.0-test', config_path=str(config_path))
    rendered = render(_load_claude_mcp_template(), params)
    data = json.loads(rendered)
    value = data['patches'][0]['value']

    assert value['command'] == base_python
    assert value['args'] == [str(render_mod.relay_script_path())]
    assert value['args'] != [relay_script], 'must not bake the versioned-runtime relay path'
    assert value['env']['DAECORE_CLI'] == daecore_cli
    assert value['env']['DAECORE_CONFIG'] == str(config_path).replace('\\', '/')
