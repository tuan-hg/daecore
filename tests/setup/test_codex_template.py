from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_codex_template() -> str:
    template_path = (
        ROOT / "src" / "daecore" / "setup" / "templates" / "codex" / "config.toml.patch"
    )
    return template_path.read_text(encoding="utf-8")


def _count_approval_mode_assignments(rendered: str, value: str) -> int:
    """Count TOML `approval_mode = "<value>"` ASSIGNMENT lines only.

    A whole-text substring search would also match the template's own
    explanatory comment, which quotes `approval_mode = "auto"` as a
    hand-editing example regardless of the value actually rendered --
    inflating the count by one and making the test fragile to comment
    wording. Matching the full stripped line excludes any `#`-prefixed
    comment line while still catching a missed substitution on a real
    tool block (which would leave the raw `{{codex_approval_mode}}`
    placeholder, not this exact assignment)."""
    target = f'approval_mode = "{value}"'
    return sum(1 for line in rendered.splitlines() if line.strip() == target)


def _wired_tool_names(rendered: str) -> tuple[str, ...]:
    """The Daecore tool names the template declares an approval block for."""
    return tuple(
        re.findall(r'^\[mcp_servers\.daecore\.tools\.([a-z_]+)\]$',
                   rendered, flags=re.MULTILINE)
    )


# How many Daecore tool blocks the template declares. Derived rather than
# written down: the assertions below are "EVERY block flipped", and a literal
# count silently becomes "all but the new one" the next time a tool is wired.
_TOOL_BLOCKS = len(_wired_tool_names(_load_codex_template()))


def test_codex_template_wires_only_current_public_tools():
    """Every approval block must name a tool the server actually exposes.

    A block for a retired tool is not inert: it persists into the operator's
    `~/.codex/config.toml` as a Daecore-owned region, so a name that no longer
    resolves would sit there as permanent unreachable configuration.
    """
    from daecore.server.tool_inventory import PUBLIC_MCP_TOOL_NAMES

    wired = _wired_tool_names(_load_codex_template())
    assert wired, 'template declares no Daecore tool blocks'
    assert len(set(wired)) == len(wired), f'duplicate tool blocks: {wired}'
    assert set(wired) <= set(PUBLIC_MCP_TOOL_NAMES), (
        f'unknown tools wired: {sorted(set(wired) - set(PUBLIC_MCP_TOOL_NAMES))}'
    )


def test_codex_render_params_prefers_non_venv_relay(monkeypatch, tmp_path):
    """Codex config, like the MCP host configs, must render the non-venv relay
    command (base interpreter + the STABLE relay script path) when both
    resolve -- never the versioned runtime's own relay copy
    `_resolve_relay_path` located, which the side-by-side updater's keep-2 GC
    can later sweep, dangling a wired host."""
    import json as _json

    from daecore.setup import render as render_mod

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "dhome"))
    base_python = (tmp_path / "base-python.exe").as_posix()
    relay_script = (tmp_path / "mcp_relay.py").as_posix()
    monkeypatch.setattr(render_mod, "_base_python_executable", lambda: base_python)
    monkeypatch.setattr(render_mod, "_resolve_relay_path", lambda: relay_script)

    params = render_mod.build_render_params(daecore_version="0.0.0-test")

    assert params.codex_command == base_python
    assert params.codex_args == _json.dumps([str(render_mod.relay_script_path())])
    assert params.codex_args != f'["{relay_script}"]'


def test_codex_render_params_prefers_console_script_when_on_path(monkeypatch, tmp_path):
    """Console-script fallback (non-venv install): relay resolvers stubbed absent."""
    from daecore.setup import render as render_mod

    mcp_script = (tmp_path / "daecore-mcp.exe").as_posix()
    monkeypatch.setattr(render_mod, "_base_python_executable", lambda: None)
    monkeypatch.setattr(render_mod, "_resolve_relay_path", lambda: None)
    monkeypatch.setattr(
        render_mod,
        "_console_script",
        lambda name: mcp_script if name == "daecore-mcp" else None,
    )

    params = render_mod.build_render_params(daecore_version="0.0.0-test")

    assert params.codex_command == mcp_script
    assert params.codex_args == "[]"


def test_codex_render_params_falls_back_to_python_module(monkeypatch, tmp_path):
    from daecore.setup import render as render_mod

    monkeypatch.setattr(render_mod, "_base_python_executable", lambda: None)
    monkeypatch.setattr(render_mod, "_resolve_relay_path", lambda: None)
    monkeypatch.setattr(render_mod, "_console_script", lambda _name: None)
    monkeypatch.setattr(render_mod.sys, "executable", str(tmp_path / "python.exe"))

    params = render_mod.build_render_params(daecore_version="0.0.0-test")

    assert Path(params.codex_command.replace("/", "\\") if render_mod.sys.platform == "win32" else params.codex_command)
    assert params.codex_args == '["-m", "daecore.scripts.mcp_launcher"]'


# === Tool `approval_mode` — Daecore-config-rendered, not hand-edited ===
#
# `approval_mode` used to be a static "approve" literal in the template that
# docs told operators to hand-edit to "auto". `daecore update` runs setup's
# force-converge (exact owned hosts plus `--yes --force`), which re-renders every
# Daecore-owned block from scratch on every invocation, silently discarding
# that hand-edit. These tests cover the fix: `approval_mode` is now a
# Daecore-config value (`SetupConfig.codex_approval_mode`, `[setup.codex]
# approval_mode` in daecore.toml) that the template renders, so force-converge
# reproduces the operator's choice instead of resetting it.


def test_codex_template_default_approval_mode_renders_approve():
    """No operator override in daecore.toml -> every Daecore tool block keeps
    Codex's own interactive-approval default. Counts every block so a
    substitution miss on any single line doesn't slip through as a partial
    pass, and checks for the raw placeholder so a missed `as_mapping()` key
    would fail loudly instead of shipping `{{codex_approval_mode}}` verbatim
    into `~/.codex/config.toml`."""
    from daecore.setup.render import build_render_params, render

    params = build_render_params(daecore_version='0.0.0-test')
    rendered = render(_load_codex_template(), params)

    assert '{{codex_approval_mode}}' not in rendered
    assert _count_approval_mode_assignments(rendered, 'approve') == _TOOL_BLOCKS
    assert _count_approval_mode_assignments(rendered, 'auto') == 0


def test_codex_template_config_auto_renders_all_tool_blocks():
    """`[setup.codex] approval_mode = "auto"` must flip EVERY tool block --
    the template renders one Daecore-config value uniformly; there is no
    per-tool override."""
    from daecore.setup.render import build_render_params, render

    params = build_render_params(daecore_version='0.0.0-test', codex_approval_mode='auto')
    rendered = render(_load_codex_template(), params)

    assert _count_approval_mode_assignments(rendered, 'auto') == _TOOL_BLOCKS
    assert _count_approval_mode_assignments(rendered, 'approve') == 0


def test_codex_template_force_converge_preserves_persisted_auto_setting(
    tmp_path, monkeypatch,
):
    """The preservation guarantee: `daecore update` internally runs `setup
    exact owned hosts with `--yes --force`, which re-renders the Codex block from scratch
    on EVERY run. Simulate two independent `daecore setup` invocations (the
    initial run, then the force-converge run `update` triggers) that both
    load the SAME persisted daecore.toml from disk -- if the render path
    silently fell back to the "approve" default instead of reading the
    persisted config, the second run would revert the operator's choice,
    which is exactly the bug this fix closes."""
    from daecore.setup.config import load_setup_config
    from daecore.setup.render import build_render_params, render

    system_home = tmp_path / 'home'
    system_home.mkdir()
    _redirect_setup_config_home(monkeypatch, system_home)
    toml_path = system_home / 'daecore.toml'
    toml_path.write_text(
        'schema_version = 2\n[setup.codex]\napproval_mode = "auto"\n',
        encoding='utf-8',
    )

    for _ in range(2):  # two independent load -> render cycles, same file on disk
        setup_config = load_setup_config()
        assert setup_config.codex_approval_mode == 'auto'
        params = build_render_params(
            daecore_version='0.0.0-test',
            codex_approval_mode=setup_config.codex_approval_mode,
        )
        rendered = render(_load_codex_template(), params)
        assert _count_approval_mode_assignments(rendered, 'auto') == _TOOL_BLOCKS
        assert _count_approval_mode_assignments(rendered, 'approve') == 0


def test_load_setup_config_rejects_invalid_codex_approval_mode(
    tmp_path, monkeypatch,
):
    """A typo'd or invalid `[setup.codex] approval_mode` must fail the config
    load with a clear error, not silently coerce to a default or render a
    value Codex itself would reject."""
    from daecore.setup.config import load_setup_config

    system_home = tmp_path / 'home'
    system_home.mkdir()
    _redirect_setup_config_home(monkeypatch, system_home)
    toml_path = system_home / 'daecore.toml'
    toml_path.write_text(
        'schema_version = 2\n[setup.codex]\napproval_mode = "yolo"\n',
        encoding='utf-8',
    )

    with pytest.raises(ValueError, match='approval_mode'):
        load_setup_config()


def _redirect_setup_config_home(monkeypatch, system_home: Path) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(system_home))


def test_load_setup_config_global_only_survives_unrelated_cwd(
    monkeypatch,
    tmp_path,
):
    from daecore.setup.config import load_setup_config
    from daecore.setup.render import build_render_params, render

    system_home = tmp_path / 'system-home'
    system_home.mkdir()
    (system_home / 'daecore.toml').write_text(
        'schema_version = 2\n[setup.codex]\napproval_mode = "auto"\n',
        encoding='utf-8',
    )
    unrelated = tmp_path / 'unrelated-workspace'
    unrelated.mkdir()
    _redirect_setup_config_home(monkeypatch, system_home)
    monkeypatch.chdir(unrelated)

    setup_config = load_setup_config()
    rendered = render(
        _load_codex_template(),
        build_render_params(
            daecore_version='0.0.0-test',
            codex_approval_mode=setup_config.codex_approval_mode,
        ),
    )

    assert setup_config.codex_approval_mode == 'auto'
    assert _count_approval_mode_assignments(rendered, 'auto') == _TOOL_BLOCKS
    assert _count_approval_mode_assignments(rendered, 'approve') == 0


def test_workspace_setup_leaves_are_inert(monkeypatch, tmp_path):
    """[setup.*] lives in the configuration authority only; a launch
    directory's daecore.toml never contributes setup leaves."""
    from daecore.setup.config import SetupConfig, load_setup_config

    system_home = tmp_path / 'system-home'
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'daecore.toml').write_text(
        '[setup.daemon]\nport = 8123\n\n[setup.codex]\napproval_mode = "auto"\n',
        encoding='utf-8',
    )
    _redirect_setup_config_home(monkeypatch, system_home)
    monkeypatch.chdir(workspace)

    assert load_setup_config() == SetupConfig()


def test_global_setup_leaves_govern_despite_workspace_file(monkeypatch, tmp_path):
    from daecore.setup.config import load_setup_config

    system_home = tmp_path / 'system-home'
    system_home.mkdir()
    (system_home / 'daecore.toml').write_text(
        'schema_version = 2\n[setup.daemon]\nport = 7001\nbind_host = "127.0.0.2"\n'
        '\n[setup.codex]\napproval_mode = "auto"\n',
        encoding='utf-8',
    )
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'daecore.toml').write_text(
        '[setup.daemon]\nport = 8124\n\n[setup.codex]\napproval_mode = "approve"\n',
        encoding='utf-8',
    )
    _redirect_setup_config_home(monkeypatch, system_home)
    monkeypatch.chdir(workspace)

    setup_config = load_setup_config()

    assert setup_config.daemon_port == 7001
    assert setup_config.daemon_bind_host == '127.0.0.2'
    assert setup_config.codex_approval_mode == 'auto'


def test_invalid_global_approval_names_source_file(monkeypatch, tmp_path):
    from daecore.setup.config import load_setup_config

    system_home = tmp_path / 'system-home'
    system_home.mkdir()
    global_path = system_home / 'daecore.toml'
    global_path.write_text(
        'schema_version = 2\n[setup.codex]\napproval_mode = "invalid-global"\n',
        encoding='utf-8',
    )
    _redirect_setup_config_home(monkeypatch, system_home)

    with pytest.raises(ValueError, match=re.escape(str(global_path))):
        load_setup_config()


def test_invalid_workspace_setup_value_never_raises(monkeypatch, tmp_path):
    from daecore.setup.config import SetupConfig, load_setup_config

    system_home = tmp_path / 'system-home'
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'daecore.toml').write_text(
        '[setup.codex]\napproval_mode = "invalid-workspace"\n',
        encoding='utf-8',
    )
    _redirect_setup_config_home(monkeypatch, system_home)
    monkeypatch.chdir(workspace)

    assert load_setup_config() == SetupConfig()


def test_parse_error_names_the_global_setup_config_file(monkeypatch, tmp_path):
    from daecore.setup.config import load_setup_config

    system_home = tmp_path / 'system-home'
    system_home.mkdir()
    global_path = system_home / 'daecore.toml'
    global_path.write_text('[setup.codex\n', encoding='utf-8')
    _redirect_setup_config_home(monkeypatch, system_home)

    with pytest.raises(ValueError) as exc_info:
        load_setup_config()

    assert str(global_path) in str(exc_info.value)


def test_broken_workspace_toml_never_blocks_setup_config(monkeypatch, tmp_path):
    from daecore.setup.config import SetupConfig, load_setup_config

    system_home = tmp_path / 'system-home'
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    (workspace / 'daecore.toml').write_text('[setup.codex\n', encoding='utf-8')
    _redirect_setup_config_home(monkeypatch, system_home)
    monkeypatch.chdir(workspace)

    assert load_setup_config() == SetupConfig()


def test_load_setup_config_missing_global_and_workspace_uses_defaults(
    monkeypatch,
    tmp_path,
):
    from daecore.setup.config import SetupConfig, load_setup_config

    system_home = tmp_path / 'system-home'
    workspace = tmp_path / 'workspace'
    workspace.mkdir()
    _redirect_setup_config_home(monkeypatch, system_home)
    monkeypatch.chdir(workspace)

    assert load_setup_config() == SetupConfig()
