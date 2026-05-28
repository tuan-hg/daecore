from __future__ import annotations

from pathlib import Path


def test_codex_render_params_prefers_console_script_when_on_path(monkeypatch, tmp_path):
    from daecore.setup import render as render_mod

    mcp_script = (tmp_path / "daecore-mcp.exe").as_posix()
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

    monkeypatch.setattr(render_mod, "_console_script", lambda _name: None)
    monkeypatch.setattr(render_mod.sys, "executable", str(tmp_path / "python.exe"))

    params = render_mod.build_render_params(daecore_version="0.0.0-test")

    assert Path(params.codex_command.replace("/", "\\") if render_mod.sys.platform == "win32" else params.codex_command)
    assert params.codex_args == '["-m", "daecore.scripts.mcp_launcher"]'
