from __future__ import annotations

import json
from types import SimpleNamespace


def test_host_alignment_reports_drift_without_writing(tmp_path):
    from daecore.operations.host_align import align_hosts

    canonical = "daecore-mcp"
    mcp_json = tmp_path / ".mcp.json"
    mcp_json.write_text(
        json.dumps({"mcpServers": {"daecore": {"command": "old-python", "args": ["-m", "old"]}}}),
        encoding="utf-8",
    )

    report = align_hosts([mcp_json], canonical_command=canonical, apply=False)

    assert report.changed == 0
    assert report.drifted == 1
    assert report.hosts[0].drift is True
    assert "old-python" in mcp_json.read_text(encoding="utf-8")


def test_host_alignment_apply_updates_known_mcp_json(tmp_path):
    from daecore.operations.host_align import align_hosts

    mcp_json = tmp_path / ".mcp.json"
    mcp_json.write_text(
        json.dumps({"mcpServers": {"daecore": {"command": "old-python", "args": ["-m", "old"]}}}),
        encoding="utf-8",
    )

    report = align_hosts([mcp_json], canonical_command="daecore-mcp", apply=True)
    data = json.loads(mcp_json.read_text(encoding="utf-8"))

    assert report.changed == 1
    assert data["mcpServers"]["daecore"]["command"] == "daecore-mcp"
    assert data["mcpServers"]["daecore"]["args"] == []


def test_host_alignment_restamps_mcp_json_content_hash(tmp_path):
    from daecore.operations.host_align import align_hosts

    mcp_json = tmp_path / ".mcp.json"
    mcp_json.write_text(
        json.dumps(
            {
                "_daecore_setup_content_hash": "old",
                "_daecore_setup_hash_basis": 2,
                "_daecore_setup_template_hash": "template",
                "mcpServers": {
                    "daecore": {
                        "_daecore_owned": "claude.mcp.daecore@1",
                        "command": "old-python",
                        "args": ["-m", "old"],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    align_hosts([mcp_json], canonical_command="daecore-mcp", apply=True)
    data = json.loads(mcp_json.read_text(encoding="utf-8"))

    assert data["_daecore_setup_content_hash"] != "old"


def test_host_alignment_restamps_aligned_mcp_json_content_hash(tmp_path):
    from daecore.operations.host_align import align_hosts

    mcp_json = tmp_path / ".mcp.json"
    mcp_json.write_text(
        json.dumps(
            {
                "_daecore_setup_content_hash": "old",
                "_daecore_setup_hash_basis": 2,
                "_daecore_setup_template_hash": "template",
                "mcpServers": {
                    "daecore": {
                        "_daecore_owned": "claude.mcp.daecore@1",
                        "command": "daecore-mcp",
                        "args": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    report = align_hosts([mcp_json], canonical_command="daecore-mcp", apply=True)
    data = json.loads(mcp_json.read_text(encoding="utf-8"))

    assert report.changed == 1
    assert data["_daecore_setup_content_hash"] != "old"


def test_host_alignment_triggers_daemon_restart_probe_when_changed(tmp_path, monkeypatch):
    """`apply=True` + changed>0 → restart probe fires; marker is written."""
    from daecore.operations import host_align
    from daecore.operations.host_align import align_hosts

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))

    mcp_json = tmp_path / ".mcp.json"
    mcp_json.write_text(
        json.dumps({"mcpServers": {"daecore": {"command": "old-python", "args": []}}}),
        encoding="utf-8",
    )

    restart_calls: list[int] = []

    def fake_restart() -> bool:
        restart_calls.append(1)
        return True

    report = align_hosts(
        [mcp_json],
        canonical_command="daecore-mcp",
        apply=True,
        restart_daemon_fn=fake_restart,
    )

    assert report.changed == 1
    assert restart_calls == [1]
    # Marker was written next to DAECORE_HOME/state/.
    marker = host_align.align_marker_path()
    assert marker.exists()
    data = json.loads(marker.read_text(encoding="utf-8"))
    assert data["changed"] == 1
    assert isinstance(data.get("epoch"), int)


def test_host_alignment_does_not_restart_when_nothing_changed(tmp_path, monkeypatch):
    """No drift → no restart, no marker write."""
    from daecore.operations import host_align
    from daecore.operations.host_align import align_hosts

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))

    mcp_json = tmp_path / ".mcp.json"
    mcp_json.write_text(
        json.dumps({"mcpServers": {"daecore": {"command": "daecore-mcp", "args": []}}}),
        encoding="utf-8",
    )

    restart_calls: list[int] = []
    marker_calls: list[int] = []

    def fake_restart() -> bool:
        restart_calls.append(1)
        return True

    def fake_marker(changed: int, fingerprint):  # noqa: ARG001
        marker_calls.append(changed)
        return None

    report = align_hosts(
        [mcp_json],
        canonical_command="daecore-mcp",
        apply=True,
        restart_daemon_fn=fake_restart,
        write_marker_fn=fake_marker,
    )

    assert report.changed == 0
    assert restart_calls == []
    assert marker_calls == []
    # Default marker path also should not exist for this run.
    marker = host_align.align_marker_path()
    assert not marker.exists()


def test_host_alignment_apply_false_does_not_write_marker(tmp_path, monkeypatch):
    """Dry-run (`apply=False`) never side-effects the marker / restart."""
    from daecore.operations import host_align
    from daecore.operations.host_align import align_hosts

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))

    mcp_json = tmp_path / ".mcp.json"
    mcp_json.write_text(
        json.dumps({"mcpServers": {"daecore": {"command": "old-python", "args": []}}}),
        encoding="utf-8",
    )

    restart_calls: list[int] = []

    def fake_restart() -> bool:
        restart_calls.append(1)
        return True

    report = align_hosts(
        [mcp_json],
        canonical_command="daecore-mcp",
        apply=False,
        restart_daemon_fn=fake_restart,
    )

    assert report.drifted == 1
    assert report.changed == 0
    assert restart_calls == []
    assert not host_align.align_marker_path().exists()


def test_host_alignment_preview_renders_drift_as_warning_not_failure(
    tmp_path, monkeypatch, capsys,
):
    from daecore.cli import align_commands
    from daecore.operations.host_align import HostAlignReport, HostConfigResult

    path = tmp_path / "config.toml"
    report = HostAlignReport(
        hosts=[
            HostConfigResult(
                path=str(path),
                found=True,
                drift=True,
                changed=False,
                detail="command points at an older runtime",
            )
        ],
    )
    monkeypatch.setattr(align_commands, "align_hosts", lambda *_a, **_kw: report)

    code = align_commands.cmd_hosts(
        SimpleNamespace(config=[str(path)], apply=False, format="text")
    )

    rendered = capsys.readouterr().out
    assert code == 0
    assert "\u25b2" in rendered
    assert "\u2717" not in rendered
    assert "host alignment checked \u00b7 1 checked \u00b7 1 drifted" in rendered


def test_host_alignment_apply_has_one_connected_lifecycle_verdict(
    tmp_path, monkeypatch, capsys,
):
    from daecore.cli import align_commands
    from daecore.operations.host_align import HostAlignReport, HostConfigResult

    path = tmp_path / "config.toml"
    plan = HostAlignReport(
        hosts=[
            HostConfigResult(
                path=str(path), found=True, drift=True, changed=False,
                detail="older runtime",
            )
        ]
    )
    applied = HostAlignReport(
        hosts=[
            HostConfigResult(
                path=str(path), found=True, drift=False, changed=True,
                detail="aligned",
            )
        ]
    )
    reports = iter((plan, applied))
    monkeypatch.setattr(align_commands, "align_hosts", lambda *_a, **_kw: next(reports))

    code = align_commands.cmd_hosts(
        SimpleNamespace(config=[str(path)], apply=True, format="text")
    )

    rendered = capsys.readouterr().out
    assert code == 0
    assert rendered.count("lifecycle: Host configuration") == 1
    assert rendered.count("  Success! —") == 1


def test_read_align_marker_returns_none_when_absent(tmp_path, monkeypatch):
    """`read_align_marker()` is None-safe — daemon-health check relies on this."""
    from daecore.operations.host_align import read_align_marker

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "empty-home"))
    assert read_align_marker() is None


def test_host_alignment_scopes_codex_toml_to_daecore_section(tmp_path):
    from daecore.operations.host_align import align_hosts

    config = tmp_path / "config.toml"
    config.write_text(
        "\n".join(
            [
                "[mcp_servers.node_repl]",
                "command = 'node_repl.exe'",
                "args = []",
                "",
                "[mcp_servers.daecore]",
                "command = 'old-python'",
                "args = ['-m', 'daecore.scripts.mcp_launcher']",
                "",
            ]
        ),
        encoding="utf-8",
    )

    report = align_hosts([config], canonical_command="daecore-mcp", apply=True)
    text = config.read_text(encoding="utf-8")

    assert report.changed == 1
    assert "node_repl.exe" in text
    assert "command = 'daecore-mcp'" in text


def test_host_alignment_accepts_setup_rendered_codex_args(tmp_path):
    """The setup renderer's JSON-style TOML array is semantically canonical."""
    from daecore.operations.host_align import align_hosts
    from daecore.setup.merge.toml_block import TomlBlockEngine

    relay = str(tmp_path / "relay.py")
    template = "\n".join(
        [
            "# _daecore_owned: codex.mcp_servers.daecore@1",
            "[mcp_servers.daecore]",
            "command = 'pythonw'",
            f'args = ["{relay.replace(chr(92), chr(92) * 2)}"]',
            "",
        ]
    )
    payload = TomlBlockEngine().plan(
        None,
        template,
        "1.0.0",
        template_hash="aa11bb22",
    ).payload
    config = tmp_path / "config.toml"
    config.write_text(payload, encoding="utf-8")

    report = align_hosts(
        [config],
        canonical_command="pythonw",
        canonical_args=[relay],
        apply=False,
    )

    assert report.drifted == 0


def test_host_alignment_codex_apply_converges_with_setup(tmp_path, monkeypatch):
    """A runtime-host repair must not make setup classify its own block as custom."""
    from daecore.operations.host_align import align_hosts
    from daecore.setup.merge.toml_block import TomlBlockEngine
    from daecore.setup.merge.types import MergeAction

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    engine = TomlBlockEngine()
    old_template = "\n".join(
        [
            "# _daecore_owned: codex.mcp_servers.daecore@1",
            "[mcp_servers.daecore]",
            "command = 'old-python'",
            "args = []",
            "",
        ]
    )
    config = tmp_path / "config.toml"
    config.write_text(
        engine.plan(None, old_template, "1.0.0", template_hash="aa11bb22").payload,
        encoding="utf-8",
    )
    relay = str(tmp_path / "relay.py")

    report = align_hosts(
        [config],
        canonical_command="pythonw",
        canonical_args=[relay],
        apply=True,
        restart_daemon_fn=lambda: False,
    )

    canonical_template = "\n".join(
        [
            "# _daecore_owned: codex.mcp_servers.daecore@1",
            "[mcp_servers.daecore]",
            "command = 'pythonw'",
            f'args = ["{relay.replace(chr(92), chr(92) * 2)}"]',
            "",
        ]
    )
    setup_plan = engine.plan(
        config.read_text(encoding="utf-8"),
        canonical_template,
        "1.0.0",
        template_hash="aa11bb22",
    )

    assert report.changed == 1
    assert setup_plan.action is MergeAction.NOOP


def test_host_alignment_restamps_aligned_codex_content_hash(tmp_path, monkeypatch):
    """An aligned transport with stale ownership metadata is still repairable."""
    from daecore.operations.host_align import align_hosts
    from daecore.setup.merge.toml_block import TomlBlockEngine
    from daecore.setup.merge.types import MergeAction

    monkeypatch.setenv("DAECORE_HOME", str(tmp_path / "home"))
    engine = TomlBlockEngine()
    template = "\n".join(
        [
            "# _daecore_owned: codex.mcp_servers.daecore@1",
            "[mcp_servers.daecore]",
            "command = 'pythonw'",
            "args = []",
            "",
        ]
    )
    payload = engine.plan(
        None,
        template,
        "1.0.0",
        template_hash="aa11bb22",
    ).payload
    _, remainder = payload.split("\n", 1)
    payload = (
        "# daecore-setup-template: v1.0.0 sha:aa11bb22 content_hash:deadbeef\n"
        + remainder
    )
    config = tmp_path / "config.toml"
    config.write_text(payload, encoding="utf-8")

    report = align_hosts(
        [config],
        canonical_command="pythonw",
        canonical_args=[],
        apply=True,
        restart_daemon_fn=lambda: False,
    )
    setup_plan = engine.plan(
        config.read_text(encoding="utf-8"),
        template,
        "1.0.0",
        template_hash="aa11bb22",
    )

    assert report.changed == 1
    assert setup_plan.action is MergeAction.NOOP


def test_default_host_config_paths_are_user_scoped_only(tmp_path, monkeypatch):
    """Alignment never targets a project tree: a host file there is
    user-authored by definition, and rewriting one was the last
    project-scoped mutation left after setup went user-scoped."""
    from daecore.operations.host_align import default_host_config_paths

    fake_home = tmp_path / "home"
    monkeypatch.setattr("pathlib.Path.home", lambda: fake_home)

    assert default_host_config_paths() == [
        fake_home / ".codex" / "config.toml",
    ]


def test_host_alignment_default_command_uses_relay_form_when_available(tmp_path, monkeypatch):
    """Default canonical derives from render, preferring the relay form over the console script.

    When both the base interpreter and relay script resolve (venv install), align
    treats ``(base_python, [relay_path])`` as canonical — the same pair that setup
    writes at install time. This prevents ``daecore doctor``'s auto-align from
    clobbering the relay launcher back to the direct console script.
    """
    import daecore.setup.render as render_mod
    from daecore.operations.host_align import align_hosts

    relay = tmp_path / "mcp_relay.py"
    relay.write_text("", encoding="utf-8")
    base_python = tmp_path / "base_python.exe"
    base_python.write_text("", encoding="utf-8")

    monkeypatch.setattr(render_mod, "_mcp_invocation", lambda _exe: (str(base_python), [str(relay)]))

    mcp_json = tmp_path / ".mcp.json"
    mcp_json.write_text(
        json.dumps({"mcpServers": {"daecore": {"command": "old-python", "args": []}}}),
        encoding="utf-8",
    )

    report = align_hosts([mcp_json], apply=True)
    data = json.loads(mcp_json.read_text(encoding="utf-8"))

    expected_command = str(base_python).replace("\\", "/")
    assert report.changed == 1
    assert data["mcpServers"]["daecore"]["command"] == expected_command
    assert data["mcpServers"]["daecore"]["args"] == [str(relay)]


def test_host_alignment_relay_form_is_idempotent(tmp_path, monkeypatch):
    """align treats the relay form as canonical — no drift when the config already uses it.

    Verifies the clobber loop is broken: running align against a config that
    was written by setup must be a no-op, not a rewrite.
    """
    import daecore.setup.render as render_mod
    from daecore.operations.host_align import align_hosts

    relay = tmp_path / "mcp_relay.py"
    relay.write_text("", encoding="utf-8")
    base_python = tmp_path / "base_python.exe"
    base_python.write_text("", encoding="utf-8")
    relay_str = str(relay)
    base_python_str = str(base_python).replace("\\", "/")

    monkeypatch.setattr(render_mod, "_mcp_invocation", lambda _exe: (str(base_python), [relay_str]))

    mcp_json = tmp_path / ".mcp.json"
    mcp_json.write_text(
        json.dumps({"mcpServers": {"daecore": {"command": base_python_str, "args": [relay_str]}}}),
        encoding="utf-8",
    )

    report = align_hosts([mcp_json], apply=True)

    assert report.drifted == 0
    assert report.changed == 0


def test_host_alignment_default_command_falls_back_to_console_script(tmp_path, monkeypatch):
    """Default canonical falls back to the console-script form when relay is unavailable.

    On non-venv installs (pipx, system-wide) neither the base interpreter nor
    the relay script resolution in _mcp_invocation yields a relay path, so
    ``(console_script, [])`` is the correct canonical — matching the form setup
    would write in that install shape.
    """
    import daecore.setup.render as render_mod
    from daecore.operations import host_align
    from daecore.operations.host_align import align_hosts

    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    python = scripts / "python.exe"
    mcp = scripts / "daecore-mcp.exe"
    python.write_text("", encoding="utf-8")
    mcp.write_text("", encoding="utf-8")
    mcp_posix = str(mcp).replace("\\", "/")

    # Simulate non-venv / no-relay install: _mcp_invocation returns the console script.
    monkeypatch.setattr(render_mod, "_mcp_invocation", lambda _exe: (mcp_posix, []))
    monkeypatch.setattr(host_align.sys, "executable", str(python))

    mcp_json = tmp_path / ".mcp.json"
    mcp_json.write_text(
        json.dumps({"mcpServers": {"daecore": {"command": "old-python", "args": ["-m", "old"]}}}),
        encoding="utf-8",
    )

    report = align_hosts([mcp_json], apply=True)
    data = json.loads(mcp_json.read_text(encoding="utf-8"))

    assert report.changed == 1
    assert data["mcpServers"]["daecore"]["command"] == mcp_posix
    assert data["mcpServers"]["daecore"]["args"] == []
