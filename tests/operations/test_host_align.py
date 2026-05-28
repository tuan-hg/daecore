from __future__ import annotations

import json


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


def test_default_host_config_paths_include_project_codex_shadow(tmp_path, monkeypatch):
    from daecore.operations.host_align import default_host_config_paths

    fake_home = tmp_path / "home"
    monkeypatch.setattr("pathlib.Path.home", lambda: fake_home)

    assert default_host_config_paths(tmp_path) == [
        tmp_path / ".mcp.json",
        tmp_path / ".codex" / "config.toml",
        fake_home / ".codex" / "config.toml",
    ]


def test_host_alignment_default_command_uses_active_runtime_script(tmp_path, monkeypatch):
    from daecore.operations import host_align
    from daecore.operations.host_align import align_hosts

    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    python = scripts / "python.exe"
    mcp = scripts / "daecore-mcp.exe"
    python.write_text("", encoding="utf-8")
    mcp.write_text("", encoding="utf-8")
    monkeypatch.setattr(host_align.sys, "platform", "win32")
    monkeypatch.setattr(host_align.sys, "executable", str(python))
    monkeypatch.setattr(host_align.shutil, "which", lambda name: "C:/bin/daecore-mcp.exe")

    mcp_json = tmp_path / ".mcp.json"
    mcp_json.write_text(
        json.dumps({"mcpServers": {"daecore": {"command": "old-python", "args": []}}}),
        encoding="utf-8",
    )

    report = align_hosts([mcp_json], apply=True)
    data = json.loads(mcp_json.read_text(encoding="utf-8"))

    assert report.changed == 1
    assert data["mcpServers"]["daecore"]["command"] == str(mcp).replace("\\", "/")
    assert data["mcpServers"]["daecore"]["args"] == []
