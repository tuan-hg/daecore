from __future__ import annotations

from pathlib import Path

import pytest

import daecore.admission.cascade as admission
import daecore.admission.ignore_policy as ignore_policy
from daecore.retrieval import indexer, workspace_resolution
from daecore.workspace.registry import WorkspaceEntry


def test_existing_unreadable_ignore_policy_is_not_treated_as_absent(
    tmp_path, monkeypatch,
):
    policy = tmp_path / ".daecoreignore"
    policy.write_text("private/**\n", encoding="utf-8")
    real_read_bytes = Path.read_bytes

    def _read_bytes(path, *args, **kwargs):
        if path.name == ".daecoreignore":
            raise PermissionError("denied")
        return real_read_bytes(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_bytes", _read_bytes)
    with pytest.raises(ignore_policy.UnreadableIgnoreFileError, match="could not read"):
        ignore_policy.load_ignore_rules(tmp_path)


def test_workspace_resolution_propagates_unreadable_ignore_policy(
    tmp_path, monkeypatch,
):
    (tmp_path / "docs").mkdir()
    (tmp_path / "daecore.toml").write_text(
        'schema_version = 1\n[discovery]\ncascade = false\n'
        '[[sources]]\nname = "docs"\npath = "docs"\n',
        encoding="utf-8",
    )
    entry = WorkspaceEntry(
        workspace_id="ws",
        display_name="workspace",
        root_path=str(tmp_path),
        sources_origin="toml",
    )

    def _denied(_root):
        raise ignore_policy.UnreadableIgnoreFileError("denied")

    monkeypatch.setattr(ignore_policy, "load_ignore_policy", _denied)
    with pytest.raises(ignore_policy.UnreadableIgnoreFileError, match="denied"):
        indexer._resolve_workspace_config(entry, embedder_model="embedder")


def test_ignore_policy_drift_between_hybrid_lanes_aborts_resolution(
    tmp_path, monkeypatch,
):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "guide.md").write_text("# Guide\n", encoding="utf-8")
    (tmp_path / ".daecoreignore").write_text("", encoding="utf-8")
    (tmp_path / "daecore.toml").write_text(
        'schema_version = 1\n[[sources]]\nname = "docs"\npath = "docs"\n',
        encoding="utf-8",
    )
    entry = WorkspaceEntry("ws", "workspace", str(tmp_path), sources_origin="toml")
    real_report = workspace_resolution._discovery_lane_report

    def _change_policy(*args, **kwargs):
        (tmp_path / ".daecoreignore").write_text("docs/guide.md\n", encoding="utf-8")
        return real_report(*args, **kwargs)

    monkeypatch.setattr(workspace_resolution, "_discovery_lane_report", _change_policy)
    with pytest.raises(indexer.DiscoveryInputsChangedError, match="changed"):
        indexer._resolve_workspace_config(entry, embedder_model="embedder")


def test_ignore_policy_directory_marks_discovery_snapshot_incomplete(tmp_path):
    (tmp_path / ".daecoreignore").mkdir()

    report = admission.classify_workspace(tmp_path, embed_fn=None)

    assert report.discovery_inventory is not None
    assert report.discovery_inventory.complete is False
    assert report.discovery_inventory.error == "IsADirectoryError"


def test_invalid_ignore_policy_aborts_before_admission(tmp_path):
    (tmp_path / ".daecoreignore").write_bytes(b"\xff")

    with pytest.raises(ignore_policy.InvalidIgnoreFileError, match="valid UTF-8"):
        admission.classify_workspace(tmp_path, embed_fn=None)
