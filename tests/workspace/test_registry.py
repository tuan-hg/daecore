"""Unit tests for the global workspace registry."""
from __future__ import annotations

import pytest

from daecore.workspace.registry import (
    WorkspaceEntry,
    Registry,
    load_registry,
    register_workspace,
    registry_exists,
    registry_path,
    save_registry,
)


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    """Point DAECORE_HOME at an isolated temp dir for every test."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    return tmp_path


def _entry(pid="ws-aaa", name="repo-a", root="C:\\projects\\repo-a", **kw):
    return WorkspaceEntry(workspace_id=pid, display_name=name, root_path=root, **kw)


class TestLoadSave:
    def test_no_file_is_single_repo_mode(self):
        assert load_registry() is None
        assert registry_exists() is False

    def test_round_trip(self):
        e = _entry(git_remote="github.com/org/a", sources_origin="toml",
                   added_at="2026-06-13T00:00:00Z")
        register_workspace(e)
        assert registry_exists() is True
        loaded = load_registry()
        assert loaded is not None
        assert len(loaded.workspaces) == 1
        got = loaded.workspaces[0]
        assert got.workspace_id == "ws-aaa"
        assert got.git_remote == "github.com/org/a"
        assert got.sources_origin == "toml"
        assert got.added_at == "2026-06-13T00:00:00Z"

    def test_windows_root_stored_forward_slashed(self):
        register_workspace(_entry(root="C:\\projects\\repo-a"))
        text = registry_path().read_text(encoding="utf-8")
        assert "C:/projects/repo-a" in text
        assert "\\projects" not in text

    def test_none_git_remote_omitted(self):
        register_workspace(_entry(git_remote=None))
        loaded = load_registry()
        assert loaded.workspaces[0].git_remote is None


class TestRegisterIdempotency:
    def test_reregister_same_id_updates_in_place(self):
        register_workspace(_entry(name="old-name"))
        register_workspace(_entry(name="new-name"))
        loaded = load_registry()
        assert len(loaded.workspaces) == 1
        assert loaded.workspaces[0].display_name == "new-name"

    def test_distinct_ids_accumulate(self):
        register_workspace(_entry(pid="ws-aaa", name="a"))
        register_workspace(_entry(pid="ws-bbb", name="b", root="C:\\p\\b"))
        loaded = load_registry()
        assert {p.workspace_id for p in loaded.workspaces} == {"ws-aaa", "ws-bbb"}


class TestSignature:
    def test_membership_change_flips_signature(self):
        save_registry(Registry(workspaces=(_entry(pid="ws-aaa"),)))
        sig1 = load_registry().signature()
        save_registry(Registry(workspaces=(
            _entry(pid="ws-aaa"), _entry(pid="ws-bbb", root="C:\\p\\b"),
        )))
        sig2 = load_registry().signature()
        assert sig1 != sig2

    def test_stable_for_same_membership_any_order(self):
        a, b = _entry(pid="ws-aaa"), _entry(pid="ws-bbb", root="C:\\p\\b")
        s1 = Registry(workspaces=(a, b)).signature()
        s2 = Registry(workspaces=(b, a)).signature()
        assert s1 == s2


class TestHelpers:
    def test_get_and_by_root(self):
        reg = Registry(workspaces=(
            _entry(pid="ws-aaa", root="C:\\projects\\repo-a"),
        ))
        assert reg.get("ws-aaa").root_path == "C:\\projects\\repo-a"
        assert reg.get("missing") is None
        # by_root is path-normalized (case + slash insensitive).
        assert reg.by_root("c:/projects/repo-a/").workspace_id == "ws-aaa"

    def test_roots_returns_paths(self):
        reg = Registry(workspaces=(_entry(root="C:\\projects\\repo-a"),))
        roots = reg.roots()
        assert len(roots) == 1


class TestMalformed:
    def test_corrupt_registry_raises(self):
        registry_path().write_text("not [[[ valid toml", encoding="utf-8")
        with pytest.raises(ValueError):
            load_registry()

    def test_entry_missing_required_field_raises(self):
        registry_path().write_text(
            "registry_version = 1\n\n[[workspaces]]\ndisplay_name = \"x\"\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            load_registry()
