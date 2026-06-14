"""Unit tests for the global project registry."""
from __future__ import annotations

import pytest

from daecore.project.registry import (
    ProjectEntry,
    Registry,
    load_registry,
    register_project,
    registry_exists,
    registry_path,
    save_registry,
)


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    """Point DAECORE_HOME at an isolated temp dir for every test."""
    monkeypatch.setenv("DAECORE_HOME", str(tmp_path))
    return tmp_path


def _entry(pid="proj-aaa", name="repo-a", root="C:\\projects\\repo-a", **kw):
    return ProjectEntry(project_id=pid, display_name=name, root_path=root, **kw)


class TestLoadSave:
    def test_no_file_is_single_repo_mode(self):
        assert load_registry() is None
        assert registry_exists() is False

    def test_round_trip(self):
        e = _entry(git_remote="github.com/org/a", sources_origin="toml",
                   added_at="2026-06-13T00:00:00Z")
        register_project(e)
        assert registry_exists() is True
        loaded = load_registry()
        assert loaded is not None
        assert len(loaded.projects) == 1
        got = loaded.projects[0]
        assert got.project_id == "proj-aaa"
        assert got.git_remote == "github.com/org/a"
        assert got.sources_origin == "toml"
        assert got.added_at == "2026-06-13T00:00:00Z"

    def test_windows_root_stored_forward_slashed(self):
        register_project(_entry(root="C:\\projects\\repo-a"))
        text = registry_path().read_text(encoding="utf-8")
        assert "C:/projects/repo-a" in text
        assert "\\projects" not in text

    def test_none_git_remote_omitted(self):
        register_project(_entry(git_remote=None))
        loaded = load_registry()
        assert loaded.projects[0].git_remote is None


class TestRegisterIdempotency:
    def test_reregister_same_id_updates_in_place(self):
        register_project(_entry(name="old-name"))
        register_project(_entry(name="new-name"))
        loaded = load_registry()
        assert len(loaded.projects) == 1
        assert loaded.projects[0].display_name == "new-name"

    def test_distinct_ids_accumulate(self):
        register_project(_entry(pid="proj-aaa", name="a"))
        register_project(_entry(pid="proj-bbb", name="b", root="C:\\p\\b"))
        loaded = load_registry()
        assert {p.project_id for p in loaded.projects} == {"proj-aaa", "proj-bbb"}


class TestSignature:
    def test_membership_change_flips_signature(self):
        save_registry(Registry(projects=(_entry(pid="proj-aaa"),)))
        sig1 = load_registry().signature()
        save_registry(Registry(projects=(
            _entry(pid="proj-aaa"), _entry(pid="proj-bbb", root="C:\\p\\b"),
        )))
        sig2 = load_registry().signature()
        assert sig1 != sig2

    def test_stable_for_same_membership_any_order(self):
        a, b = _entry(pid="proj-aaa"), _entry(pid="proj-bbb", root="C:\\p\\b")
        s1 = Registry(projects=(a, b)).signature()
        s2 = Registry(projects=(b, a)).signature()
        assert s1 == s2


class TestHelpers:
    def test_get_and_by_root(self):
        reg = Registry(projects=(
            _entry(pid="proj-aaa", root="C:\\projects\\repo-a"),
        ))
        assert reg.get("proj-aaa").root_path == "C:\\projects\\repo-a"
        assert reg.get("missing") is None
        # by_root is path-normalized (case + slash insensitive).
        assert reg.by_root("c:/projects/repo-a/").project_id == "proj-aaa"

    def test_roots_returns_paths(self):
        reg = Registry(projects=(_entry(root="C:\\projects\\repo-a"),))
        roots = reg.roots()
        assert len(roots) == 1


class TestMalformed:
    def test_corrupt_registry_raises(self):
        registry_path().write_text("not [[[ valid toml", encoding="utf-8")
        with pytest.raises(ValueError):
            load_registry()

    def test_entry_missing_required_field_raises(self):
        registry_path().write_text(
            "registry_version = 1\n\n[[projects]]\ndisplay_name = \"x\"\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            load_registry()
