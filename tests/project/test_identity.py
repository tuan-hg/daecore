"""Unit tests for project-identity derivation."""
from __future__ import annotations

import tempfile
from pathlib import Path

from daecore.project import identity as ident_mod
from daecore.project.identity import (
    _normalize_remote as normalize_remote,
)
from daecore.project.identity import (
    derive_project_id,
    identify_project,
)


def _force_git(monkeypatch, *, remote, commit):
    monkeypatch.setattr(ident_mod, "_git_remote_url", lambda _root: remote)
    monkeypatch.setattr(ident_mod, "_git_first_commit", lambda _root: commit)


class TestNormalizeRemote:
    def test_scp_and_https_forms_agree(self):
        a = normalize_remote("git@github.com:org/repo.git")
        b = normalize_remote("https://github.com/org/repo.git")
        c = normalize_remote("https://github.com/org/repo/")
        assert a == b == c == "github.com/org/repo"

    def test_ssh_scheme_form_agrees(self):
        a = normalize_remote("ssh://git@github.com/org/repo.git")
        b = normalize_remote("https://github.com/org/repo")
        assert a == b == "github.com/org/repo"

    def test_lowercased(self):
        assert normalize_remote("https://GitHub.com/Org/Repo") == "github.com/org/repo"


class TestDerivationTiers:
    def test_remote_tier_wins(self, monkeypatch):
        _force_git(monkeypatch, remote="github.com/org/repo", commit="abc")
        with tempfile.TemporaryDirectory() as tmp:
            ident = identify_project(Path(tmp))
        assert ident.derivation == "git_remote"
        assert ident.git_remote == "github.com/org/repo"
        assert ident.project_id.startswith("proj-")

    def test_commit_tier_when_no_remote(self, monkeypatch):
        _force_git(monkeypatch, remote=None, commit="deadbeef")
        with tempfile.TemporaryDirectory() as tmp:
            ident = identify_project(Path(tmp))
        assert ident.derivation == "git_first_commit"
        assert ident.git_remote is None

    def test_path_tier_when_no_git(self, monkeypatch):
        _force_git(monkeypatch, remote=None, commit=None)
        with tempfile.TemporaryDirectory() as tmp:
            ident = identify_project(Path(tmp))
        assert ident.derivation == "path"
        body = ident.project_id[len("proj-"):]
        assert body and all(c in "abcdefghijklmnopqrstuvwxyz234567" for c in body)

    def test_same_remote_distinct_paths_same_id(self, monkeypatch):
        # A shared remote means one project even when cloned to two paths.
        _force_git(monkeypatch, remote="github.com/org/repo", commit=None)
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            assert derive_project_id(Path(a)) == derive_project_id(Path(b))

    def test_path_tier_distinct_paths_distinct_ids(self, monkeypatch):
        _force_git(monkeypatch, remote=None, commit=None)
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            assert derive_project_id(Path(a)) != derive_project_id(Path(b))

    def test_display_name_is_dir_name(self, monkeypatch):
        _force_git(monkeypatch, remote=None, commit=None)
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / "my-workspace"
            sub.mkdir()
            ident = identify_project(sub)
        assert ident.display_name == "my-workspace"
