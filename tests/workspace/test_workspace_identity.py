"""Unit tests for workspace-identity derivation."""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

from daecore.workspace import identity as ident_mod
from daecore.workspace.identity import (
    _normalize_remote as normalize_remote,
)
from daecore.workspace.identity import (
    derive_workspace_id,
    identify_workspace,
)


def _force_git(monkeypatch, *, remote, commit):
    monkeypatch.setattr(ident_mod, "_git_remote_url", lambda _root: remote)
    monkeypatch.setattr(ident_mod, "_git_first_commit", lambda _root: commit)


def test_workspace_git_probe_does_not_allocate_a_console(monkeypatch, tmp_path):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="value\n")

    monkeypatch.setattr(
        ident_mod,
        "no_window_kwargs",
        lambda: {"creationflags": 77},
        raising=False,
    )
    monkeypatch.setattr(ident_mod.subprocess, "run", fake_run)

    assert ident_mod._run_git(tmp_path, "rev-parse", "HEAD") == "value"
    assert calls[0][1]["creationflags"] == 77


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
            ident = identify_workspace(Path(tmp))
        assert ident.derivation == "git_remote"
        assert ident.git_remote == "github.com/org/repo"
        assert ident.workspace_id.startswith("ws-")

    def test_commit_tier_when_no_remote(self, monkeypatch):
        _force_git(monkeypatch, remote=None, commit="deadbeef")
        with tempfile.TemporaryDirectory() as tmp:
            ident = identify_workspace(Path(tmp))
        assert ident.derivation == "git_first_commit"
        assert ident.git_remote is None

    def test_path_tier_when_no_git(self, monkeypatch):
        _force_git(monkeypatch, remote=None, commit=None)
        with tempfile.TemporaryDirectory() as tmp:
            ident = identify_workspace(Path(tmp))
        assert ident.derivation == "path"
        body = ident.workspace_id[len("ws-"):]
        assert body and all(c in "abcdefghijklmnopqrstuvwxyz234567" for c in body)

    def test_same_remote_distinct_paths_same_id(self, monkeypatch):
        # A shared remote means one workspace even when cloned to two paths.
        _force_git(monkeypatch, remote="github.com/org/repo", commit=None)
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            assert derive_workspace_id(Path(a)) == derive_workspace_id(Path(b))

    def test_path_tier_distinct_paths_distinct_ids(self, monkeypatch):
        _force_git(monkeypatch, remote=None, commit=None)
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            assert derive_workspace_id(Path(a)) != derive_workspace_id(Path(b))

    def test_display_name_is_dir_name(self, monkeypatch):
        _force_git(monkeypatch, remote=None, commit=None)
        with tempfile.TemporaryDirectory() as tmp:
            sub = Path(tmp) / "my-workspace"
            sub.mkdir()
            ident = identify_workspace(sub)
        assert ident.display_name == "my-workspace"
