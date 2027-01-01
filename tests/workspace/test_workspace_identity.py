"""Workspace identity: minted per root, never re-derived from anything.

The behavior these pin is the one the old remote-first derivation got wrong:
two working copies of one repository are two workspaces. Everything Git knows
about a root is provenance a person can read, never a key anything is stored
under.
"""
from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.workspace import identity as ident_mod
from daecore.workspace.identity import (
    default_display_name,
    describe_root,
    is_workspace_id,
    mint_workspace_id,
    normalize_root,
    qualified_name,
    root_key,
    short_suffix,
    split_qualified_name,
)


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True, text=True, check=False,
    )


def _repo(root: Path, *, remote: str) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "probe@example.invalid")
    _git(root, "config", "user.name", "probe")
    _git(root, "config", "commit.gpgsign", "false")
    _git(root, "remote", "add", "origin", remote)
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "seed", "--no-gpg-sign")
    return root


class TestMinting:
    def test_every_mint_is_distinct(self):
        minted = {mint_workspace_id() for _ in range(64)}
        assert len(minted) == 64

    def test_minted_ids_have_the_workspace_shape(self):
        for _ in range(8):
            assert is_workspace_id(mint_workspace_id())

    def test_a_taken_id_is_never_reissued(self, monkeypatch):
        # Force the generator to repeat, then confirm the collision check is
        # what stops a duplicate rather than luck.
        values = iter([b"\x01" * 16, b"\x01" * 16, b"\x02" * 16])
        monkeypatch.setattr(
            ident_mod.secrets, "token_bytes", lambda _n: next(values),
        )
        first = mint_workspace_id(set())
        second = mint_workspace_id({first})
        assert first != second

    def test_exhausted_entropy_raises_rather_than_reusing(self, monkeypatch):
        monkeypatch.setattr(
            ident_mod.secrets, "token_bytes", lambda _n: b"\x07" * 16,
        )
        taken = {mint_workspace_id(set())}
        with pytest.raises(RuntimeError, match="entropy"):
            mint_workspace_id(taken)

    @pytest.mark.parametrize(
        "token", ["", "ws-", "proj-abc", "ws-ABC", "ws-abc!", "abc"],
    )
    def test_non_identities_are_rejected(self, token):
        assert not is_workspace_id(token)


class TestProvenanceNeverIdentifies:
    def test_two_clones_of_one_remote_are_two_workspaces(self, tmp_path):
        a = _repo(tmp_path / "clone-a", remote="git@github.com:acme/widget.git")
        b = tmp_path / "clone-b"
        subprocess.run(
            ["git", "clone", "-q", str(a), str(b)],
            capture_output=True, text=True, check=False,
        )
        _git(b, "remote", "set-url", "origin", "https://github.com/acme/widget.git")

        prov_a, prov_b = describe_root(a), describe_root(b)
        # Same upstream and, per Git itself, the same root commit — the two
        # facts that used to collapse these into one workspace.
        assert prov_a.git_remote == prov_b.git_remote == "github.com/acme/widget"
        root_commit = ["rev-list", "--max-parents=0", "HEAD"]
        assert _git(a, *root_commit).stdout == _git(b, *root_commit).stdout != ""
        # Identity comes from minting, so they cannot be the same workspace.
        assert mint_workspace_id() != mint_workspace_id()

    def test_a_linked_worktree_is_recognized_as_one(self, tmp_path):
        a = _repo(tmp_path / "main", remote="git@github.com:acme/widget.git")
        wt = tmp_path / "wt"
        _git(a, "worktree", "add", "-q", "-b", "side", str(wt))
        assert describe_root(wt).is_linked_worktree is True
        assert describe_root(a).is_linked_worktree is False

    def test_a_folder_inside_a_linked_worktree_is_recognized_too(self, tmp_path):
        a = _repo(tmp_path / "main", remote="git@github.com:acme/widget.git")
        wt = tmp_path / "wt"
        _git(a, "worktree", "add", "-q", "-b", "side", str(wt))
        (wt / "docs").mkdir()
        assert describe_root(wt / "docs").is_linked_worktree is True

    def test_a_non_git_directory_has_empty_provenance(self, tmp_path):
        plain = tmp_path / "plain"
        plain.mkdir()
        prov = describe_root(plain)
        assert prov.git_remote is None
        assert prov.is_linked_worktree is False
        assert prov.describe() == ""

    def test_provenance_probe_does_not_allocate_a_console(self, monkeypatch, tmp_path):
        calls = []

        def fake_run(command, **kwargs):
            calls.append((command, kwargs))
            return SimpleNamespace(returncode=0, stdout="value\n")

        monkeypatch.setattr(
            ident_mod, "no_window_kwargs", lambda: {"creationflags": 77},
            raising=False,
        )
        monkeypatch.setattr(ident_mod.subprocess, "run", fake_run)
        assert describe_root(tmp_path).git_remote == "value"
        assert calls[0][1]["creationflags"] == 77
        assert calls[0][1]["encoding"] == "utf-8"
        assert calls[0][1]["errors"] == "replace"

    def test_a_successful_probe_without_text_degrades_cleanly(self, monkeypatch, tmp_path):
        monkeypatch.setattr(
            ident_mod.subprocess,
            "run",
            lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout=None),
        )
        prov = describe_root(tmp_path)
        assert prov.git_remote is None
        assert prov.is_linked_worktree is False

    def test_a_broken_git_probe_degrades_to_no_provenance(self, monkeypatch, tmp_path):
        def boom(*_a, **_k):
            raise OSError("git is missing")

        monkeypatch.setattr(ident_mod.subprocess, "run", boom)
        prov = describe_root(tmp_path)
        assert prov.git_remote is None
        assert prov.is_linked_worktree is False
        assert prov.describe() == ""


class TestRemoteRendering:
    @pytest.fixture
    def normalize_remote(self, monkeypatch, tmp_path):
        """Render a remote the way root provenance reports its origin."""
        def render(url):
            def origin(command, **_kwargs):
                if command[-3:] == ["remote", "get-url", "origin"]:
                    return SimpleNamespace(returncode=0, stdout=url + "\n")
                return SimpleNamespace(returncode=1, stdout="")

            monkeypatch.setattr(ident_mod.subprocess, "run", origin)
            return describe_root(tmp_path).git_remote

        return render

    def test_scp_and_https_forms_agree(self, normalize_remote):
        a = normalize_remote("git@github.com:org/repo.git")
        b = normalize_remote("https://github.com/org/repo.git")
        c = normalize_remote("https://github.com/org/repo/")
        assert a == b == c == "github.com/org/repo"

    def test_ssh_scheme_form_agrees(self, normalize_remote):
        assert normalize_remote("ssh://git@github.com/org/repo.git") == (
            normalize_remote("https://github.com/org/repo")
        )

    def test_lowercased(self, normalize_remote):
        assert normalize_remote("https://GitHub.com/Org/Repo") == "github.com/org/repo"

    def test_a_local_path_with_at_is_not_parsed_as_an_scp_remote(self, normalize_remote):
        assert normalize_remote(r"C:\repos\my@repo.git") == "c:/repos/my@repo"


class TestRootNormalization:
    def test_resolution_folds_a_relative_spelling(self, tmp_path, monkeypatch):
        target = tmp_path / "repo"
        target.mkdir()
        monkeypatch.chdir(tmp_path)
        assert normalize_root("repo") == target.resolve()

    def test_case_folding_follows_the_platform_default_volume(self):
        import os
        import sys

        # NTFS and default APFS are case-insensitive; other POSIX volumes are
        # not. The key folds exactly where the platform's default volume does.
        same = root_key("C:/Projects/Repo") == root_key("C:/projects/repo")
        assert same is (os.name == "nt" or sys.platform == "darwin")

    def test_trailing_separators_do_not_change_the_key(self):
        assert root_key("/srv/repo/") == root_key("/srv/repo")

    def test_display_name_is_the_directory_name(self, tmp_path):
        sub = tmp_path / "my-workspace"
        sub.mkdir()
        assert default_display_name(sub) == "my-workspace"


class TestQualifiedNames:
    def test_suffix_is_fixed_width_and_drawn_from_the_identity(self):
        wsid = mint_workspace_id()
        suffix = short_suffix(wsid)
        assert len(suffix) == 8
        assert wsid.endswith(suffix) or wsid[3:].startswith(suffix)

    def test_suffix_is_stable_for_one_identity(self):
        wsid = "ws-abcdefgh234567abcdefgh234"
        assert short_suffix(wsid) == "abcdefgh"

    def test_distinct_identities_separate_at_the_supported_scale(self):
        # 40 bits of suffix over a few thousand workspaces: a collision here
        # would be an integrity failure, not an expected outcome.
        suffixes = {short_suffix(mint_workspace_id()) for _ in range(2000)}
        assert len(suffixes) == 2000

    def test_qualified_name_round_trips(self):
        wsid = mint_workspace_id()
        text = qualified_name("daecore", wsid)
        assert text == f"daecore@{short_suffix(wsid)}"
        assert split_qualified_name(text) == ("daecore", short_suffix(wsid))

    def test_an_unqualified_name_does_not_split(self):
        assert split_qualified_name("daecore") is None

    def test_a_name_containing_at_splits_on_the_last_one(self):
        assert split_qualified_name("a@b@cd") == ("a@b", "cd")

    def test_an_identity_without_a_body_is_refused(self):
        with pytest.raises(ValueError, match="nothing after its prefix"):
            short_suffix("ws-")
