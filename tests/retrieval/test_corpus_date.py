"""Unit tests for the per-document corpus_date resolver.

Pins the three-tier precedence (frontmatter > in-body marker > git commit
date), the conservative body-marker regex, and — critically — the fail-soft
contract of the git tier: a non-git root, an untracked file, a missing git
binary, and a git timeout each resolve to None without an exception escaping
into the ingest path.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from daecore.retrieval import corpus_date as cd


@pytest.fixture(autouse=True)
def _clear_git_caches():
    """The batched git tier caches per (repo, HEAD) at module level; tests
    monkeypatch subprocess with per-test behavior, so stale cache entries
    from a prior test would shadow the current test's fake."""
    cd._HEAD_CACHE.clear()
    cd._REPO_DATES_CACHE.clear()
    yield
    cd._HEAD_CACHE.clear()
    cd._REPO_DATES_CACHE.clear()


def _fake_git(walk_stdout: str):
    """Subprocess fake speaking the batched-tier contract: rev-parse probe
    returns work-tree flag + HEAD sha; the --name-only walk returns
    `walk_stdout`; any per-file `git log -1` fallback returns nothing."""
    def fake_run(cmd, **kwargs):
        if "rev-parse" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="true\nabc123\n", stderr="")
        if "--name-only" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=walk_stdout, stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="\n", stderr="")
    return fake_run


class TestFrontmatterTier:
    def test_frontmatter_date_used(self):
        assert cd.resolve_corpus_date(
            "docs/x.md", "body", {"date": "2026-05-30"}, repo_root=None,
        ) == "2026-05-30"

    def test_updated_is_secondary_key(self):
        assert cd.resolve_corpus_date(
            "docs/x.md", "body", {"updated": "2025-12-12"}, repo_root=None,
        ) == "2025-12-12"

    def test_date_wins_over_updated(self):
        assert cd.resolve_corpus_date(
            "docs/x.md", "", {"date": "2024-01-01", "updated": "2025-01-01"},
            repo_root=None,
        ) == "2024-01-01"

    def test_garbage_frontmatter_date_falls_through(self):
        # A non-date value must not stamp; with no other signal → None.
        assert cd.resolve_corpus_date(
            "docs/x.md", "no marker", {"date": "soon"}, repo_root=None,
        ) is None

    def test_frontmatter_wins_over_body_and_git(self):
        # Body marker AND a real repo present, but frontmatter still wins.
        repo = _REPO_ROOT
        assert cd.resolve_corpus_date(
            "src/daecore/retrieval/corpus_date.py",
            "Superseded by ADR-9 on 2019-09-09",
            {"date": "2026-05-30"},
            repo_root=repo,
        ) == "2026-05-30"


class TestBodyMarkerTier:
    def test_superseded_marker(self):
        assert cd.resolve_corpus_date(
            "docs/x.md", "# Title\n\nSuperseded by ADR-12 on 2023-07-08.\n",
            {}, repo_root=None,
        ) == "2023-07-08"

    def test_updated_marker(self):
        assert cd.resolve_corpus_date(
            "docs/x.md", "Updated: 2024-03-04 by the team\n", {}, repo_root=None,
        ) == "2024-03-04"

    def test_body_used_when_no_frontmatter(self):
        # Empty frontmatter dict, non-git root → body marker is the only signal.
        assert cd.resolve_corpus_date(
            "docs/x.md", "**Updated** 2022-02-02", {},
            repo_root="C:/nonexistent-not-a-repo",
        ) == "2022-02-02"

    def test_unrelated_date_in_prose_does_not_match(self):
        # A bare date with no superseded/updated prefix must NOT be picked up —
        # the marker regex is deliberately narrow to avoid prose false matches.
        assert cd._date_from_body(
            "The incident on 2021-01-01 was unrelated to this note."
        ) is None

    def test_no_marker_returns_none(self):
        assert cd._date_from_body("plain text, no dated marker") is None


class TestGitTier:
    def test_git_date_via_monkeypatched_subprocess(self, monkeypatch):
        calls = []
        inner = _fake_git("\x012026-04-15T13:22:01+00:00\ndocs/x.md\n")

        def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            return inner(cmd, **kwargs)

        monkeypatch.setattr(
            cd,
            "no_window_kwargs",
            lambda: {"creationflags": 77},
            raising=False,
        )
        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        out = cd.resolve_corpus_date(
            "docs/x.md", "no fm, no marker", {}, repo_root="/fake/repo",
        )
        # Only the date portion of the committer ISO timestamp is taken.
        assert out == "2026-04-15"
        # The git tier actually ran (both probe + batched walk).
        assert any("rev-parse" in command for command, _kwargs in calls)
        assert any("log" in command for command, _kwargs in calls)
        assert all(kwargs["creationflags"] == 77 for _command, kwargs in calls)

    def test_non_git_root_returns_none(self, monkeypatch):
        # rev-parse exits non-zero outside a work tree → CalledProcessError.
        def fake_run(cmd, **kwargs):
            raise subprocess.CalledProcessError(128, cmd)

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        assert cd._git_commit_date("docs/x.md", "/not/a/repo") is None

    def test_untracked_file_returns_none(self, monkeypatch):
        # Inside a work tree, but the path never appears in history.
        fake_run = _fake_git("\x012026-04-15T13:22:01+00:00\nother.md\n")

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        assert cd._git_commit_date("untracked.md", "/repo") is None

    def test_git_binary_missing_returns_none(self, monkeypatch):
        def fake_run(cmd, **kwargs):
            raise FileNotFoundError("git not found")

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        # Must not raise — fail-soft into None.
        assert cd._git_commit_date("docs/x.md", "/repo") is None

    def test_git_timeout_returns_none(self, monkeypatch):
        def fake_run(cmd, **kwargs):
            raise subprocess.TimeoutExpired(cmd, cd._GIT_TIMEOUT_SECONDS)

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        assert cd._git_commit_date("docs/x.md", "/repo") is None

    def test_unexpected_exception_returns_none(self, monkeypatch):
        # Any unforeseen error must also fail-soft — ingest cannot be broken.
        def fake_run(cmd, **kwargs):
            raise RuntimeError("unexpected")

        monkeypatch.setattr(cd.subprocess, "run", fake_run)
        assert cd._git_commit_date("docs/x.md", "/repo") is None

    def test_none_inputs_skip_git(self, monkeypatch):
        # No source_path or no repo_root → never shell out.
        def boom(cmd, **kwargs):  # pragma: no cover - must not be called
            raise AssertionError("git should not run without path + repo_root")

        monkeypatch.setattr(cd.subprocess, "run", boom)
        assert cd._git_commit_date(None, "/repo") is None
        assert cd._git_commit_date("docs/x.md", None) is None


class TestPrecedenceOrder:
    def test_full_precedence_chain(self, monkeypatch):
        # git tier would return a date, but body marker outranks it; and
        # frontmatter outranks body. Assert each rung wins over the one below.
        fake_run = _fake_git("\x012000-01-01T00:00:00+00:00\ndocs/x.md\n")
        monkeypatch.setattr(cd.subprocess, "run", fake_run)

        body = "Updated: 2010-10-10"
        # git only:
        assert cd.resolve_corpus_date(
            "docs/x.md", "plain", {}, repo_root="/repo",
        ) == "2000-01-01"
        # body beats git:
        assert cd.resolve_corpus_date(
            "docs/x.md", body, {}, repo_root="/repo",
        ) == "2010-10-10"
        # frontmatter beats body (and git):
        assert cd.resolve_corpus_date(
            "docs/x.md", body, {"date": "2020-02-02"}, repo_root="/repo",
        ) == "2020-02-02"


# Resolve this test file's containing git repo once for the "real repo" check.
_REPO_ROOT = Path(__file__).resolve().parents[2]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
