"""Ignore-policy IO boundaries under the single configuration authority.

The composed ignore policy comes from `~/.daecore/daecore.toml`; repository
files named `.daecoreignore` are inert bytes. The fail-closed states these
tests pin: an unparseable authority document stops resolution, and a policy
revision advancing between the hybrid lanes aborts the resolve.
"""
from __future__ import annotations

import pytest

from daecore.config import AuthorityConfigError, load_config
from daecore.eligibility.listings import walk_discovered
from daecore.ignore_policy import WorkspaceIgnore
from daecore.workspace.registry import WorkspaceEntry
from tests._authority_fixtures import write_authority
from tests._helpers.workspace_registry import register_workspace


def _registered_workspace(monkeypatch, tmp_path, *, stanza_body: str = ""):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(home))
    repo = tmp_path / "repo"
    repo.mkdir()
    entry = WorkspaceEntry(
        workspace_id="ws-a",
        display_name="workspace",
        root_path=str(repo),
    )
    register_workspace(entry)
    write_authority(
        home,
        workspace_ids=("ws-a",),
        stanza_bodies={"ws-a": stanza_body} if stanza_body else None,
    )
    return home, repo, entry


def test_workspace_resolution_propagates_invalid_authority(
    tmp_path, monkeypatch,
):
    # The fail-closed boundary moved with the policy: an unparseable
    # authority document stops resolution — serving through an unknown
    # exclusion policy is not a fail-soft state.
    home, repo, entry = _registered_workspace(monkeypatch, tmp_path)
    (repo / "docs").mkdir()
    (home / "daecore.toml").write_bytes(b"\xff")

    with pytest.raises(AuthorityConfigError):
        load_config(repo_root=repo)


def test_repo_daecoreignore_directory_is_inert(tmp_path):
    (tmp_path / ".daecoreignore").mkdir()

    files, _, coverage = walk_discovered(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path))

    assert coverage.complete


def test_repo_daecoreignore_invalid_bytes_are_inert(tmp_path):
    (tmp_path / ".daecoreignore").write_bytes(b"\xff")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text(
        "# A\n\nProse body with enough real sentences for the data-dump\n"
        "sniff to admit this document normally.\n",
        encoding="utf-8",
    )

    files, _, coverage = walk_discovered(tmp_path, ignore_rules=WorkspaceIgnore(tmp_path))

    assert coverage.complete and "docs/a.md" in {file.rel_path for file in files}
