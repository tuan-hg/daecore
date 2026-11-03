"""Ignore-policy IO boundaries under the single configuration authority.

The composed ignore policy comes from `~/.daecore/daecore.toml`; repository
files named `.daecoreignore` are inert bytes. The fail-closed states these
tests pin: an unparseable authority document stops resolution, and a policy
revision advancing between the hybrid lanes aborts the resolve.
"""
from __future__ import annotations

import dataclasses

import pytest

import daecore.admission.cascade as admission
from daecore.admission.prototypes import RELEASE_BANDS
from daecore.config import AuthorityConfigError
from daecore.retrieval import workspace_resolution
from daecore.retrieval import workspace_resolution as workspace_resolution_module
from daecore.retrieval.build import discovery
from daecore.workspace.registry import WorkspaceEntry, register_workspace
from tests._authority_fixtures import write_authority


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
        workspace_resolution_module.resolve_workspace_config(entry, embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")


def test_policy_revision_drift_between_hybrid_lanes_aborts_resolution(
    tmp_path, monkeypatch,
):
    home, repo, entry = _registered_workspace(
        monkeypatch, tmp_path,
        stanza_body=(
            '[[workspace."ws-a".sources]]\n'
            'name = "docs"\npath = "docs"'
        ),
    )
    (repo / "docs").mkdir()
    (repo / "docs" / "guide.md").write_text("# Guide\n", encoding="utf-8")
    real_report = workspace_resolution._discovery_lane_report

    def _stale_policy_report(*args, **kwargs):
        # The sweep runs under an older policy identity than the resolve
        # carries — exactly the state a mid-resolve authority save creates.
        kwargs["admission"] = dataclasses.replace(kwargs["admission"], policy_hash="f" * 64)
        return real_report(*args, **kwargs)

    monkeypatch.setattr(
        workspace_resolution, "_discovery_lane_report", _stale_policy_report
    )
    with pytest.raises(discovery.DiscoveryInputsChangedError, match="changed"):
        workspace_resolution_module.resolve_workspace_config(entry, embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")


def test_repo_daecoreignore_directory_is_inert(tmp_path):
    # A directory named `.daecoreignore` is just a directory: the cascade
    # never stats repository policy paths, so the snapshot stays complete.
    (tmp_path / ".daecoreignore").mkdir()

    report = admission.classify_workspace(tmp_path, embed_fn=None, bands=RELEASE_BANDS)

    assert report.discovery_inventory is not None
    assert report.discovery_inventory.complete is True


def test_repo_daecoreignore_invalid_bytes_are_inert(tmp_path):
    # Invalid bytes in a repo `.daecoreignore` no longer abort admission —
    # the file is never read. (The authority-side analog is pinned by
    # `test_workspace_resolution_propagates_invalid_authority`.)
    (tmp_path / ".daecoreignore").write_bytes(b"\xff")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text(
        "# A\n\nProse body with enough real sentences for the data-dump\n"
        "sniff to admit this document normally.\n",
        encoding="utf-8",
    )

    report = admission.classify_workspace(tmp_path, embed_fn=None, bands=RELEASE_BANDS)

    assert "docs/a.md" in {v.rel_path for v in report.admitted}
