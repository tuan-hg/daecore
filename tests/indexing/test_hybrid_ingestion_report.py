"""Hybrid declared/discovery composition through report finalization."""
from __future__ import annotations

from pathlib import Path

from daecore.config import load_authority_document, resolve_workspace_policy
from daecore.eligibility.survey_walk import survey_workspace
from daecore.filesystem_walk import physical_path
from daecore.ignore_policy import WorkspaceIgnore
from daecore.workspace.registry import WorkspaceEntry

_BODY = (
    "# Operational guide\n\n"
    "This knowledge document explains a real operating procedure with enough "
    "varied prose for deterministic admission and parser coverage.\n"
)


def _stanza_workspace(repo: Path, wsid: str, source_lines: str) -> WorkspaceEntry:
    """Register `repo` and author its stanza in the configuration authority."""
    from tests._authority_fixtures import write_stanzas
    from tests._helpers.workspace_registry import register_workspace

    entry = WorkspaceEntry(
        workspace_id=wsid,
        display_name=wsid,
        root_path=str(repo),
        added_at="2026-08-03T00:00:00Z",
    )
    register_workspace(entry)
    write_stanzas({wsid: source_lines})
    return entry


def _members(entry):
    root = Path(entry.root_path)
    policy = resolve_workspace_policy(load_authority_document(), entry.workspace_id)
    look = survey_workspace(root, declarations=policy.sources, discovers=policy.discovery.enabled,
                            ignore_rules=WorkspaceIgnore(root, policy.ignore_patterns))
    assert look.complete
    return {path: (seen.lane, seen.source_name) for path, seen in look.files.items()}


def test_declared_overlap_stays_single_sourced_with_discovery_remainder(tmp_path):
    repo = tmp_path / "repo"
    covered = repo / "docs" / "covered.md"
    remainder = repo / "docs" / "remainder.md"
    covered.parent.mkdir(parents=True)
    covered.write_text(_BODY, encoding="utf-8")
    remainder.write_text(_BODY.replace("guide", "reference"), encoding="utf-8")
    entry = _stanza_workspace(
        repo, "ws-hybrid",
        '[[workspace."ws-hybrid".sources]]\nname = "covered"\n'
        'path = "docs/covered.md"',
    )
    assert _members(entry) == {
        'docs/covered.md': ('declared', 'covered'),
        'docs/remainder.md': ('discovered', None),
    }


def test_long_declared_overlap_uses_logical_path_identity(tmp_path):
    repo = tmp_path / "repo"
    relative = Path(*(["long-segment-abcdefghijklmnopqrstuv"] * 7)) / "guide.md"
    document = repo / relative
    physical_path(document.parent).mkdir(parents=True)
    physical_path(document).write_text(_BODY, encoding="utf-8")
    entry = _stanza_workspace(
        repo, "ws-longhybrid",
        '[[workspace."ws-longhybrid".sources]]\nname = "long_guide"\n'
        f'path = "{relative.as_posix()}"',
    )

    assert _members(entry) == {relative.as_posix(): ('declared', 'long_guide')}
