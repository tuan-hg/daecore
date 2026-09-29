from __future__ import annotations

import os
from pathlib import Path

from daecore.admission.cascade import AdmissionReport, FileVerdict, build_config_data


def _report(*paths: str) -> AdmissionReport:
    return AdmissionReport(
        root=Path("."),
        admitted=tuple(
            FileVerdict(path, "admit", "stage1", "test") for path in paths
        ),
        rejected=(),
        unsure=(),
    )


def test_source_identity_does_not_renumber_when_sibling_group_disappears():
    both = build_config_data(_report("docs/guide.md", "docs/notes.txt"))
    only_text = build_config_data(_report("docs/notes.txt"))
    both_text = next(row for row in both["sources"] if row["glob"] == "*.txt")

    assert both_text["name"] == only_text["sources"][0]["name"]


def test_source_projection_preserves_actual_suffix_case():
    data = build_config_data(_report("docs/Guide.MD"))

    assert data["sources"][0]["glob"] == f"*{os.path.normcase('.MD')}"


def test_source_projection_uses_platform_glob_case_for_excludes():
    report = AdmissionReport(
        root=Path("."),
        admitted=(FileVerdict("docs/guide.md", "admit", "stage1", "test"),),
        rejected=(FileVerdict("docs/DUMP.MD", "reject", "stage1", "test"),),
        unsure=(),
    )

    data = build_config_data(report)
    source = data["sources"][0]
    if os.path.normcase(".MD") == os.path.normcase(".md"):
        assert source["exclude_globs"] == ["docs/DUMP.MD"]
    else:
        assert "exclude_globs" not in source


def test_declared_file_has_no_conflicting_discovery_reject(tmp_path, monkeypatch):
    from daecore.retrieval.workspace_resolution import _resolve_workspace_config
    from daecore.workspace.registry import WorkspaceEntry, register_workspace
    from tests._authority_fixtures import write_authority

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(home))
    repo = tmp_path / "repo"
    repo.mkdir()
    dump = repo / "dump.txt"
    dump.write_text("\n".join(f"row-{index:04d}-xxxxxxxx" for index in range(20)))
    entry = WorkspaceEntry(
        workspace_id="ws-a",
        display_name="workspace",
        root_path=str(repo),
        added_at="2026-08-04T00:00:00Z",
    )
    register_workspace(entry)
    write_authority(
        home,
        workspace_ids=("ws-a",),
        stanza_bodies={
            "ws-a": (
                '[[workspace."ws-a".sources]]\n'
                'name = "declared_dump"\npath = "."\nglob = "dump.txt"'
            ),
        },
    )

    config = _resolve_workspace_config(entry, embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")

    assert config is not None
    assert not any(row.rel_path == "dump.txt" for row in config.admission_report.rejected)
    assert any(
        row.rel_path == "dump.txt" and row.reason == "covered by declared source"
        for row in config.admission_report.walker_excluded
    )
