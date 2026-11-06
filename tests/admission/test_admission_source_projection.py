from __future__ import annotations

from pathlib import Path

import pytest

from daecore.admission.report import AdmissionReport, FileVerdict
from daecore.admission.source_naming import build_config_data


def _report(root: Path, *paths: str) -> AdmissionReport:
    return AdmissionReport(
        root=root,
        admitted=tuple(
            FileVerdict(path, "admit", "stage1", "test") for path in paths
        ),
        rejected=(),
        unsure=(),
    )


def test_source_identity_does_not_renumber_when_sibling_group_disappears(tmp_path):
    both = build_config_data(_report(tmp_path, "docs/guide.md", "docs/notes.txt"))
    only_text = build_config_data(_report(tmp_path, "docs/notes.txt"))
    both_text = next(row for row in both["sources"] if row["files"] == ["/*.txt"])

    assert both_text["name"] == only_text["sources"][0]["name"]


@pytest.mark.parametrize("ignore_case", [True, False])
def test_every_admitted_suffix_case_lands_in_a_source_that_takes_it(tmp_path, ignore_case):
    # Suffixes group under the workspace's case rule, the rule each source's
    # `files` line matches with, so `.MD` and `.md` share a source exactly
    # when matching ignores case.
    from daecore.config import Config
    from daecore.retrieval.build.discovery import paths_for_source
    from daecore.retrieval.workspace_resolution import sources_from_admission_report

    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    flag = "true" if ignore_case else "false"
    (tmp_path / ".git" / "config").write_text(f"[core]\n\tignorecase = {flag}\n", encoding="utf-8")
    (tmp_path / "docs").mkdir()
    for name in ("Guide.MD", "notes.md"):
        (tmp_path / "docs" / name).write_text("# Note\n", encoding="utf-8")
    report = _report(tmp_path, "docs/Guide.MD", "docs/notes.md")
    config = Config(
        repo_root=tmp_path, config_path=None, index_path=tmp_path / "index.db",
        embedder_model="test", reranker_model="test",
        sources=sources_from_admission_report(report), admission_report=report,
    )

    taken = {source.name: [path.name for path in paths_for_source(config, source)]
             for source in config.sources}
    assert sorted(name for names in taken.values() for name in names) == ["Guide.MD", "notes.md"]
    assert len(taken) == (1 if ignore_case else 2)


def test_declared_file_has_no_conflicting_discovery_reject(tmp_path, monkeypatch):
    from daecore.retrieval.workspace_resolution import resolve_workspace_config
    from daecore.workspace.registry import WorkspaceEntry, register_workspace
    from tests._authority_fixtures import write_authority

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("DAECORE_HOME", str(home))
    repo = tmp_path / "repo"
    repo.mkdir()
    dump = repo / "dump.md"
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
                'name = "declared_dump"\npath = "dump.md"'
            ),
        },
    )

    config = resolve_workspace_config(entry, embedder_model="daecore/embeddinggemma-300m-memory-ft-v2")

    assert config is not None
    assert not any(row.rel_path == "dump.md" for row in config.admission_report.rejected)
    assert any(
        row.rel_path == "dump.md" and row.reason == "covered by declared source"
        for row in config.admission_report.walker_excluded
    )
