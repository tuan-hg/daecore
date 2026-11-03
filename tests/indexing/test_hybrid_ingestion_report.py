"""Hybrid declared/discovery composition through report finalization."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from daecore.filesystem_walk import physical_path
from daecore.parsers.auto import parse_auto_outcome
from daecore.retrieval import workspace_resolution
from daecore.retrieval.build import discovery
from daecore.retrieval.build import ingestion_report as build_report
from daecore.storage.index import chunk_projection, connections, ingestion_reports, model_policy
from daecore.workspace.registry import WorkspaceEntry

_BODY = (
    "# Operational guide\n\n"
    "This knowledge document explains a real operating procedure with enough "
    "varied prose for deterministic admission and parser coverage.\n"
)


def _stanza_workspace(repo: Path, wsid: str, source_lines: str) -> WorkspaceEntry:
    """Register `repo` and author its stanza in the configuration authority."""
    from daecore.workspace.registry import register_workspace
    from tests._authority_fixtures import write_stanzas

    entry = WorkspaceEntry(
        workspace_id=wsid,
        display_name=wsid,
        root_path=str(repo),
        added_at="2026-08-03T00:00:00Z",
    )
    register_workspace(entry)
    write_stanzas({wsid: source_lines})
    return entry


def _resolved_hybrid_config(tmp_path: Path):
    repo = tmp_path / "repo"
    document = repo / "docs" / "guide.md"
    document.parent.mkdir(parents=True)
    document.write_text(_BODY, encoding="utf-8")
    entry = _stanza_workspace(
        repo, "ws-hybrid",
        '[[workspace."ws-hybrid".sources]]\nname = "docs"\n'
        'path = "docs/guide.md"',
    )
    config = workspace_resolution.resolve_workspace_config(
        entry,
        embedder_model=model_policy.EMBED_MODEL,
        persistent_admission_cache=False,
    )
    assert config is not None
    return config, document


def test_declared_sources_cannot_hide_an_unqualified_discovery_model(tmp_path):
    from daecore.admission.prototypes import UnqualifiedAdmissionEmbedder

    repo = tmp_path / 'repo'
    repo.mkdir()
    entry = _stanza_workspace(repo, 'ws-invalid', '[[workspace."ws-invalid".sources]]\nname = "docs"\npath = "docs"\nfiles = ["/*.md"]')
    with pytest.raises(UnqualifiedAdmissionEmbedder, match='qualified models:'):
        workspace_resolution.resolve_workspace_config(entry, embedder_model='unqualified/model', persistent_admission_cache=False)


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
    config = workspace_resolution.resolve_workspace_config(
        entry,
        embedder_model=model_policy.EMBED_MODEL,
        persistent_admission_cache=False,
    )
    assert config is not None

    files = discovery.collect_source_files(config)
    assert files.count(covered.resolve()) == 1
    assert files.count(remainder.resolve()) == 1
    assert {item.rel_path for item in config.admission_report.admitted} == {
        "docs/remainder.md"
    }
    assert "docs/covered.md" not in {
        item.rel_path for item in config.admission_report.rejected
    }
    assert {
        item.rel_path: item.reason
        for item in config.admission_report.walker_excluded
    }["docs/covered.md"] == "covered by declared source"


def test_declared_overlap_finalizes_without_redundant_discovery_admission(
    tmp_path,
):
    """A declared-owned candidate has one authority, not two admission votes."""

    config, document = _resolved_hybrid_config(tmp_path)
    source = next(item for item in config.sources if item.origin == "declared")
    outcome = parse_auto_outcome(document, source.name, {}, config.repo_root)
    entries = tuple(build_report.ingestion_report_seed_entries(config)) + tuple(
        build_report.ingestion_entries_for_parse(
            config,
            source,
            document,
            outcome,
            outcome.chunks,
        )
    )

    admissions = [entry for entry in entries if entry.entry_kind == "admission"]
    assert [(entry.origin, entry.verdict) for entry in admissions] == [
        ("declared", "admit")
    ]
    assert any(
        entry.entry_kind == "walker"
        and entry.source_path == "docs/guide.md"
        and entry.reason == "covered by declared source"
        for entry in entries
    )

    conn = connections.open_db(str(tmp_path / "index.db"))
    try:
        chunk_projection.init_schema(conn, embed_dim=3)
        ingestion_reports.begin_ingestion_report(
            conn,
            **build_report.ingestion_report_header(config),
        )
        ingestion_reports.upsert_ingestion_entries(conn, entries)
        summary = ingestion_reports.finalize_ingestion_report(conn, "ws-hybrid")
    finally:
        conn.close()

    assert summary.complete
    assert summary.admitted_files == 1
    assert summary.walker_excluded == 1
    assert summary.parser_files == 1


@pytest.mark.skipif(os.name != "nt", reason="Windows path identity contract")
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

    config = workspace_resolution.resolve_workspace_config(
        entry,
        embedder_model=model_policy.EMBED_MODEL,
        persistent_admission_cache=False,
    )

    assert config is not None
    rel_path = relative.as_posix()
    assert rel_path not in {
        item.rel_path for item in config.admission_report.admitted
    }
    assert {
        item.rel_path: item.reason
        for item in config.admission_report.walker_excluded
    }[rel_path] == "covered by declared source"
