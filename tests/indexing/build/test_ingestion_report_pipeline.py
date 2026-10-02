"""Ingestion evidence carried across source and row build stages."""
from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

from daecore.retrieval.build import source as build_source
from daecore.retrieval.build.contract import SourceRevision
from daecore.retrieval.build.rows import stage_ingestion_entry_batch
from daecore.retrieval.build.state import initialize_build_state
from daecore.storage.index import chunk_projection, connections, ingestion_reports
from daecore.storage.index.ingestion_reports import IngestionReportEntry
from tests._helpers.build_contract import make_build_semantic_contract


def _candidate(path: Path):
    conn = connections.open_db(path)
    chunk_projection.init_schema(conn, embed_dim=3)
    initialize_build_state(
        conn,
        contract=make_build_semantic_contract(),
        source_revision=SourceRevision.from_items([]),
        build_id="build-1",
        started_at="2026-07-18T12:00:00Z",
    )
    return conn


def test_ingestion_entry_batch_commits_without_a_chunk_window(tmp_path: Path) -> None:
    conn = _candidate(tmp_path / "candidate.db")
    try:
        ingestion_reports.begin_ingestion_report(
            conn,
            workspace_id="ws",
            admission_snapshot_sha256=None,
            ignore_sha256=None,
            source_manifest_sha256="a" * 64,
            enumeration_complete=True,
            enumeration_error=None,
            directories_seen=0,
            files_seen=0,
            prototype_fingerprint=None,
            embedder_fingerprint="model",
        )
        conn.commit()
        stage_ingestion_entry_batch(
            conn,
            (
                IngestionReportEntry(
                    workspace_id="ws",
                    entry_kind="admission",
                    source_name="",
                    source_path="ignored.log",
                    origin="discovered",
                    origin_subtype="convention",
                    verdict="reject",
                    stage="stage1",
                    reason="not an indexable extension",
                ),
            ),
        )

        assert conn.execute(
            "SELECT COUNT(*) FROM ingestion_report_entries"
        ).fetchone()[0] == 1
    finally:
        conn.close()


def _source_config(tmp_path: Path, filename: str, content: str):
    source_file = tmp_path / filename
    source_file.write_text(content, encoding="utf-8")
    source = SimpleNamespace(
        name="docs",
        parser="auto",
        parser_options={},
        path=str(source_file),
        path_glob=None,
        glob=None,
        recursive=False,
        exclude_globs=(),
    )
    config = SimpleNamespace(
        repo_root=tmp_path,
        sources=(source,),
        discovery_content_snapshot_store=None,
        workspace_id="ws-test",
    )
    return source_file, source, config


def test_workspace_window_reports_typed_zero_chunk_outcome(
    monkeypatch,
    tmp_path,
    caplog,
) -> None:
    source_file, source, config = _source_config(tmp_path, "empty.txt", "")
    parsed = []

    with caplog.at_level(logging.WARNING, logger="daecore.retrieval.build.source"):
        windows = list(build_source.iter_workspace_chunk_windows(
            config,
            max_groups=10,
            on_parsed=lambda *args: parsed.append(args),
        ))

    assert windows == []
    assert "parser-outcome" in caplog.text
    assert "disposition=empty" in caplog.text
    assert "reason=empty_input" in caplog.text
    assert len(parsed) == 1
    assert parsed[0][0] is source
    assert parsed[0][1] == source_file
    assert parsed[0][2].disposition == "empty"
    assert parsed[0][3] == []


def test_workspace_window_includes_configured_auto_sources(tmp_path) -> None:
    source_file, source, config = _source_config(
        tmp_path,
        "guide.md",
        "## Guide\n\nUseful guidance.\n",
    )
    parsed = []

    windows = list(build_source.iter_workspace_chunk_windows(
        config,
        max_groups=10,
        on_parsed=lambda *args: parsed.append(args),
    ))

    assert len(parsed) == 1
    assert parsed[0][0] is source
    assert parsed[0][1] == source_file
    assert parsed[0][2].disposition == "parsed"
    assert [chunk["section_path"] for chunk in parsed[0][3]] == ["## Guide"]
    assert [[chunk["section_path"] for chunk in window] for window in windows] == [["## Guide"]]
    assert "Useful guidance." in windows[0][0]["content"]
