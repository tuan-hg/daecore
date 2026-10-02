"""Fixtures that seed an indexed document and its ingestion evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tests._helpers.chunks import make_chunk, project_chunks


def seed_indexed_document(
    conn: Any,
    *,
    config: Any,
    source: Any,
    document: Path,
    content: str,
    section_path: str,
    workspace_id: str,
) -> None:
    """Write one document, chunk it, and finalize matching report evidence."""

    from daecore.filesystem_walk import logical_relative_path
    from daecore.parsers.auto import parse_auto_outcome
    from daecore.retrieval.build import ingest as build_ingest
    from daecore.storage.index import chunk_projection, ingestion_reports

    document.write_text(content, encoding="utf-8")
    source_path = logical_relative_path(document, config.repo_root)
    chunk = make_chunk(
        content,
        source=source.name,
        source_path=source_path,
        section_path=section_path,
        workspace_id=workspace_id,
    )
    project_chunks(
        [chunk],
        source_name=source.name,
        source_path=str(source.path),
    )
    chunk_projection.insert_chunk(
        conn,
        chunk=chunk,
        embedding=[0.0] * 768,
        now_epoch=1_700_000_000,
    )

    outcome = parse_auto_outcome(
        document,
        source.name,
        {},
        config.repo_root,
    )
    ingestion_reports.begin_ingestion_report(
        conn,
        **build_ingest._ingestion_report_header(config),
    )
    ingestion_reports.upsert_ingestion_entries(
        conn,
        tuple(build_ingest._ingestion_report_seed_entries(config))
        + tuple(
            build_ingest._ingestion_entries_for_parse(
                config,
                source,
                document,
                outcome,
                outcome.chunks,
            )
        ),
    )
    ingestion_reports.finalize_ingestion_report(conn, workspace_id)


__all__ = ["seed_indexed_document"]
