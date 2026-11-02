"""Durable, generation-scoped ingestion report contracts."""
from __future__ import annotations

import re
from dataclasses import replace

import pytest

from daecore.storage.index import chunk_projection, connections, ingestion_reports, metadata, schema
from daecore.storage.index.ingestion_reports import (
    IngestionReportEntry,
    IngestionReportIntegrityError,
)


def _connection(tmp_path):
    conn = connections.open_db(tmp_path / "index.db", encryption_key=b"r" * 32)
    chunk_projection.init_schema(conn, embed_dim=3)
    return conn


def _begin(conn, workspace_id: str = "ws-a") -> None:
    ingestion_reports.begin_ingestion_report(
        conn,
        workspace_id=workspace_id,
        admission_snapshot_sha256="a" * 64,
        ignore_sha256="b" * 64,
        source_manifest_sha256="c" * 64,
        enumeration_complete=True,
        enumeration_error=None,
        directories_seen=4,
        files_seen=7,
        prototype_fingerprint="model|prototypes|maxseq=512",
        embedder_fingerprint="model",
        student_fingerprint="student-model",
    )


def _admission(
    *,
    source: str = "",
    path: str = "docs/guide.md",
    origin: str = "discovered",
    digest: str = "d" * 64,
) -> IngestionReportEntry:
    return IngestionReportEntry(
        workspace_id="ws-a",
        entry_kind="admission",
        source_name=source,
        source_path=path,
        origin=origin,
        origin_subtype="convention" if origin == "discovered" else None,
        verdict="admit",
        stage="stage2" if origin == "discovered" else "declared",
        reason="approved for indexing",
        flagged=False,
        input_content_sha256=digest,
    )


def _parser(
    *,
    source: str = "docs",
    path: str = "docs/guide.md",
    origin: str = "discovered",
    digest: str = "d" * 64,
    chunks: int = 2,
) -> IngestionReportEntry:
    return IngestionReportEntry(
        workspace_id="ws-a",
        entry_kind="parser",
        source_name=source,
        source_path=path,
        origin=origin,
        origin_subtype="convention" if origin == "discovered" else None,
        reason="chunks_emitted",
        parser_name="auto",
        parser_shape="sections",
        parser_band="CONFIDENT",
        parser_disposition="parsed",
        input_content_sha256=digest,
        input_bytes=120,
        records_seen=0,
        records_emitted=0,
        skipped_records=0,
        malformed_records=0,
        chunk_count=chunks,
    )


def test_current_schema_creates_generation_report_tables(tmp_path):
    conn = _connection(tmp_path)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        assert "ingestion_reports" in tables
        assert "ingestion_report_entries" in tables
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index'"
            )
        }
        assert "idx_ingestion_report_path_workspace" in indexes
        assert metadata.get_meta(conn, "schema_version") == str(schema.SCHEMA_VERSION)
        # Pinned so a schema move forces this test to be re-read rather than
        # carried forward on whatever the code declares.
        assert schema.SCHEMA_VERSION == 37
        # The index version covers report identity; the table carries no stamp.
        assert 'report_schema' not in {row[1] for row in conn.execute('PRAGMA table_info(ingestion_reports)')}
        columns = {row[1] for row in conn.execute('PRAGMA table_info(documents)')}
        assert {'extraction_json', 'record_units_ref_bytes'} <= columns
    finally:
        conn.close()


def test_report_finalization_persists_counts_and_content_hash(tmp_path):
    conn = _connection(tmp_path)
    try:
        _begin(conn)
        ingestion_reports.upsert_ingestion_entries(
            conn,
            [
                _admission(),
                _parser(),
                IngestionReportEntry(
                    workspace_id="ws-a",
                    entry_kind="admission",
                    source_name="",
                    source_path="tmp/data.jsonl",
                    origin="discovered",
                    origin_subtype="convention",
                    verdict="reject",
                    stage="stage2",
                    reason="confident junk",
                    flagged=False,
                    margin=-0.3,
                    input_content_sha256="e" * 64,
                ),
                IngestionReportEntry(
                    workspace_id="ws-a",
                    entry_kind="walker",
                    source_name="",
                    source_path="node_modules/pkg/readme.md",
                    origin="discovered",
                    origin_subtype="convention",
                    stage="walker",
                    reason="matched skip directory",
                ),
            ],
        )

        summary = ingestion_reports.finalize_ingestion_report(conn, "ws-a")
        conn.commit()

        assert summary.complete is True
        assert summary.admission_candidates == 2
        assert summary.admitted_files == 1
        assert summary.rejected_files == 1
        assert summary.walker_excluded == 1
        assert summary.parser_files == 1
        assert summary.zero_chunk_files == 0
        assert summary.emitted_chunks == 2
        assert summary.student_fingerprint == "student-model"
        assert len(summary.source_snapshot_sha256) == 64
        assert len(summary.report_sha256) == 64
        assert ingestion_reports.verify_ingestion_report(conn, "ws-a") == summary
    finally:
        conn.close()


def test_overlapping_source_occurrences_remain_distinct(tmp_path):
    conn = _connection(tmp_path)
    try:
        _begin(conn)
        entries = []
        for source in ("docs", "all_markdown"):
            entries.extend([
                _admission(source=source, origin="declared"),
                _parser(source=source, origin="declared"),
            ])
        ingestion_reports.upsert_ingestion_entries(conn, entries)
        summary = ingestion_reports.finalize_ingestion_report(conn, "ws-a")

        parser_rows = ingestion_reports.read_ingestion_report_entries(
            conn,
            workspace_id="ws-a",
            entry_kind="parser",
            source_path="docs/guide.md",
        )
        assert summary.parser_files == 2
        assert [row.source_name for row in parser_rows] == ["all_markdown", "docs"]
    finally:
        conn.close()


def test_discovered_parser_bytes_must_match_admission_bytes(tmp_path):
    conn = _connection(tmp_path)
    try:
        _begin(conn)
        ingestion_reports.upsert_ingestion_entries(
            conn,
            [_admission(digest="1" * 64), _parser(digest="2" * 64)],
        )

        with pytest.raises(
            IngestionReportIntegrityError,
            match="differ from the bytes approved by admission",
        ):
            ingestion_reports.finalize_ingestion_report(conn, "ws-a")
    finally:
        conn.close()


def test_unreadable_discovered_parser_keeps_typed_outcome_without_false_hash_mismatch(tmp_path):
    conn = _connection(tmp_path)
    try:
        _begin(conn)
        ingestion_reports.upsert_ingestion_entries(
            conn,
            [
                _admission(),
                replace(
                    _parser(),
                    input_content_sha256=None,
                    parser_disposition="unreadable",
                    input_bytes=None,
                    chunk_count=0,
                ),
            ],
        )

        summary = ingestion_reports.finalize_ingestion_report(conn, "ws-a")

        assert summary.complete is True
        assert summary.nonparsed_files == 1
        assert summary.zero_chunk_files == 1
    finally:
        conn.close()


def test_parsed_discovered_entry_requires_an_input_hash(tmp_path):
    conn = _connection(tmp_path)
    try:
        _begin(conn)
        ingestion_reports.upsert_ingestion_entries(
            conn,
            [_admission(), replace(_parser(), input_content_sha256=None)],
        )

        with pytest.raises(
            IngestionReportIntegrityError,
            match="incomplete ingestion evidence row",
        ):
            ingestion_reports.finalize_ingestion_report(conn, "ws-a")
    finally:
        conn.close()


def test_discovered_candidate_admit_requires_parser_evidence(tmp_path):
    conn = _connection(tmp_path)
    try:
        _begin(conn)
        ingestion_reports.upsert_ingestion_entries(
            conn,
            [replace(_admission(), source_name="")],
        )

        with pytest.raises(
            IngestionReportIntegrityError,
            match="admitted discovery candidate has no parser evidence",
        ):
            ingestion_reports.finalize_ingestion_report(conn, "ws-a")
    finally:
        conn.close()


def test_report_rejects_parser_evidence_without_a_disposition(tmp_path):
    conn = _connection(tmp_path)
    try:
        _begin(conn)
        ingestion_reports.upsert_ingestion_entries(
            conn,
            [
                _admission(),
                replace(_parser(), parser_disposition=None),
            ],
        )

        with pytest.raises(
            IngestionReportIntegrityError,
            match="incomplete ingestion evidence row",
        ):
            ingestion_reports.finalize_ingestion_report(conn, "ws-a")
    finally:
        conn.close()


def test_tampered_entry_is_rejected_by_report_readback(tmp_path):
    conn = _connection(tmp_path)
    try:
        _begin(conn)
        ingestion_reports.upsert_ingestion_entries(conn, [_admission(), _parser()])
        ingestion_reports.finalize_ingestion_report(conn, "ws-a")
        conn.execute(
            "UPDATE ingestion_report_entries SET reason = 'tampered' "
            "WHERE workspace_id = 'ws-a' AND entry_kind = 'parser'"
        )

        with pytest.raises(IngestionReportIntegrityError, match="report hash"):
            ingestion_reports.verify_ingestion_report(conn, "ws-a")
    finally:
        conn.close()


def test_path_delete_and_refinalize_removes_stale_explanation(tmp_path):
    conn = _connection(tmp_path)
    try:
        _begin(conn)
        ingestion_reports.upsert_ingestion_entries(conn, [_admission(), _parser()])
        ingestion_reports.finalize_ingestion_report(conn, "ws-a")

        ingestion_reports.delete_ingestion_entries_for_path(
            conn,
            workspace_id="ws-a",
            source_path="docs/guide.md",
            admitted_only=True,
        )
        summary = ingestion_reports.finalize_ingestion_report(conn, "ws-a")

        assert summary.admission_candidates == 0
        assert summary.parser_files == 0
        assert ingestion_reports.read_ingestion_report_entries(
            conn, workspace_id="ws-a"
        ) == []
    finally:
        conn.close()


def test_single_path_finalization_does_not_rescan_the_workspace(tmp_path):
    conn = _connection(tmp_path)
    try:
        _begin(conn)
        entries = []
        for index in range(50):
            source = f"source-{index}"
            path = f"docs/{index}.md"
            digest = f"{index + 1:064x}"
            entries.extend((
                _admission(
                    source=source,
                    path=path,
                    origin="declared",
                    digest=digest,
                ),
                _parser(
                    source=source,
                    path=path,
                    origin="declared",
                    digest=digest,
                ),
            ))
        ingestion_reports.upsert_ingestion_entries(conn, entries)
        ingestion_reports.finalize_ingestion_report(conn, "ws-a")
        conn.commit()
        previous = ingestion_reports.verify_ingestion_report_summary(conn, "ws-a")

        target_path = "docs/25.md"
        replacement_digest = "f" * 64
        ingestion_reports.upsert_ingestion_entries(conn, [
            _admission(
                source="source-25",
                path=target_path,
                origin="declared",
                digest=replacement_digest,
            ),
            _parser(
                source="source-25",
                path=target_path,
                origin="declared",
                digest=replacement_digest,
                chunks=3,
            ),
        ])

        statements = []
        conn.set_trace_callback(statements.append)
        summary = ingestion_reports.finalize_ingestion_report(
            conn,
            "ws-a",
            changed_paths=(target_path,),
            previous_report_sha256=previous.report_sha256,
        )
        conn.set_trace_callback(None)
        reads = [
            ' '.join(sql.lower().split()) for sql in statements
            if sql.lstrip().lower().startswith('select') and 'ingestion_report_entries' in sql
        ]
        assert reads, 'the changed path must still be checked'
        for sql in reads:
            where = sql.partition('where')[2]
            where = re.split(r'\b(?:order\s+by|group\s+by|limit)\b', where)[0]
            assert re.search(r'\bsource_path\s*(?:=|in\b)', where), sql

        assert summary.complete is True
        assert summary.emitted_chunks == 101
        assert ingestion_reports.verify_ingestion_report(conn, "ws-a") == summary

        reference_dir = tmp_path / 'reference'
        reference_dir.mkdir()
        reference = _connection(reference_dir)
        try:
            _begin(reference)
            reference_entries = [
                entry
                for entry in entries
                if not (
                    entry.source_name == "source-25"
                    and entry.source_path == target_path
                )
            ]
            reference_entries.extend((
                _admission(
                    source="source-25",
                    path=target_path,
                    origin="declared",
                    digest=replacement_digest,
                ),
                _parser(
                    source="source-25",
                    path=target_path,
                    origin="declared",
                    digest=replacement_digest,
                    chunks=3,
                ),
            ))
            ingestion_reports.upsert_ingestion_entries(reference, reference_entries)
            reference_summary = ingestion_reports.finalize_ingestion_report(reference, "ws-a")
        finally:
            reference.close()

        assert summary.report_sha256 == reference_summary.report_sha256
        assert (
            summary.source_snapshot_sha256
            == reference_summary.source_snapshot_sha256
        )
    finally:
        conn.close()


def test_single_path_finalization_rejects_the_wrong_preflight_hash(tmp_path):
    conn = _connection(tmp_path)
    try:
        _begin(conn)
        ingestion_reports.upsert_ingestion_entries(conn, [_admission(), _parser()])
        ingestion_reports.finalize_ingestion_report(conn, "ws-a")
        ingestion_reports.upsert_ingestion_entries(
            conn,
            [replace(_parser(), chunk_count=3)],
        )

        with pytest.raises(
            IngestionReportIntegrityError,
            match="changed after its delta preflight",
        ):
            ingestion_reports.finalize_ingestion_report(
                conn,
                "ws-a",
                changed_paths=("docs/guide.md",),
                previous_report_sha256="0" * 64,
            )
    finally:
        conn.close()


def test_report_rows_never_accept_document_content_column(tmp_path):
    conn = _connection(tmp_path)
    try:
        columns = {
            row[1]
            for row in conn.execute("PRAGMA table_info(ingestion_report_entries)")
        }
        assert "content" not in IngestionReportEntry.__dataclass_fields__
        assert "content" not in columns
    finally:
        conn.close()


def test_path_lookup_uses_the_path_first_covering_index(tmp_path):
    conn = _connection(tmp_path)
    try:
        plan = conn.execute(
            "EXPLAIN QUERY PLAN SELECT DISTINCT workspace_id "
            "FROM ingestion_report_entries WHERE source_path = ?",
            ("docs/guide.md",),
        ).fetchall()

        assert any(
            "idx_ingestion_report_path_workspace" in str(row["detail"])
            for row in plan
        )
    finally:
        conn.close()
