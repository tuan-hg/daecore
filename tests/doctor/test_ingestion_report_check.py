"""Doctor validation of generation-scoped ingestion evidence."""
from __future__ import annotations

from types import SimpleNamespace

from daecore import storage
from daecore.doctor.checks import _check_ingestion_report
from daecore.storage.ingestion_reports import IngestionReportEntry


def _config(path):
    return SimpleNamespace(index_path=path)


def _database(path):
    conn = storage.open_db(path)
    storage.init_schema(conn, embed_dim=3)
    conn.commit()
    return conn


def _begin(conn) -> None:
    storage.begin_ingestion_report(
        conn,
        workspace_id="ws-a",
        admission_snapshot_sha256=None,
        ignore_sha256=None,
        source_manifest_sha256="a" * 64,
        enumeration_complete=True,
        enumeration_error=None,
        directories_seen=0,
        files_seen=1,
        prototype_fingerprint=None,
        embedder_fingerprint="model",
    )


def _entries(*, chunks: int):
    digest = "b" * 64
    return (
        IngestionReportEntry(
            workspace_id="ws-a",
            entry_kind="admission",
            source_name="docs",
            source_path="docs/guide.md",
            origin="declared",
            verdict="admit",
            stage="declared",
            reason="declared source",
            input_content_sha256=digest,
        ),
        IngestionReportEntry(
            workspace_id="ws-a",
            entry_kind="parser",
            source_name="docs",
            source_path="docs/guide.md",
            origin="declared",
            reason="chunks_emitted" if chunks else "no_indexable_content",
            parser_name="auto",
            parser_shape="sections",
            parser_band="CONFIDENT",
            parser_disposition="parsed" if chunks else "empty",
            input_content_sha256=digest,
            input_bytes=120,
            chunk_count=chunks,
        ),
    )


def test_missing_ingestion_report_fails(tmp_path) -> None:
    path = tmp_path / "index.db"
    _database(path).close()

    finding = _check_ingestion_report(_config(path))

    assert finding.status == "FAIL"
    assert "no ingestion reports" in finding.message


def test_incomplete_ingestion_report_fails(tmp_path) -> None:
    path = tmp_path / "index.db"
    conn = _database(path)
    _begin(conn)
    conn.commit()
    conn.close()

    finding = _check_ingestion_report(_config(path))

    assert finding.status == "FAIL"
    assert "incomplete" in finding.message


def test_tampered_ingestion_report_fails(tmp_path) -> None:
    path = tmp_path / "index.db"
    conn = _database(path)
    _begin(conn)
    storage.upsert_ingestion_entries(conn, _entries(chunks=1))
    storage.finalize_ingestion_report(conn, "ws-a")
    conn.execute(
        "UPDATE ingestion_report_entries SET reason = 'tampered' "
        "WHERE entry_kind = 'parser'"
    )
    conn.commit()
    conn.close()

    finding = _check_ingestion_report(_config(path))

    assert finding.status == "FAIL"
    assert "hash" in finding.message


def test_zero_chunk_parser_outcome_warns(tmp_path) -> None:
    path = tmp_path / "index.db"
    conn = _database(path)
    _begin(conn)
    storage.upsert_ingestion_entries(conn, _entries(chunks=0))
    storage.finalize_ingestion_report(conn, "ws-a")
    conn.commit()
    conn.close()

    finding = _check_ingestion_report(_config(path))

    assert finding.status == "WARN"
    assert "1 zero-chunk" in finding.message


def test_complete_ingestion_report_is_healthy(tmp_path) -> None:
    path = tmp_path / "index.db"
    conn = _database(path)
    _begin(conn)
    storage.upsert_ingestion_entries(conn, _entries(chunks=2))
    storage.finalize_ingestion_report(conn, "ws-a")
    conn.commit()
    conn.close()

    finding = _check_ingestion_report(_config(path))

    assert finding.status == "OK"
    assert "1 workspace" in finding.message
    assert finding.payload["parser_files"] == 1
