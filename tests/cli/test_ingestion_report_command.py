"""Current-generation ingestion report CLI contracts."""
from __future__ import annotations

import argparse
import json
from types import SimpleNamespace

import daecore.cli.retrieval_commands as retrieval_commands
import daecore.storage.ingestion_reports as ingestion_reports
from daecore import storage
from daecore.cli import exit_codes
from daecore.cli.retrieval_commands import reports
from daecore.storage.ingestion_reports import IngestionReportEntry


def _seed_report(
    path,
    *,
    workspace_id: str = "ws-a",
    source_path: str = "docs/guide.md",
) -> None:
    conn = storage.open_db(path)
    try:
        storage.init_schema(conn, embed_dim=3)
        storage.begin_ingestion_report(
            conn,
            workspace_id=workspace_id,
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
        storage.upsert_ingestion_entries(
            conn,
            (
                IngestionReportEntry(
                    workspace_id=workspace_id,
                    entry_kind="admission",
                    source_name="docs",
                    source_path=source_path,
                    origin="declared",
                    verdict="admit",
                    stage="declared",
                    reason="declared source",
                    input_content_sha256="b" * 64,
                ),
                IngestionReportEntry(
                    workspace_id=workspace_id,
                    entry_kind="parser",
                    source_name="docs",
                    source_path=source_path,
                    origin="declared",
                    reason="chunks_emitted",
                    parser_name="auto",
                    parser_shape="sections",
                    parser_band="CONFIDENT",
                    parser_disposition="parsed",
                    input_content_sha256="b" * 64,
                    input_bytes=120,
                    chunk_count=2,
                ),
            ),
        )
        storage.finalize_ingestion_report(conn, workspace_id)
        conn.commit()
    finally:
        conn.close()


def _args(**overrides):
    values = {
        "config": None,
        "workspace": None,
        "path": None,
        "json": False,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def test_ingestion_report_json_is_versioned_and_content_free(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    index_path = tmp_path / "index.db"
    _seed_report(index_path)
    monkeypatch.setattr(
        retrieval_commands,
        "_load_config",
        lambda _args: SimpleNamespace(index_path=index_path),
    )

    code = reports.cmd_ingestion_report(
        _args(workspace="ws-a", path="docs/guide.md", json=True)
    )

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert code == exit_codes.OK
    assert captured.err == ""
    assert payload["schema_version"] == 1
    assert payload["ok"] is True
    assert payload["summaries"][0]["workspace_id"] == "ws-a"
    assert [entry["entry_kind"] for entry in payload["entries"]] == [
        "admission",
        "parser",
    ]
    assert "content" not in payload["entries"][0]


def test_ingestion_report_human_summary_does_not_dump_entries_by_default(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    index_path = tmp_path / "index.db"
    _seed_report(index_path)
    monkeypatch.setattr(
        retrieval_commands,
        "_load_config",
        lambda _args: SimpleNamespace(index_path=index_path),
    )

    code = reports.cmd_ingestion_report(_args())

    captured = capsys.readouterr()
    assert code == exit_codes.OK
    assert "ws-a" in captured.out
    assert "parser files" in captured.out
    assert "docs/guide.md" not in captured.out


def test_path_filter_verifies_only_workspaces_with_matching_evidence(
    tmp_path,
    monkeypatch,
) -> None:
    index_path = tmp_path / "index.db"
    _seed_report(index_path, workspace_id="ws-a", source_path="docs/a.md")
    _seed_report(index_path, workspace_id="ws-b", source_path="docs/b.md")
    config = SimpleNamespace(index_path=index_path)
    real_verify = ingestion_reports.verify_ingestion_report
    verified = []

    def _verify(conn, workspace_id):
        verified.append(workspace_id)
        return real_verify(conn, workspace_id)

    monkeypatch.setattr(ingestion_reports, "verify_ingestion_report", _verify)

    payload = reports._read_ingestion_payload(
        config,
        workspace=None,
        source_path="docs/b.md",
    )

    assert verified == ["ws-b"]
    assert [item["workspace_id"] for item in payload["summaries"]] == ["ws-b"]
    assert {item["source_path"] for item in payload["entries"]} == {"docs/b.md"}


def test_path_filter_without_matching_evidence_fails(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    index_path = tmp_path / "index.db"
    _seed_report(index_path)
    monkeypatch.setattr(
        retrieval_commands,
        "_load_config",
        lambda _args: SimpleNamespace(index_path=index_path),
    )

    code = reports.cmd_ingestion_report(
        _args(path="docs/missing.md", json=True)
    )

    payload = json.loads(capsys.readouterr().out)
    assert code == exit_codes.FAILED
    assert payload["ok"] is False
    assert payload["code"] == "report_missing"


def test_ingestion_report_json_missing_index_is_parseable(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    index_path = tmp_path / "missing.db"
    monkeypatch.setattr(
        retrieval_commands,
        "_load_config",
        lambda _args: SimpleNamespace(index_path=index_path),
    )

    code = reports.cmd_ingestion_report(_args(json=True))

    payload = json.loads(capsys.readouterr().out)
    assert code == exit_codes.FAILED
    assert payload["ok"] is False
    assert payload["schema_version"] == 1
    assert payload["code"] == "index_missing"


def test_ingestion_report_parser_leaf_is_wired() -> None:
    from daecore.cli.parser import build_parser

    args = build_parser().parse_args(
        ["report", "ingestion", "--workspace", "ws-a", "--json"]
    )
    assert args.report_cmd == "ingestion"
    assert args.workspace == "ws-a"
    assert args.json is True
    assert callable(args.report_func)
