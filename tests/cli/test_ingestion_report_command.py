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


def _seed_anomaly_report(path, *, anomaly_count: int = 1) -> None:
    conn = storage.open_db(path)
    try:
        storage.init_schema(conn, embed_dim=3)
        storage.begin_ingestion_report(
            conn,
            workspace_id="ws-anomalies",
            admission_snapshot_sha256=None,
            ignore_sha256=None,
            source_manifest_sha256="c" * 64,
            enumeration_complete=True,
            enumeration_error=None,
            directories_seen=1,
            files_seen=anomaly_count + 1,
            prototype_fingerprint=None,
            embedder_fingerprint="model",
        )
        entries = []
        for index in range(anomaly_count):
            source_path = f"docs/empty-{index:03}.md"
            entries.extend((
                IngestionReportEntry(
                    workspace_id="ws-anomalies",
                    entry_kind="admission",
                    source_name="docs",
                    source_path=source_path,
                    origin="declared",
                    verdict="admit",
                    stage="declared",
                    reason="declared source",
                    input_content_sha256="d" * 64,
                ),
                IngestionReportEntry(
                    workspace_id="ws-anomalies",
                    entry_kind="parser",
                    source_name="docs",
                    source_path=source_path,
                    origin="declared",
                    reason="empty_input",
                    parser_name="auto",
                    parser_disposition="empty",
                    input_content_sha256="d" * 64,
                    input_bytes=0,
                    chunk_count=0,
                ),
            ))
        entries.extend((
            IngestionReportEntry(
                workspace_id="ws-anomalies",
                entry_kind="admission",
                source_name="docs",
                source_path="docs/healthy.md",
                origin="declared",
                verdict="admit",
                stage="declared",
                reason="declared source",
                input_content_sha256="e" * 64,
            ),
            IngestionReportEntry(
                workspace_id="ws-anomalies",
                entry_kind="parser",
                source_name="docs",
                source_path="docs/healthy.md",
                origin="declared",
                reason="chunks_emitted",
                parser_name="auto",
                parser_disposition="parsed",
                input_content_sha256="e" * 64,
                input_bytes=100,
                chunk_count=2,
            ),
        ))
        storage.upsert_ingestion_entries(conn, entries)
        storage.finalize_ingestion_report(conn, "ws-anomalies")
        conn.commit()
    finally:
        conn.close()


def _seed_mixed_anomaly_report(path) -> None:
    conn = storage.open_db(path)
    try:
        storage.init_schema(conn, embed_dim=3)
        storage.begin_ingestion_report(
            conn,
            workspace_id="ws-mixed",
            admission_snapshot_sha256=None,
            ignore_sha256=None,
            source_manifest_sha256="f" * 64,
            enumeration_complete=True,
            enumeration_error=None,
            directories_seen=1,
            files_seen=60,
            prototype_fingerprint=None,
            embedder_fingerprint="model",
        )
        entries = []
        for index in range(55):
            entries.append(IngestionReportEntry(
                workspace_id="ws-mixed",
                entry_kind="admission",
                source_name="docs",
                source_path=f"docs/rejected-{index:03}.md",
                origin="declared",
                verdict="reject",
                stage="policy",
                reason="rejected by policy",
                input_content_sha256="1" * 64,
            ))
        for index in range(5):
            source_path = f"docs/empty-{index:03}.md"
            entries.extend((
                IngestionReportEntry(
                    workspace_id="ws-mixed",
                    entry_kind="admission",
                    source_name="docs",
                    source_path=source_path,
                    origin="declared",
                    verdict="admit",
                    stage="declared",
                    reason="declared source",
                    input_content_sha256="2" * 64,
                ),
                IngestionReportEntry(
                    workspace_id="ws-mixed",
                    entry_kind="parser",
                    source_name="docs",
                    source_path=source_path,
                    origin="declared",
                    reason="empty_input",
                    parser_name="auto",
                    parser_disposition="empty",
                    input_content_sha256="2" * 64,
                    input_bytes=0,
                    chunk_count=0,
                ),
            ))
        storage.upsert_ingestion_entries(conn, entries)
        storage.finalize_ingestion_report(conn, "ws-mixed")
        conn.commit()
    finally:
        conn.close()


def _args(**overrides):
    values = {
        "config": None,
        "workspace": None,
        "path": None,
        "all": False,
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
    assert payload["schema_version"] == 2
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


def test_default_ingestion_report_shows_only_bounded_anomalies(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    index_path = tmp_path / "index.db"
    _seed_anomaly_report(index_path, anomaly_count=55)
    monkeypatch.setattr(
        retrieval_commands,
        "_load_config",
        lambda _args: SimpleNamespace(index_path=index_path),
    )

    code = reports.cmd_ingestion_report(_args(json=True))

    payload = json.loads(capsys.readouterr().out)
    assert code == exit_codes.OK
    assert payload["entry_scope"] == "anomalies"
    assert payload["entries_truncated"] is True
    assert len(payload["entries"]) == 50
    assert {entry["source_path"] for entry in payload["entries"]}.isdisjoint(
        {"docs/healthy.md"}
    )


def test_bounded_anomalies_do_not_let_one_kind_hide_another(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    index_path = tmp_path / "index.db"
    _seed_mixed_anomaly_report(index_path)
    monkeypatch.setattr(
        retrieval_commands,
        "_load_config",
        lambda _args: SimpleNamespace(index_path=index_path),
    )

    code = reports.cmd_ingestion_report(_args(json=True))

    payload = json.loads(capsys.readouterr().out)
    assert code == exit_codes.OK
    assert len(payload["entries"]) == 50
    kinds = [entry["entry_kind"] for entry in payload["entries"]]
    assert kinds.count("parser") == 5
    assert kinds.count("admission") == 45


def test_all_returns_full_workspace_evidence_only_when_explicit(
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
        _args(workspace="ws-a", all=True, json=True),
    )

    payload = json.loads(capsys.readouterr().out)
    assert code == exit_codes.OK
    assert payload["entry_scope"] == "all"
    assert payload["entry_limit"] is None
    assert payload["entries_truncated"] is False
    assert [entry["entry_kind"] for entry in payload["entries"]] == [
        "admission",
        "parser",
    ]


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
    assert payload["schema_version"] == 2
    assert payload["code"] == "index_missing"


def test_ingestion_report_parser_leaf_is_wired() -> None:
    from daecore.cli.parser import build_parser

    args = build_parser().parse_args(
        ["reports", "ingestion", "--workspace", "ws-a", "--json"]
    )
    assert args.reports_cmd == "ingestion"
    assert args.workspace == "ws-a"
    assert args.json is True
    assert callable(args.reports_func)

    full = build_parser().parse_args(
        ["reports", "ingestion", "--workspace", "ws-a", "--all", "--json"]
    )
    assert full.all is True


def test_ingestion_report_preserves_qualified_name_guidance(
    tmp_path, monkeypatch, capsys,
) -> None:
    from daecore.workspace.registry import WorkspaceEntry, register_workspace

    for wsid, parent in (("ws-aaaaaaaa", "one"), ("ws-bbbbbbbb", "two")):
        register_workspace(WorkspaceEntry(
            workspace_id=wsid,
            display_name="same",
            root_path=str(tmp_path / parent / "same"),
        ))
    monkeypatch.setattr(
        retrieval_commands,
        "_load_config",
        lambda _args: (_ for _ in ()).throw(AssertionError("selector widened")),
    )

    code = reports.cmd_ingestion_report(_args(workspace="same", json=True))

    payload = json.loads(capsys.readouterr().out)
    assert code == exit_codes.FAILED
    assert payload["code"] == "workspace_invalid"
    assert "same@aaaaaaaa" in payload["error"]
    assert "same@bbbbbbbb" in payload["error"]
