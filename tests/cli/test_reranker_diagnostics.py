from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from daecore.cli import exit_codes, reranker_diagnostics
from daecore.cli.parser.builder import build_parser


def _payload(status: str | None = None) -> dict[str, object]:
    return {
        "schema": "daecore.reranker-diagnostics.v1",
        "model_id": "daecore/test-reranker",
        "hardware_inventory": {
            "devices": [{"vendor": "nvidia", "detail": "fixture"}],
            "candidates": [{"backend": "cuda"}],
        },
        "qualification_requested": status is not None,
        "qualification": None if status is None else {"status": status},
    }


def test_runtime_parser_exposes_local_reranker_diagnostics() -> None:
    args = build_parser().parse_args([
        "runtime",
        "reranker-diagnostics",
        "--qualify",
        "--format",
        "json",
        "--export",
        "receipt.json",
    ])

    assert args.runtime_func is reranker_diagnostics.cmd_reranker_diagnostics
    assert args.qualify is True
    assert args.export == "receipt.json"


def test_json_diagnostics_can_be_exported_without_telemetry(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    payload = _payload("qualified")
    monkeypatch.setattr(reranker_diagnostics, "_diagnostic_payload", lambda _args: payload)
    target = tmp_path / "diagnostics.json"
    args = SimpleNamespace(qualify=True, format="json", export=str(target))

    code = reranker_diagnostics.cmd_reranker_diagnostics(args)

    assert code == exit_codes.OK
    assert json.loads(capsys.readouterr().out) == payload
    assert json.loads(target.read_text(encoding="utf-8")) == payload


def test_failed_qualification_is_diagnostic_failure(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        reranker_diagnostics,
        "_diagnostic_payload",
        lambda _args: _payload("failed"),
    )

    code = reranker_diagnostics.cmd_reranker_diagnostics(
        SimpleNamespace(qualify=True, format="json", export=None)
    )

    assert code == exit_codes.FAILED
    assert json.loads(capsys.readouterr().out)["qualification"]["status"] == "failed"


def test_export_refuses_to_replace_different_evidence(tmp_path) -> None:
    target = tmp_path / "diagnostics.json"
    reranker_diagnostics._write_export(target, _payload())

    with pytest.raises(FileExistsError, match="different diagnostics"):
        reranker_diagnostics._write_export(target, _payload("failed"))
