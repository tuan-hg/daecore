"""`daecore report observability reset` — clears the query log via query_log.truncate().

Exercised against an ISOLATED query-log path (DAECORE_QUERY_LOG_PATH), never the
live ~/.daecore store. Verifies the file is truncated, exit-0 on success, and a
non-zero exit when truncate() reports failure.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_observability_reset_truncates_isolated_log(
    tmp_path, monkeypatch, capsys,
) -> None:
    log = tmp_path / 'queries.jsonl'
    log.write_text('{"tool":"recall_constraints"}\n{"tool":"brief"}\n', encoding='utf-8')
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(log))

    from daecore.cli.retrieval_commands import cmd_observability_reset

    rc = cmd_observability_reset(argparse.Namespace())
    assert rc == 0
    captured = capsys.readouterr()
    assert "query log cleared" in captured.out
    assert captured.err == ""
    # File still present (truncate keeps the file, empties content).
    assert log.exists()
    assert log.read_text(encoding='utf-8') == ''


def test_observability_reset_missing_file_is_success(tmp_path, monkeypatch) -> None:
    # truncate() returns True when the file does not exist (nothing to clear).
    log = tmp_path / 'never-written.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(log))

    from daecore.cli.retrieval_commands import cmd_observability_reset

    rc = cmd_observability_reset(argparse.Namespace())
    assert rc == 0


def test_observability_reset_returns_nonzero_on_truncate_failure(
    monkeypatch, capsys,
) -> None:
    # cmd_observability_reset imports truncate from the query_log module inside
    # the function body, so patching the source binding is picked up at call.
    import daecore.cli.retrieval_commands as retrieval
    import daecore.observability.query_log as ql

    monkeypatch.setattr(ql, 'truncate', lambda: False)

    rc = retrieval.cmd_observability_reset(argparse.Namespace())
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "query log could not be cleared" in captured.err
    assert "fix: daecore doctor" in captured.err


def test_observability_reset_dispatch_wired() -> None:
    # The subparser <-> handler contract: `report observability reset` parses
    # and the report group routes to cmd_observability_reset.
    from daecore.cli.parser import _build_command_handlers, build_parser

    parser = build_parser()
    ns = parser.parse_args(['report', 'observability', 'reset'])
    assert ns.cmd == 'report'
    assert ns.report_cmd == 'observability'
    assert ns.observability_cmd == 'reset'
    assert 'report' in _build_command_handlers()
