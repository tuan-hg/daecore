"""`daecore reports telemetry` — the unified query-log tuning verb.

Three mutually exclusive modes: `--oci` (coordinate-ranking counterfactuals),
`--routing` (composer-vs-facet adoption), `--reset` (clear the query log via
query_log.truncate()). Reset behavior is exercised against an ISOLATED
query-log path (DAECORE_QUERY_LOG_PATH), never the live ~/.daecore store.
"""
from __future__ import annotations

import argparse

import pytest

from daecore.cli import exit_codes
from daecore.cli.retrieval_commands import reports


def test_telemetry_reset_truncates_isolated_log(
    tmp_path, monkeypatch, capsys,
) -> None:
    log = tmp_path / 'queries.jsonl'
    log.write_text('{"tool":"recall_constraints"}\n{"tool":"brief"}\n', encoding='utf-8')
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(log))

    rc = reports.cmd_telemetry_report(argparse.Namespace(reset=True))
    assert rc == 0
    captured = capsys.readouterr()
    assert "query log cleared" in captured.out
    assert captured.err == ""
    # File still present (truncate keeps the file, empties content).
    assert log.exists()
    assert log.read_text(encoding='utf-8') == ''


def test_telemetry_reset_missing_file_is_success(tmp_path, monkeypatch) -> None:
    # truncate() returns True when the file does not exist (nothing to clear).
    log = tmp_path / 'never-written.jsonl'
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(log))

    rc = reports.cmd_telemetry_report(argparse.Namespace(reset=True))
    assert rc == 0


def test_telemetry_reset_returns_nonzero_on_truncate_failure(
    monkeypatch, capsys,
) -> None:
    # The reset leg imports truncate from the query-log owner at call time.
    import daecore.observability.query_log as ql

    monkeypatch.setattr(ql, 'truncate', lambda: False)

    rc = reports.cmd_telemetry_report(argparse.Namespace(reset=True))
    assert rc == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "query log could not be cleared" in captured.err
    assert "fix: daecore doctor" in captured.err


def test_telemetry_dispatch_wired() -> None:
    # The subparser <-> handler contract: `reports telemetry --reset` parses,
    # the reports group routes by reports_func, and exactly one mode is required.
    from daecore.cli.parser import _build_command_handlers, build_parser

    parser = build_parser()
    ns = parser.parse_args(['reports', 'telemetry', '--reset'])
    assert ns.cmd == 'reports'
    assert ns.reports_cmd == 'telemetry'
    assert ns.reset is True
    assert 'reports' in _build_command_handlers()

    with pytest.raises(SystemExit):
        build_parser().parse_args(['reports', 'telemetry'])  # a mode is required
    with pytest.raises(SystemExit):
        build_parser().parse_args(['reports', 'telemetry', '--oci', '--reset'])


@pytest.mark.parametrize(
    ('namespace', 'expected_flags'),
    [
        (dict(oci=False, routing=False, reset=True, days=7, tool=None), ['--days']),
        (dict(oci=False, routing=False, reset=True, days=None, tool='brief'), ['--tool']),
        (dict(oci=False, routing=False, reset=True, days=7, tool='brief'),
         ['--days', '--tool']),
        (dict(oci=False, routing=True, reset=False, days=None, tool='brief'), ['--tool']),
    ],
    ids=['reset+days', 'reset+tool', 'reset+both', 'routing+tool'],
)
def test_window_flags_outside_their_mode_refuse(
    monkeypatch, capsys, namespace, expected_flags,
) -> None:
    """One moded verb puts every flag on every mode's line; an inapplicable
    flag must say so rather than being silently dropped — an operator who
    typed `--reset --days 7` would otherwise believe the purge was bounded."""
    def _unexpected(*_args, **_kwargs):
        pytest.fail('telemetry work ran despite an inapplicable flag')

    monkeypatch.setattr('daecore.observability.query_log.read_entries', _unexpected)
    monkeypatch.setattr('daecore.observability.query_log.truncate', _unexpected)

    rc = reports.cmd_telemetry_report(argparse.Namespace(**namespace))

    assert rc == exit_codes.USAGE
    err = capsys.readouterr().err
    for flag in expected_flags:
        assert flag in err
    # The explanation must describe the mode that was actually refused. A
    # shared "not the reset" detail contradicts its own headline when the
    # refused mode is --routing, which IS a query-log view.
    if namespace['routing']:
        assert 'reset' not in err.replace('--routing', '')
        assert 'all tools' in err
    else:
        assert 'clears the whole log' in err


def test_retired_observability_group_is_not_parseable() -> None:
    from daecore.cli.parser import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(['reports', 'observability', 'reset'])


def test_include_archive_parses_and_reaches_the_reader(monkeypatch) -> None:
    """Views default to the live window; `--include-archive` threads through
    to the query-log reader so decrypted history joins the report."""
    from daecore.cli.parser import build_parser

    ns = build_parser().parse_args(
        ['reports', 'telemetry', '--routing', '--include-archive'],
    )
    assert ns.include_archive is True

    seen: dict = {}

    def _capture(**kwargs):
        seen.update(kwargs)
        return [], 0

    monkeypatch.setattr('daecore.observability.query_log.read_entries', _capture)
    rc = reports.cmd_telemetry_report(argparse.Namespace(
        oci=False, routing=True, reset=False,
        days=None, tool=None, include_archive=True,
    ))
    assert rc == exit_codes.OK
    assert seen.get('include_archive') is True

    seen.clear()
    rc = reports.cmd_telemetry_report(argparse.Namespace(
        oci=False, routing=True, reset=False,
        days=None, tool=None, include_archive=False,
    ))
    assert rc == exit_codes.OK
    assert seen.get('include_archive') is False


def test_include_archive_is_refused_for_reset(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        'daecore.observability.query_log.truncate',
        lambda: pytest.fail('reset ran despite an inapplicable flag'),
    )

    rc = reports.cmd_telemetry_report(argparse.Namespace(
        oci=False, routing=False, reset=True,
        days=None, tool=None, include_archive=True,
    ))

    assert rc == exit_codes.USAGE
    assert '--include-archive' in capsys.readouterr().err
