from __future__ import annotations

import argparse

from daecore.cli import exit_codes
from daecore.cli.retrieval_commands import reports


def test_include_archive_reports_integrity_failure_without_a_traceback(
    monkeypatch, capsys,
) -> None:
    from daecore.observability.telemetry_seal import TelemetrySealError

    def _unreadable(**_kwargs):
        raise TelemetrySealError('segment deadbeef could not be opened')

    monkeypatch.setattr('daecore.observability.query_log.read_entries', _unreadable)

    rc = reports.cmd_telemetry_report(argparse.Namespace(
        oci=False,
        routing=True,
        reset=False,
        days=None,
        tool=None,
        include_archive=True,
    ))

    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert captured.out == ''
    assert 'telemetry archive could not be read' in captured.err
    assert 'segment deadbeef could not be opened' in captured.err
