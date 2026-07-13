"""CLI commands for observability event validation."""
from __future__ import annotations

import json
from pathlib import Path

from daecore.cli import exit_codes
from daecore.observability.semconv import EventVerificationReport, verify_event_logs


def cmd_verify_events(args) -> int:
    """Lint Daecore event logs against the semantic-convention registry."""
    if args.home:
        root = Path(args.home).expanduser()
    else:
        from daecore.paths import home
        root = home()
    report = verify_event_logs(root)
    if args.format == 'json':
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(_render_report(report))
    return exit_codes.OK if report.ok else exit_codes.FAILED


def _render_report(report: EventVerificationReport) -> str:
    if report.ok:
        return (
            'Event semantics OK: '
            f'checked {report.records_checked} record(s) across '
            f'{report.files_checked} file(s) under {report.home}.'
        )
    lines = [
        'Event semantics failed:',
        f'- home: {report.home}',
        f'- files checked: {report.files_checked}',
        f'- records checked: {report.records_checked}',
        f'- issues: {len(report.issues)}',
        '',
    ]
    for issue in report.issues:
        location = issue.file or issue.log_name
        if issue.line is not None:
            location = f'{location}:{issue.line}'
        event = f' [{issue.event_name}]' if issue.event_name else ''
        lines.append(f'{location}{event} {issue.code}: {issue.message}')
    return '\n'.join(lines)


__all__ = ['cmd_verify_events']
