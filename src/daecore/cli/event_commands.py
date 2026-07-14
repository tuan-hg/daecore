"""CLI commands for observability event validation."""
from __future__ import annotations

from pathlib import Path

from daecore.cli import data, exit_codes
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
        data.emit_json(report.to_dict())
    else:
        data.emit(_render_report(report))
    return exit_codes.OK if report.ok else exit_codes.FAILED


def _render_report(report: EventVerificationReport) -> str:
    lines = [
        '# Event verification',
        '',
        f'- status: {"healthy" if report.ok else "attention required"}',
        f'- home: {report.home}',
        f'- files checked: {report.files_checked}',
        f'- records checked: {report.records_checked}',
        f'- issues: {len(report.issues)}',
    ]
    if report.ok:
        return '\n'.join(lines)
    lines.extend(('', '## Issues', ''))
    for issue in report.issues:
        location = issue.file or issue.log_name
        if issue.line is not None:
            location = f'{location}:{issue.line}'
        event = f' [{issue.event_name}]' if issue.event_name else ''
        lines.append(f'- {location}{event} {issue.code}: {issue.message}')
    return '\n'.join(lines)


__all__ = ['cmd_verify_events']
