"""The agent sessions connected now and the tool calls Daecore recorded."""
from __future__ import annotations

from daecore import term
from daecore.cli.commands.status.resources import total_row


def agent_rows(snapshot, dot, *, verbose=False):
    """Live sessions, the latest tool call and the last day's calls; -v adds recall speed."""
    from daecore.operations.registry import MCP_ENTRYPOINT_OPERATION_TYPES

    daemon, usage = snapshot.daemon, snapshot.tool_usage
    attachments = (daemon.attachments or {}).get('attachments')
    if isinstance(attachments, dict):
        connected = int(attachments.get('conversation') or 0)
        sessions = f"{connected:,} connected now" if connected else 'none connected now'
    else:
        sessions = 'none while Daecore is stopped' if daemon.state == 'stopped' else 'unavailable'
    rows = [('Sessions', sessions)]
    if usage.get('state') != 'available':
        rows.append(('Tool calls', 'not yet recorded' if usage.get('state') == 'not_started' else 'unavailable'))
        return rows
    recent = usage['recent']
    last = recent.get('last_call')
    rows.append(('Last call', f"{term.format_ago(usage['observed_at'] - last['at'])} {dot} {last['tool']}"
                 if last else 'none recorded'))
    calls = (f"{term.count(recent['calls'], 'recorded MCP call')} {dot} "
             f"{recent['tools']:,} of {term.count(len(MCP_ENTRYPOINT_OPERATION_TYPES), 'tool')}"
             if recent['calls'] else 'no recorded MCP calls')
    rows.append(('Last 24 hours', calls + ('' if recent['complete_window'] else ' (partial coverage)')))
    recall = recent.get('recall_ms')
    if verbose and recall:
        rows.append(('Recall speed', f"median {term.format_duration_ms_with_seconds(recall['median'])} {dot} slowest "
                                     f"{term.format_duration_ms_with_seconds(recall['slowest'])} {dot} "
                                     f"{term.count(recall['calls'], 'recall')}"))
    return rows


def render_tool_errors(usage, dot, *, verbose, stream):
    """The last day's failed agent calls, when there were any."""
    recent = usage.get('recent', {}) if usage.get('state') == 'available' else {}
    if not recent.get('errors'):
        return
    term.step('warn', 'Agent tool errors in the last 24 hours', detail=term.count(recent['errors'], 'failed call'),
              stream=stream)
    for failure in recent['error_groups']:
        # The tool's error code is an exact token: -v and --json carry it.
        reason = f": {failure['code'] or 'no error code recorded'}" if verbose else ''
        term.paragraph(f"{failure['tool']}{reason} {dot} {term.count(failure['calls'], 'call')}", indent=4, stream=stream)
    if recent['errors_omitted']:
        term.paragraph(f"{term.count(recent['errors_omitted'], 'more failed call')} (details omitted)", indent=4,
                       stream=stream)


def _busiest_first(rows):
    """Usage rows by call count, highest first; equal counts by name."""
    return sorted(rows, key=lambda row: (-row['calls'], row['name']))


def render_tool_use(usage, dot, stream) -> None:
    """Every recorded call since counting began, by tool and by agent app."""
    if usage.get('state') != 'available':
        term.step('info', 'Tool use unavailable', detail=usage.get('detail'), stream=stream)
        return
    from daecore.cli.client_names import client_label, explain_same_app

    lifetime = usage['all_time']
    outcomes = {row['name']: row['calls'] for row in lifetime['by_outcome']}
    total = f"{term.count(lifetime['calls'], 'call')} since {term.format_when(usage['started_at'])}"
    if outcomes.get('error'):
        total += f" {dot} {term.count(outcomes['error'], 'error')}"
    if outcomes.get('refused'):
        total += f" {dot} {outcomes['refused']:,} refused"
    term.panel(f'MCP tool use {dot} all time', [total_row(total), *[
        (row['name'], f"{term.count(row['calls'], 'call')} {dot} "
                      f"{term.format_duration_ms_with_seconds(row['duration_ms'] / row['calls'])} avg.")
        for row in _busiest_first(lifetime['by_tool'])]], stream=stream)
    term.panel('Agent apps', [(client_label(row['name']), term.count(row['calls'], 'call'))
                              for row in _busiest_first(lifetime['by_agent'])], stream=stream)
    explain_same_app((row['name'] for row in lifetime['by_agent']), stream=stream)
    # JSON keeps the full coverage statement; the screen keeps what changes a reading.
    term.step('info', 'Recorded MCP calls only', detail='times exclude network delivery', stream=stream)
