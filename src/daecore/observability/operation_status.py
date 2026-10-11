"""Bounded, content-free operation observations for status and its live view."""
from __future__ import annotations

import json

TAIL_BYTES = 64 * 1024
RECENT_OPERATIONS = 5


def read_operation_status() -> dict:
    """Read at most 256 KiB across the four existing event-log segments.

    This is a recent window, never a complete operation history. Only a
    terminal event carrying the CLI's actual exit code proves its result.
    Older completion traces, lost tails and vanished owners remain unknown.
    """
    from daecore.lifecycle_gate import process_start_identity, read_lifecycle_decision
    from daecore.observability.event_log import DAEMON_EVENTS_FILENAME
    from daecore.paths import home

    path = home() / DAEMON_EVENTS_FILENAME
    latest = {}
    gaps = False
    for candidate in (*[path.with_name(f'{path.name}.{n}') for n in (3, 2, 1)], path):
        try:
            with candidate.open('rb') as handle:
                size = handle.seek(0, 2)
                handle.seek(max(0, size - TAIL_BYTES))
                block = handle.read(TAIL_BYTES)
            if size > TAIL_BYTES:
                block = block.partition(b'\n')[2]
            lines = block.splitlines(keepends=True)
            for line in lines:
                if not line.endswith(b'\n'):
                    gaps = True
                    continue
                try:
                    event = json.loads(line)
                except (ValueError, RecursionError):
                    gaps = True
                    continue
                if not isinstance(event, dict) or event.get('operation_initiator') != 'cli':
                    continue
                correlation = event.get('operation_correlation_id')
                operation = event.get('operation_type')
                kind = event.get('kind')
                if not isinstance(kind, str):
                    gaps = True
                    continue
                if kind not in {'operation.started', 'operation.completed', 'operation.failed'}:
                    continue
                if (not isinstance(correlation, str) or not correlation
                        or not isinstance(operation, str) or not operation):
                    gaps = True
                    continue
                prior = latest.get(correlation)
                if prior is not None and prior['operation_type'] != operation:
                    gaps = True
                    continue
                latest.pop(correlation, None)
                latest[correlation] = event
        except FileNotFoundError:
            continue
        except OSError:
            gaps = True
    recent = []
    for correlation, event in list(latest.items())[-RECENT_OPERATIONS:]:
        code = event.get('exit_code')
        terminal = event['kind'] in {'operation.completed', 'operation.failed'}
        if 'exit_code' in event and type(code) is not int:
            gaps = True
        outcome = 'unknown'
        if terminal and type(code) is int:
            outcome = {0: 'succeeded', 3: 'needs_attention', 4: 'partial', 130: 'interrupted'}.get(code, 'failed')
        elif event['kind'] == 'operation.started':
            pid, identity = event.get('owner_pid'), event.get('owner_start_identity')
            if type(pid) is int and isinstance(identity, str) and process_start_identity(pid) == identity:
                outcome = 'running'
        recent.append({'correlation_id': correlation, 'operation': event['operation_type'],
                       'evidence': 'command',
                       'outcome': outcome, 'exit_code': code if terminal and type(code) is int else None,
                       'recorded_at': event.get('timestamp')})
    try:
        lifecycle = read_lifecycle_decision()
    except OSError:
        return {'recent': recent, 'gaps': True, 'coverage': 'recent_window',
                'active': {'operation': None, 'correlation_id': None, 'verified': False}}
    return {'recent': recent, 'gaps': gaps, 'coverage': 'recent_window',
            'active': {'operation': lifecycle.operation, 'correlation_id': lifecycle.correlation_id,
                       'verified': bool(lifecycle.operation and lifecycle.correlation_id)}
            if lifecycle.active else None}
