"""A small durable record of CLI command outcomes, for status and its live view."""
from __future__ import annotations

import json

COMMAND_HISTORY_FILENAME = 'command-history.jsonl'
RUNTIME_VERIFIED_FILENAME = 'runtime-verified.json'
RECENT_OPERATIONS = 5
# Two bounded files keep months of command outcomes; the daemon log, which
# grows by about half a megabyte an hour, could not prove the last update.
_HISTORY_MAX_BYTES = 128 * 1024
_TERMINAL = {'operation.completed', 'operation.failed'}
_OUTCOMES = {0: 'succeeded', 3: 'needs_attention', 4: 'partial', 130: 'interrupted'}


def record_command_event(home, record: dict) -> None:
    """Keep one CLI command lifecycle event, written under the daemon log's own
    write admission, in the small record status reads."""
    from daecore.observability.rotate import append_with_rotation

    if record.get('kind') not in {'operation.started', *_TERMINAL}:
        return
    event = {key: record[key] for key in (
        'kind', 'timestamp', 'operation_type', 'operation_correlation_id',
        'exit_code', 'owner_pid', 'owner_start_identity', 'models_only') if key in record}
    append_with_rotation(home / COMMAND_HISTORY_FILENAME, json.dumps(event, sort_keys=True) + '\n',
                         max_bytes=_HISTORY_MAX_BYTES, max_rolls=1)
    if (event.get('operation_type') in _RUNTIME_SETTLING and _verified(event)
            and isinstance(event.get('timestamp'), str)):
        from daecore._atomic_file import publish_bytes

        # The diagnostic logs can both rotate while the failed update's receipt is still retained.
        publish_bytes(home / RUNTIME_VERIFIED_FILENAME, json.dumps(event['timestamp']).encode('ascii'))


def _outcome(event: dict) -> str:
    code = event.get('exit_code')
    return _OUTCOMES.get(code, 'failed') if type(code) is int else 'unknown'


def _verified(event: dict) -> bool:
    """A successful model repair alone says nothing about the serving runtime."""
    return (event['kind'] == 'operation.completed' and _outcome(event) == 'succeeded'
            and event.get('models_only', False) is False)


def read_operation_status() -> dict:
    """The recent commands and the last outcome of each command type.

    Only a terminal event carrying the command's actual exit code proves its
    result; a start whose owner has gone, or a lost line, stays unknown.
    """
    from daecore.lifecycle_gate import process_start_identity, read_lifecycle_decision
    from daecore.observability.rotate import decode_line
    from daecore.paths import home

    path = home() / COMMAND_HISTORY_FILENAME
    latest: dict[str, dict] = {}
    last: dict[str, dict] = {}
    gaps = False
    for candidate in (path.with_name(f'{path.name}.1'), path):
        try:
            data = candidate.read_bytes()
        except FileNotFoundError:
            continue
        except OSError:
            gaps = True
            continue
        for line in data.splitlines(keepends=True):
            try:
                event = decode_line(line)
            except ValueError:
                gaps = True
                continue
            correlation = event.get('operation_correlation_id') if isinstance(event, dict) else None
            operation = event.get('operation_type') if isinstance(event, dict) else None
            kind = event.get('kind') if isinstance(event, dict) else None
            if (not line.endswith(b'\n') or not isinstance(correlation, str) or not correlation
                    or not isinstance(operation, str) or not operation
                    or not isinstance(kind, str) or kind not in {'operation.started', *_TERMINAL}):
                gaps = True
                continue
            if 'exit_code' in event and type(event['exit_code']) is not int:
                gaps = True
            prior = latest.get(correlation)
            if prior is not None and prior['operation_type'] != operation:
                gaps = True
                continue
            latest.pop(correlation, None)
            latest[correlation] = event
            if event['kind'] in _TERMINAL:
                outcome = _outcome(event)
                # When the command last succeeded, which a later failure of it does not undo.
                succeeded = (event.get('timestamp') if outcome == 'succeeded'
                             else (last.get(operation) or {}).get('succeeded_at'))
                last[operation] = {'outcome': outcome, 'recorded_at': event.get('timestamp'), 'succeeded_at': succeeded}
    recent = []
    for correlation, event in list(latest.items())[-RECENT_OPERATIONS:]:
        terminal = event['kind'] in _TERMINAL
        outcome = _outcome(event) if terminal else 'unknown'
        if not terminal:
            pid, identity = event.get('owner_pid'), event.get('owner_start_identity')
            if type(pid) is int and isinstance(identity, str) and process_start_identity(pid) == identity:
                outcome = 'running'
        code = event.get('exit_code')
        recent.append({'correlation_id': correlation, 'operation': event['operation_type'],
                       'evidence': 'command', 'outcome': outcome,
                       'exit_code': code if terminal and type(code) is int else None,
                       'recorded_at': event.get('timestamp')})
    try:
        lifecycle = read_lifecycle_decision()
    except OSError:
        return {'recent': recent, 'last': last, 'gaps': True, 'coverage': 'command_history',
                'active': {'operation': None, 'correlation_id': None, 'verified': False}}
    return {'recent': recent, 'last': last, 'gaps': gaps, 'coverage': 'command_history',
            'active': {'operation': lifecycle.operation, 'correlation_id': lifecycle.correlation_id,
                       'verified': bool(lifecycle.operation and lifecycle.correlation_id)}
            if lifecycle.active else None}


# Commands whose success proves the runtime that serves: a full setup, an accelerator switch and an update.
_RUNTIME_SETTLING = ('daecore.cli.install', 'daecore.cli.setup.accelerator', 'daecore.cli.update')


def runtime_settled_at(operations: dict) -> float | None:
    """When a full setup, an accelerator switch or an update last succeeded, in epoch seconds, or None.

    An update that did not commit before that success is settled: the command checked the runtime
    that serves now. Other commands' successes say nothing about the runtime and settle nothing.
    """
    from daecore.paths import home
    from daecore.private_files import read_control_bytes
    from daecore.time_utils import parse_time

    last = operations.get('last') or {}
    # The public command history counts successful model-only updates, including old
    # events that never recorded the distinction. Only the separate record proves
    # that a successful update checked the serving software.
    timestamps = [(last.get(operation) or {}).get('succeeded_at')
                  for operation in _RUNTIME_SETTLING if operation != 'daecore.cli.update']
    try:
        timestamps.append(json.loads(read_control_bytes(home() / RUNTIME_VERIFIED_FILENAME, max_bytes=128)))
    except (OSError, ValueError):
        pass  # The bounded history can still prove a recent success.
    return max((instant.timestamp() for stamp in timestamps if (instant := parse_time(stamp))), default=None)
