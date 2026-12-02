"""Serial status observations, with no work ownership or background poller."""
from __future__ import annotations

import time
from dataclasses import replace

from daecore.observability.operation_status import RECENT_OPERATIONS
from daecore.status.inventory import InventoryReader
from daecore.status.snapshot import build_status_snapshot
from daecore.time_utils import utc_now

WATCH_INTERVAL_SECONDS = 1.0


def observations(*, recent_returns=False):
    reader = InventoryReader(recent_returns=recent_returns)
    previous_operations = {}
    try:
        while True:
            try:
                now = utc_now()
                snapshot = build_status_snapshot(inventory=reader.sample(now=now), now=now)
                previous_operations = merge_operations(previous_operations, snapshot.operations)
                yield replace(snapshot, operations=previous_operations)
            except Exception as exc:  # noqa: BLE001 - a transient failure does not end observation
                yield exc
            time.sleep(WATCH_INTERVAL_SECONDS)
    finally:
        reader.close()


def merge_operations(previous, current):
    """Keep an observed running identity when its terminal evidence is lost.

    Lifecycle leases and command traces use different identities. A lease
    observation never borrows a command's result by name, PID or proximity.
    """
    def key(row):
        return row['evidence'], row['correlation_id']

    rows = {key(row): row for row in previous.get('recent', ())}
    incoming = {key(row): row for row in current.get('recent', ())}
    active = current.get('active')
    active_key = ('maintenance', active['correlation_id']) if active and active.get('verified') else None
    gaps = bool(current.get('gaps'))
    for identity, row in tuple(rows.items()):
        if identity not in incoming and identity != active_key and row['outcome'] in {'running', 'unknown'}:
            rows[identity] = {**row, 'outcome': 'unknown', 'exit_code': None}
            gaps = True
    for identity, row in incoming.items():
        rows.pop(identity, None)
        rows[identity] = row
    if active_key is not None:
        rows.pop(active_key, None)
        rows[active_key] = {'evidence': 'maintenance', 'correlation_id': active['correlation_id'],
                            'operation': active['operation'], 'outcome': 'running',
                            'exit_code': None, 'recorded_at': None}
    # A bounded observation window, not an accumulating operation journal.
    return {**current, 'recent': list(rows.values())[-RECENT_OPERATIONS:], 'gaps': gaps}


def comparison_value(value):
    """Aging an unchanged observation, or memory use that moves on every reading,
    must not create a new piped event."""
    if isinstance(value, dict):
        return {key: comparison_value(item) for key, item in value.items()
                if key not in {'observed_at', 'generated_at', 'age_seconds', 'oldest_pending_seconds',
                               'oldest_deferred_age_seconds', 'uptime_sec', 'process_memory'}}
    if isinstance(value, list | tuple):
        return [comparison_value(item) for item in value]
    return value
