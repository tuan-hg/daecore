"""Channel status and sealed writer readback for query-log tests."""

from __future__ import annotations

import json


def read_query_entries():
    """Read back valid writer output from its real sealed rotation ring."""
    from daecore.observability.query_log import log_path
    from daecore.observability.rotate import read_rotated_lines
    from daecore.observability.telemetry_seal import open_line, telemetry_key

    key = telemetry_key()
    entries = [json.loads(open_line(line, key)) for _, _, line in read_rotated_lines(log_path()) if line.strip()]
    entries.sort(key=lambda entry: str(entry.get('ts') or ''), reverse=True)
    return entries, len(entries)


def channel_status(*, corpus: int = 0, memory: int = 0) -> dict:
    """Both channels attempted and healthy, with these delivered row counts."""
    return {
        name: {'attempted': True, 'delivered_rows': rows, 'computed_only_rows': 0, 'degraded': False}
        for name, rows in (('corpus', corpus), ('memory', memory))
    }
