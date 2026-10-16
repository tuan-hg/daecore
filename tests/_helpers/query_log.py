"""Channel status for query-log writes made by tests."""

from __future__ import annotations


def channel_status(*, corpus: int = 0, memory: int = 0) -> dict:
    """Both channels attempted and healthy, with these delivered row counts."""
    return {
        name: {'attempted': True, 'delivered_rows': rows, 'computed_only_rows': 0, 'degraded': False}
        for name, rows in (('corpus', corpus), ('memory', memory))
    }
