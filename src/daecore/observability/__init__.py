"""Daecore observability — query log and event log.

Facade re-exporting the public surface so callers can write::

    from daecore.observability import append_recall, read_entries
    from daecore.observability import append_with_rotation

Individual modules remain importable directly when a caller wants the
narrower surface (e.g. ``from daecore.observability.query_log import
summarize_retrieval_activity``).
"""
from daecore.observability.query_log import (
    ACTIVITY_WINDOW_DAYS,
    append_recall,
    is_enabled,
    log_path,
    read_entries,
    reindex_log_path,
    truncate,
)
from daecore.observability.rotate import append_with_rotation
from daecore.observability.semconv import (
    SEMCONV_VERSION,
    is_known_event,
    known_event_names,
    validate_event_record,
    verify_event_logs,
)

__all__ = [
    'ACTIVITY_WINDOW_DAYS',
    'SEMCONV_VERSION',
    'append_recall',
    'append_with_rotation',
    'is_enabled',
    'log_path',
    'read_entries',
    'reindex_log_path',
    'truncate',
    'is_known_event',
    'known_event_names',
    'validate_event_record',
    'verify_event_logs',
]
