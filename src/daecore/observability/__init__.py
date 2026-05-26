"""Daecore observability — query log + event log + eval-candidate mining.

Facade re-exporting the public surface so callers can write::

    from daecore.observability import append_recall, read_entries
    from daecore.observability import maybe_append_eval_candidate
    from daecore.observability import append_with_rotation

Individual modules remain importable directly when a caller wants the
narrower surface (e.g. ``from daecore.observability.query_log import
prune_stale``).
"""
from daecore.observability.eval_candidates import (
    EVAL_CANDIDATE_SCHEMA_VERSION,
    eval_candidate_path,
    eval_candidates_enabled,
    maybe_append_eval_candidate,
    read_eval_candidates,
)
from daecore.observability.query_log import (
    RETENTION_DAYS,
    append_recall,
    is_enabled,
    log_path,
    prune_stale,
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
    'EVAL_CANDIDATE_SCHEMA_VERSION',
    'RETENTION_DAYS',
    'SEMCONV_VERSION',
    'append_recall',
    'append_with_rotation',
    'eval_candidate_path',
    'eval_candidates_enabled',
    'is_enabled',
    'log_path',
    'maybe_append_eval_candidate',
    'prune_stale',
    'read_entries',
    'read_eval_candidates',
    'reindex_log_path',
    'truncate',
    'is_known_event',
    'known_event_names',
    'validate_event_record',
    'verify_event_logs',
]
