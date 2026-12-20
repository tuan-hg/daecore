"""Registered fields and event names for the retained logs."""
from __future__ import annotations

from pathlib import Path

from .contracts import (
    BOOL,
    DICT,
    INT,
    LIST,
    NULLABLE_STR,
    NUMBER,
    STR,
    EventSchema,
    FieldSpec,
    LogSchema,
)

# Only this version distinguishes delivered rows from computed candidates.
QUERY_RESULT_SCHEMA_VERSION = 2


def _schema(
    required: dict[str, FieldSpec] | None = None,
    optional: dict[str, FieldSpec] | None = None,
    *,
    closed: bool = False,
) -> EventSchema:
    return EventSchema(required=dict(required or {}), optional=dict(optional or {}), closed=closed)


_GENERIC_EVENT_BASE = {
    'timestamp': STR,
    'kind': STR,
    'level': STR,
}

_GENERIC_EVENT_OPTIONAL = {
    'correlation_id': STR,
    'causality_parent_event_id': STR,
}

_COUNT_FIELDS = {
    'inserted': INT,
    'deleted': INT,
    'unchanged': INT,
    'chunk_count': INT,
}

# Audit argument names only. Earlier runtimes wrote a subset of these fields.
_TOOL_CALL_AUDIT = {
    'call_stages': DICT,
    'tool': STR,
    'requester': STR,
    'client_id': STR,
    'outcome': STR,
    'code': STR,
    'duration_ms': NUMBER,
    'response_bytes': INT,
    'records_read': INT,
    'arguments': LIST,
    'rejected_arguments': LIST,
    'query_keys': LIST,
    'filter_keys': LIST,
    # Retained rows from before rotation can still include the retired time filter.
    'as_of': BOOL,
    # annotate_memory and correct_memory: the operation the call named, or `invalid`.
    'operation': STR,
}

_MCP_EVENTS = {
    'read_audit': _schema(optional={
        **_TOOL_CALL_AUDIT,
        # Ranking health must remain observable without opening the sealed query log.
        'scores': LIST,
        'scope': DICT,
        'selection': STR,
        'qualified': INT,
        'left_out': INT,
        'stages': DICT,
        'query_forms': INT,
        'degraded': BOOL,
        'degradation_reason': NULLABLE_STR,
    }, closed=True),
    'write_audit': _schema(optional={
        **_TOOL_CALL_AUDIT,
        # Where the write's model came from: `host_reported` (sent by the host
        # with the call), `caller_declared`, or `unknown`.
        'attribution_source': STR,
    }, closed=True),
    'rate_limited': _schema(optional={
        'tool': STR,
        'client_id': STR,
        'limit_per_min': INT,
        'retry_after_ms': INT,
        'current_count': INT,
    }),
    # Whether a recall reply's delivery records were written; the records say
    # which results counted.
    'recall_return': _schema({'outcome': STR}),
    'mcp_connection_opened': _schema({
        'connection_id': STR,
        'url': STR,
        'launcher_pid': INT,
    }),
    'mcp_connection_closed': _schema({
        'connection_id': STR,
        'reason': STR,
    }, {
        'duration_ms': NUMBER,
    }),
    'mcp_connection_failed': _schema({
        'connection_id': STR,
        'reason': STR,
        'error': STR,
    }, {
        'duration_ms': NUMBER,
    }),
    'mcp_continuity.detached': _schema(optional={
        'correlation_id': STR,
    }),
    'mcp_continuity.outage': _schema({
        'correlation_id': STR,
        'reason': STR,
    }),
    'mcp_continuity.planned': _schema({
        'correlation_id': STR,
        'maintenance_correlation_id': STR,
        'reason': STR,
    }),
    'mcp_continuity.recovered': _schema({
        'correlation_id': STR,
    }),
    'mcp_tool_timed_out': _schema({
        'tool': STR,
        'client_id': STR,
        'timeout_sec': NUMBER,
        'duration_ms': NUMBER,
        'active_timed_workers': INT,
    }, {
        'hard_exit_after_sec': NUMBER,
        'stuck_at': STR,
    }),
    'mcp_tool_timeout_hard_exit': _schema({
        'tool': STR,
        'client_id': STR,
        'hard_exit_after_sec': NUMBER,
        'exit_code': INT,
    }),
    'mcp_tool_config_error': _schema({
        'tool': STR,
        'client_id': STR,
        'error_type': STR,
        'detail': STR,
    }),
    # Retained rows need this retired schema until rotation or conversion.
    'mcp_tool_busy': _schema({
        'tool': STR,
        'client_id': STR,
        'active_timed_workers': INT,
    }),
    'mcp_tool_late_finished': _schema({
        'tool': STR,
        'client_id': STR,
        'duration_ms': NUMBER,
    }),
}

_DAEMON_EVENTS = {
    'retrieval.runtime': _schema({'route': STR, 'outcome': STR}, {
        'timeout_sec': NUMBER, 'duration_ms': NUMBER, 'active_timed_workers': INT,
        'hard_exit_after_sec': NUMBER, 'exit_code': INT, 'stuck_at': STR,
    }, closed=True),
    'update.phase_duration': _schema({
        'phase': STR,
        'duration_ms': NUMBER,
    }, {
        'update_id': STR,
    }),
    'update.step_duration': _schema({
        'step': STR,
        'duration_ms': NUMBER,
        'update_id': STR,
    }),
    # A source update's compiled-core outcome: cached or build_required.
    'update.core_reuse': _schema({
        'disposition': STR,
    }, closed=True),
    'update.build_component': _schema({
        'component': STR,
        'duration_ms': NUMBER,
    }, closed=True),
    'update.installed': _schema({
        'target_version': STR,
        'target_dir': STR,
    }, {
        'prior_dir': NULLABLE_STR,
    }),
    'update.rollback': _schema({
        'target_version': NULLABLE_STR,
        'target_dir': STR,
    }, {
        'prior_dir': NULLABLE_STR,
    }),
    'reconcile.drift_detected': _schema({
        'source': STR,
        'drifted_rules': LIST,
    }, {
        'seed_newer_version': NULLABLE_STR,
    }),
    'reconcile.deferred': _schema({
        'reason': STR,
        'rules': LIST,
    }),
    'reconcile.snapshot_write_failed': _schema({
        'source': STR,
        'drifted_rules': LIST,
    }, {
        'seed_newer_version': NULLABLE_STR,
    }),
    # Earlier runtimes recorded incomplete workspaces in a separate event.
    'code_references.workspace_unjudged': _schema({
        'workspace_id': STR,
        'reason': STR,
    }, {'detail': STR}),
    # Doctor checks nested counts and still accepts the earlier unaccounted count.
    'code_references.round_checked': _schema({
        'workspaces': DICT,
        'unchecked': DICT,
    }, {'unaccounted': INT, 'stuck_unstable': DICT}),
    # An interrupted check may still have evidence of missing or unexpected names.
    'code_references.round_unfinished': _schema({'reason': STR}, {
        'detail': STR, 'unchecked': DICT, 'missing': INT, 'unexpected': INT}),
    'operation.started': _schema({
        'operation_type': STR,
        'operation_correlation_id': STR,
        'operation_initiator': STR,
        'operation_posture': STR,
    }, {'owner_pid': INT, 'owner_start_identity': NULLABLE_STR}),
    'operation.completed': _schema({
        'operation_type': STR,
        'operation_correlation_id': STR,
        'operation_initiator': STR,
        'operation_posture': STR,
        'duration_ms': NUMBER,
        'outcome': STR,
    }, {'exit_code': INT, 'models_only': BOOL}),
    'operation.failed': _schema({
        'operation_type': STR,
        'operation_correlation_id': STR,
        'operation_initiator': STR,
        'operation_posture': STR,
        'duration_ms': NUMBER,
        'error_type': STR,
    }, {'exit_code': INT}),
    'operation.refused': _schema({
        'operation_type': STR,
        'operation_initiator': STR,
        'operation_posture': STR,
        'refusal_code': STR,
        'retryable': BOOL,
    }, {
        'blocked_by': STR,
    }),
    # Only content-free observations of startup belong here.
    'lifecycle.demand_started': _schema({
        'pid': INT,
        'version': STR,
        'runtime_fingerprint': STR,
        'keep_running': BOOL,
        'published': BOOL,
    }),
    'lifecycle.final_detach': _schema({
        'pid': INT,
        'grace_sec': NUMBER,
    }),
    'lifecycle.stopped': _schema({
        'pid': INT,
        'reason': STR,
        'version': STR,
        'runtime_fingerprint': STR,
    }, {
        'detached_duration_ms': NUMBER,
        'uptime_ms': NUMBER,
    }),
    'lifecycle.boot_stage': _schema({
        'pid': INT,
        'stage': STR,
        'duration_ms': NUMBER,
    }),
    'maintenance.entered': _schema({
        'operation': STR,
        'posture': STR,
        'correlation_id': STR,
        'original_owner_identity': STR,
    }),
    'maintenance.entry_aborted': _schema({
        'operation': STR,
        'correlation_id': STR,
        'reason': STR,
    }),
    'maintenance.entry_failed': _schema({
        'operation': STR,
        'correlation_id': STR,
        'reason': STR,
    }),
    'maintenance.identity.unreadable': _schema({
        'reason': STR,
    }),
    'maintenance.fenced': _schema({
        'operation': STR,
        'posture': STR,
        'correlation_id': STR,
        'frozen_identity_digest': STR,
    }),
    'maintenance.cutover_started': _schema({
        'operation': STR,
        'correlation_id': STR,
        'journal_phase': STR,
    }),
    'maintenance.rollback_started': _schema({
        'operation': STR,
        'correlation_id': STR,
        'journal_phase': STR,
        'reason': STR,
    }),
    'maintenance.recovery_adopted': _schema({
        'operation': STR,
        'correlation_id': STR,
        'original_owner_identity': STR,
        'adopting_owner_identity': STR,
    }),
    'maintenance.recovery_blocked': _schema({
        'operation': STR,
        'correlation_id': STR,
        'journal_phase': STR,
        'reason': STR,
    }),
    'maintenance.verifying': _schema({
        'operation': STR,
        'correlation_id': STR,
        'outcome_path': STR,
        'candidate_identity_digest': STR,
    }),
    'maintenance.reopened': _schema({
        'operation': STR,
        'correlation_id': STR,
        'outcome': STR,
        'served_identity_digest': STR,
    }),
}

# Replay distinguishes the startup sweep from live edits.
_REPLAY_FIELDS = {
    'replay': BOOL,
    'content_unchanged': BOOL,
}
# Every applied file update reports timings, including failures.
_STAGE_FIELDS = {
    'stage_ms': DICT,
}
_REINDEX_FILE_EVENT = _schema({
    'source_path': STR,
    'duration_ms': INT,
    **_COUNT_FIELDS,
}, {
    'inserted_ids': LIST,
    'deleted_ids': LIST,
    **_STAGE_FIELDS,
    **_REPLAY_FIELDS,
})
_REINDEX_NO_INDEX_EVENT = _schema({
    'source_path': STR,
    **_COUNT_FIELDS,
}, {
    'duration_ms': INT,
    'inserted_ids': LIST,
    'deleted_ids': LIST,
    **_STAGE_FIELDS,
    **_REPLAY_FIELDS,
})
_REINDEX_EVENTS = {
    'file_turn': _schema({'source_path': STR, 'action': STR, 'duration_ms': INT, 'stage_ms': DICT, 'replay': BOOL},
                         {'open_detail_ms': DICT}),
    'created': _REINDEX_FILE_EVENT,
    'modified': _REINDEX_FILE_EVENT,
    'deleted': _REINDEX_FILE_EVENT,
    'no_chunks': _REINDEX_FILE_EVENT,
    'no_match': _REINDEX_NO_INDEX_EVENT,
    'no_index': _REINDEX_NO_INDEX_EVENT,
    'error': _schema({
        'source_path': STR,
        'error': STR,
        **_COUNT_FIELDS,
    }),
    'native_memory_sync': _schema({
        'source_path': STR,
        'inserted': INT,
        'updated': INT,
        'deleted': INT,
        'withdrawn': INT,
        'pending_removal': INT,
        'transient_unavailable_sources': INT,
        'unchanged': INT,
        'chunk_count': INT,
        'duration_ms': INT,
        'errors': LIST,
    }, {
        'startup': BOOL,
        # Per-stage milliseconds (read, parse, compare, write) and the count
        # of replayed files whose every chunk was byte-unchanged.
        'substages': DICT,
        'unchanged_replays': INT,
    }),
    # A stale watcher start from a previous process cannot prove current coverage.
    'watcher_failed': _schema({
        'inserted': INT,
        'deleted': INT,
        'unchanged': INT,
        'chunk_count': INT,
        'error': STR,
    }, {
        'pid': INT,
    }),
    'watcher_deferred': _schema({
        'pid': INT,
        'reason': STR,
        'workspace_count': INT,
    }),
    # Each sweep describes one workspace, including work immediately around its turn.
    'watcher_sweep': _schema({
        'pid': INT,
        'workspace_count': INT,
        'skipped': INT,
        'degraded': INT,
        'enumerated': INT,
        'replay_count': INT,
        'substages': DICT,
    }, optional={
        # What started the walk, and how it ended: the exact cause when it did not finish.
        'trigger': STR,
        'end': STR,
    }),
    'watcher_started': _schema(optional={
        'inserted': INT,
        'deleted': INT,
        'unchanged': INT,
        'chunk_count': INT,
        'pid': INT,
        # Watches actually scheduled. An observer can start with zero of them
        # when every `schedule` call failed, which is a running watcher that
        # watches nothing.
        'watch_count': INT,
        # Requested targets before per-directory scheduling. A lower
        # `watch_count` is partial coverage, not a healthy start.
        'requested_watch_count': INT,
    }),
    'watcher_overflow': _schema({
        'scope': STR,
        'dropped_paths': INT,
        'recovery': STR,
    }),
    'watcher_recovered': _schema({
        'scope': STR,
        'recovery': STR,
        'path_count': INT,
    }, optional={
        # Sweep substage milliseconds: enumeration of the inventory, then the
        # per-path stat/compare/enqueue work aggregated across the rescan.
        'substages': DICT,
    }),
    # A blocked scope re-armed: a new index generation was published since
    # the block, a full native-memory sync completed, or a change arrived
    # after the blocked cooldown.
    'watcher_unblocked': _schema({
        'scope': STR,
        'recovery': STR,
    }),
    'watcher_rebuild_preempted': _schema(
        {'scope': STR},
        optional={'detail': STR, 'pid': INT},
    ),
    'watcher_policy_rebuild_failed': _schema(
        {'scope': STR},
        optional={'detail': STR, 'pid': INT},
    ),
    'watcher_rebuild_withheld': _schema({
        'scope': STR,
        'detail': STR,
        'recovery': STR,
    }),
    'watcher_rebuild_skipped': _schema({'scope': STR, 'reason': STR}),
    'watcher_paused': _schema({
        # Pauses are per-workspace (watcher-state schema 2); without the
        # scope the audit log cannot tell two workspaces' pauses apart.
        'scope': STR,
        'reason': STR,
        'detail': STR,
        'required_action': STR,
        'pid': INT,
    }),
    # Configuration-authority observer receipts. Content-free by contract:
    # revisions are content hashes, errors are class names, and no record
    # carries configuration text or ignore paths.
    'config_semantic_change': _schema({
        'revision': STR,
        'changed_workspaces': INT,
        'global_corpus': BOOL,
        'staged_restart': BOOL,
        'staged_setup': BOOL,
    }),
    'config_noop': _schema({
        'revision': STR,
    }),
    'config_invalid': _schema({
        'error_class': STR,
    }),
    'config_restored': _schema({
        'revision': STR,
    }),
    'config_rebuild_queued': _schema(
        {'scope': STR},
        optional={'trigger': STR},
    ),
    'config_rebuild_paused': _schema({
        'scope': STR,
        'attempts': INT,
    }),
    'config_rebuild_staged': _schema({
        'scope': STR,
        'required_action': STR,
    }),
    'config_publication_withheld': _schema({
        'scope': STR,
        'reason': STR,
    }),
    'native_watcher_overflow': _schema({
        'scope': STR,
        'dropped_paths': INT,
        'recovery': STR,
    }),
    'native_watcher_recovered': _schema({
        'scope': STR,
        'recovery': STR,
    }),
    'native_watcher_started': _schema({
        'pid': INT,
        'watch_count': INT,
        'requested_watch_count': INT,
    }),
    'native_watcher_failed': _schema({
        'pid': INT,
        'error': STR,
    }),
}

LOG_SCHEMAS: dict[str, LogSchema] = {
    'mcp_events': LogSchema(
        filename='mcp_events.jsonl',
        base_required=_GENERIC_EVENT_BASE,
        events=_MCP_EVENTS,
        base_optional=_GENERIC_EVENT_OPTIONAL,
    ),
    'daemon_events': LogSchema(
        filename='daemon_events.jsonl',
        base_required=_GENERIC_EVENT_BASE,
        events=_DAEMON_EVENTS,
        base_optional=_GENERIC_EVENT_OPTIONAL,
    ),
    'reindex_events': LogSchema(
        filename='reindex_events.jsonl',
        base_required={'kind': STR},
        events=_REINDEX_EVENTS,
        base_optional=_GENERIC_EVENT_OPTIONAL,
    ),
    'queries': LogSchema(
        filename='queries.jsonl',
        base_required={
            'id': STR,
            'ts': STR,
            'tool': STR,
            'query': STR,
            'chunk_count': INT,
            'duration_ms': INT,
            'chunks': LIST,
        },
        base_optional={
            'result_schema_version': INT,
            'max_results': INT,
            'agent_runtime': STR,
            'agent_session': STR,
            'channel_status': DICT,
            # A default focus carries no evidence of caller intent.
            'recall_focus': STR,
            'focus_explicit': BOOL,
            # What the delivered packet surfaced: strict-role cue counts and
            # why its next calls point at inspect.
            'strict_role_inventory': DICT,
            'inspection_hint_reasons': LIST,
        },
        events={'query_recorded': _schema()},
        event_field=None,
        synthetic_event='query_recorded',
        sealed=True,
    ),
}

_LOG_BY_FILENAME = {schema.filename: name for name, schema in LOG_SCHEMAS.items()}


def log_name_for_path(path: Path | str) -> str | None:
    return _LOG_BY_FILENAME.get(Path(path).name)


def known_event_names(log_name: str) -> frozenset[str]:
    schema = LOG_SCHEMAS.get(log_name)
    if schema is None:
        return frozenset()
    return frozenset(schema.events)
