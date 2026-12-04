"""Semantic conventions for Daecore event logs."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from itertools import chain
from pathlib import Path
from typing import Any

from daecore.observability.rotate import (
    decode_line,
    read_rotated_lines,
    rotated_log_paths,
)
from daecore.path_lock import serialized_path

_LEVELS = {'debug', 'info', 'warn', 'error'}
# Version 2 means ``chunk_count`` is delivery-only, all delivered channels are
# represented, and ``chunks`` may contain explicit ``shown="computed_only"``
# rows. A query record of another version is not checked for completeness.
QUERY_RESULT_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class FieldSpec:
    kind: str
    allow_none: bool = False


STR = FieldSpec('str')
NULLABLE_STR = FieldSpec('str', allow_none=True)
INT = FieldSpec('int')
NUMBER = FieldSpec('number')
BOOL = FieldSpec('bool')
LIST = FieldSpec('list')
DICT = FieldSpec('dict')


@dataclass(frozen=True)
class EventSchema:
    required: dict[str, FieldSpec] = field(default_factory=dict)
    optional: dict[str, FieldSpec] = field(default_factory=dict)
    # A closed event refuses any field its schema and its log's base do not
    # name, so a stray value can never ride along in a content-free row.
    closed: bool = False


@dataclass(frozen=True)
class LogSchema:
    filename: str
    base_required: dict[str, FieldSpec]
    events: dict[str, EventSchema]
    base_optional: dict[str, FieldSpec] = field(default_factory=dict)
    event_field: str | None = 'kind'
    synthetic_event: str | None = None
    # Content-bearing logs rest as sealed lines; conformance reads them
    # through the telemetry key rather than as raw JSON.
    sealed: bool = False


@dataclass(frozen=True)
class EventValidationIssue:
    log_name: str
    code: str
    message: str
    file: str | None = None
    line: int | None = None
    event_name: str | None = None
    field: str | None = None
    event_timestamp: str | None = None



@dataclass(frozen=True)
class EventVerificationReport:
    home: str
    files_checked: int
    records_checked: int
    issues: list[EventValidationIssue]
    verified_at: str | None = None

    @property
    def ok(self) -> bool:
        return not self.issues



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

# Every `tools/call` leaves exactly one row, written by the request middleware
# once the reply exists: `write_audit` for the memory-writing tools and
# `read_audit` for every other tool, including `health`. Rows name the tool,
# the host and session (`client_id` is `runtime:session`), how the call ended
# (`outcome`, with the refusal or error `code`), its time and reply size, how
# many records it read, and which argument and filter NAMES it used; never an
# argument value, a query, an id or a body. Older rows hold a subset.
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
    # Retired with recall's `as_of` (2026-10-21) and no longer written. Rows
    # from earlier runtimes still carry it; it stays readable until the
    # rotating log no longer holds a row written before that change.
    'as_of': BOOL,
    # annotate_memory and correct_memory: the operation the call named, or `invalid`.
    'operation': STR,
}

_MCP_EVENTS = {
    'read_audit': _schema(optional={
        **_TOOL_CALL_AUDIT,
        # Recall's ranking facts, so its health can be read from this plaintext
        # log without opening the sealed query log: the top scores, the resolved
        # source scope, the selection status, how many results cleared the
        # relevance bar and how many more the result limit left out, the search's
        # stage timings, and whether anything reduced coverage (either channel,
        # an index, a model or the reranker), named by the first notice's code.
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
    # Retained logs from the preceding runtime still pass through the event
    # verifier. Remove this read contract only after rotation or an explicit
    # conversion has retired every retained row; there is no live producer.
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
    # Retained logs from the preceding runtime still pass through the event
    # verifier. Remove this read contract only after rotation or an explicit
    # conversion has retired every retained row; there is no live producer:
    # each round's own record now names the workspaces it could not check.
    'code_references.workspace_unjudged': _schema({
        'workspace_id': STR,
        'reason': STR,
    }, {'detail': STR}),
    # Each scheduled check of code references leaves exactly one of the two
    # records below when it ends, and Doctor counts the checks from them
    # alone, in the order they were written.
    #
    # A check finished. Content-free: for each workspace it checked, by id, a
    # map of non-negative counts: the names it observed (`eligible`) and what
    # it did with them, by closed reason; and for each enabled workspace it
    # could not check, by id, a closed `reason` and, for a scan that ended
    # incomplete, the `detail` naming the error that ended it (`unchecked`).
    # It also counts, per workspace, the names a file being written blocked
    # through 24 published checks in a row (`stuck_unstable`). Doctor refuses a
    # record whose nested values have another shape. Retained rows from the
    # preceding runtime carry `unaccounted`, the net count discrepancy, and no
    # `stuck_unstable`; nothing writes `unaccounted` now.
    'code_references.round_checked': _schema({
        'workspaces': DICT,
        'unchecked': DICT,
    }, {'unaccounted': INT, 'stuck_unstable': DICT}),
    # A check ended without finishing: a closed reason; for one that failed,
    # the name of the error (`detail`); for one that must run again, the
    # workspaces it could not check, as a finished check names them; and for
    # one whose results did not match the names it set out to check, how many
    # it missed and how many it did not expect (`missing`, `unexpected`).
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
    }, {'exit_code': INT}),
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
    # Demand-lifetime telemetry. Content-free by construction: stage names,
    # durations, counts, the stop reason, and the runtime identity. These
    # feed cold-start observation only; nothing here is read back as
    # authority.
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

# Replay attribution, so cold-start telemetry can separate the startup
# sweep's work from live edits: `replay` marks a delta the sweep enqueued
# rather than a live edit, and `content_unchanged` marks a projected file
# whose bytes hash to what the previous projection already parsed.
_REPLAY_FIELDS = {
    'replay': BOOL,
    'content_unchanged': BOOL,
}
# Where a file update's time went, in milliseconds by stage; the stages are
# `FILE_UPDATE_STAGES` and add up to `duration_ms`. Every outcome of an applied
# update carries it, including one that found no owner or no index.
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
    # Watcher lifecycle events carry `pid`: the last event in the log is only
    # evidence about the CURRENT watcher if it came from the process now
    # serving. Without it a previous boot's success answered for a boot that
    # has since failed to start.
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
    # The boot-time synthetic change sweep: how many current source files it
    # saw across the watched workspaces, how many of those workspaces it had
    # to skip or could only partly read, how many paths it replayed, and what
    # enumeration, stat, compare, and enqueue cost. Content-free by
    # construction; the cold-start telemetry reads it.
    'watcher_sweep': _schema({
        'pid': INT,
        'workspace_count': INT,
        'skipped': INT,
        'degraded': INT,
        'enumerated': INT,
        'replay_count': INT,
        'substages': DICT,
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
            # The focus the packet resolved to, and whether the CALLER
            # stated it. They are separate fields on purpose: a defaulted
            # focus is not declared intent, and collapsing them would
            # report the default as adoption. Focus is presentation only —
            # it never changes which evidence was returned.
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


def runtime_issues_for_path(path: Path | str, record: dict[str, Any]) -> list[EventValidationIssue]:
    log_name = log_name_for_path(path)
    if log_name is None:
        return []
    return validate_event_record(log_name, record, file=Path(path).name)


def validate_event_record(
    log_name: str,
    record: dict[str, Any],
    *,
    file: str | None = None,
    line: int | None = None,
) -> list[EventValidationIssue]:
    """Validate a current event emission against the live vocabulary."""
    return _validate_event_record(log_name, record, file=file, line=line)


def _validate_event_record(
    log_name: str,
    record: dict[str, Any],
    *,
    file: str | None,
    line: int | None,
) -> list[EventValidationIssue]:
    schema = LOG_SCHEMAS.get(log_name)
    event_timestamp = _event_timestamp(record)
    if schema is None:
        return [_issue(
            log_name,
            'unknown_log',
            f'unknown event log: {log_name}',
            file,
            line,
            event_timestamp=event_timestamp,
        )]

    issues: list[EventValidationIssue] = []
    event_name = _event_name(schema, record)
    issues.extend(_validate_fields(
        log_name,
        record,
        schema.base_required,
        schema.base_optional,
        file=file,
        line=line,
        event_name=event_name,
        event_timestamp=event_timestamp,
    ))
    if 'level' in record and isinstance(record.get('level'), str) and record['level'] not in _LEVELS:
        issues.append(_issue(
            log_name,
            'invalid_value',
            f"field 'level' must be one of {sorted(_LEVELS)}",
            file,
            line,
            event_name=event_name,
            field='level',
            event_timestamp=event_timestamp,
        ))
    if event_name is None:
        issues.append(_issue(
            log_name,
            'missing_event_name',
            'event name is missing',
            file,
            line,
            event_timestamp=event_timestamp,
        ))
        return issues
    if event_name not in schema.events:
        issues.append(_issue(
            log_name,
            'unknown_event_name',
            f'unknown event name: {event_name}',
            file,
            line,
            event_name=event_name,
            event_timestamp=event_timestamp,
        ))
        return issues

    event_schema = schema.events[event_name]
    issues.extend(_validate_fields(
        log_name,
        record,
        event_schema.required,
        event_schema.optional,
        file=file,
        line=line,
        event_name=event_name,
        event_timestamp=event_timestamp,
    ))
    if event_schema.closed:
        named = {*schema.base_required, *schema.base_optional, *event_schema.required, *event_schema.optional}
        if schema.event_field is not None:
            named.add(schema.event_field)
        for field_name in sorted(set(record) - named):
            issues.append(_issue(
                log_name,
                'unknown_field',
                f"field '{field_name}' is not part of the closed {event_name} schema",
                file,
                line,
                event_name=event_name,
                field=field_name,
                event_timestamp=event_timestamp,
            ))
    if log_name == 'queries':
        issues.extend(_validate_query_record_semantics(
            record,
            file=file,
            line=line,
            event_name=event_name,
            event_timestamp=event_timestamp,
        ))
    return issues


def _archive_verification_lines(segments, log_name, issues):
    """Verify one immutable archive segment at a time, outside the writer lock."""
    from daecore.observability.telemetry_seal import TelemetrySealError, read_archive_segment_lines

    for segment in segments:
        try:
            lines = read_archive_segment_lines(segment)
        except TelemetrySealError as exc:
            issues.append(_issue(log_name, 'unreadable_archive_segment', str(exc), segment.name, None))
            continue
        for line_number, line in enumerate(lines, 1):
            yield segment, line_number, line
        del lines


def verify_event_logs(
    home: Path | str,
    *,
    include_query_archive: bool = False,
) -> EventVerificationReport:
    """Validate retained event rows.

    Monitoring inspects each bounded live rotation ring; Doctor sets
    ``include_query_archive`` to verify the complete retained query history.
    """
    root = Path(home).expanduser()
    issues: list[EventValidationIssue] = []
    files_checked = 0
    records_checked = 0
    for log_name, schema in LOG_SCHEMAS.items():
        path = root / schema.filename
        segments = rotated_log_paths(path)
        archive_segments: tuple[Path, ...] = ()
        scan_query_archive = include_query_archive and log_name == 'queries'
        if scan_query_archive:
            from daecore.observability.telemetry_seal import archive_segment_paths

            archive_segments = archive_segment_paths(path)
        if not segments and not archive_segments:
            continue
        lines = []
        archive_issues: list[EventValidationIssue] = []
        ring_issues: list[EventValidationIssue] = []
        if scan_query_archive:
            # Published archives are immutable. Capture their identities and
            # the bounded live ring under the rotation lock, then let writers
            # proceed while authentication and semantic checks read that view.
            with serialized_path(path):
                archive_segments = archive_segment_paths(path)
                segments = rotated_log_paths(path)
                files_checked += len(archive_segments) + len(segments)
                try:
                    lines = read_rotated_lines(path)
                except OSError as exc:
                    ring_issues.append(_issue(log_name, 'read_error',
                                               f'could not read {schema.filename}: {exc}', schema.filename, None))
            lines = chain(_archive_verification_lines(archive_segments, log_name, archive_issues), lines)
        else:
            files_checked += len(segments)
            try:
                lines = read_rotated_lines(path)
            except OSError as exc:
                issues.append(_issue(log_name, 'read_error',
                                     f'could not read {schema.filename}: {exc}', schema.filename, None))
                continue
        sealed_key: bytes | None = None
        if schema.sealed:
            from daecore.observability.telemetry_seal import (
                open_line,
                telemetry_key,
            )

            sealed_key = telemetry_key()
            if sealed_key is None:
                # Archive hashes still carry evidence when decryption is unavailable.
                for _line in lines:
                    pass
                issues.extend(archive_issues)
                issues.extend(ring_issues)
                issues.append(_issue(
                    log_name,
                    'telemetry_key_unavailable',
                    f'{schema.filename} is sealed and the telemetry key '
                    'could not be resolved; its records were not verified',
                    schema.filename,
                    None,
                ))
                continue
        record_issues: list[EventValidationIssue] = []
        for segment, line_number, raw_line in lines:
            line_text = raw_line.strip()
            if not line_text:
                continue
            records_checked += 1
            if schema.sealed:
                opened = open_line(line_text, sealed_key)
                if opened is None:
                    record_issues.append(_issue(
                        log_name,
                        'unreadable_sealed_line',
                        'sealed telemetry line could not be opened',
                        segment.name,
                        line_number,
                    ))
                    continue
                line_text = opened
            try:
                row = decode_line(line_text)
            except ValueError as exc:
                record_issues.append(_issue(
                    log_name,
                    'invalid_json',
                    f'invalid JSON: {exc}',
                    segment.name,
                    line_number,
                ))
                continue
            if not isinstance(row, dict):
                record_issues.append(_issue(
                    log_name,
                    'invalid_record_type',
                    'event record must be a JSON object',
                    segment.name,
                    line_number,
                ))
                continue
            record_issues.extend(_validate_event_record(
                log_name,
                row,
                file=segment.name,
                line=line_number,
            ))
        issues.extend(archive_issues)
        issues.extend(ring_issues)
        issues.extend(record_issues)
    return EventVerificationReport(
        home=str(root),
        files_checked=files_checked,
        records_checked=records_checked,
        issues=issues,
        verified_at=datetime.now(tz=UTC).isoformat(timespec='seconds'),
    )


def _event_timestamp(record: dict[str, Any]) -> str | None:
    for field_name in ('timestamp', 'ts', 'created_at'):
        value = record.get(field_name)
        if isinstance(value, str):
            return value
    return None


def _event_name(schema: LogSchema, record: dict[str, Any]) -> str | None:
    if schema.synthetic_event is not None:
        return schema.synthetic_event
    if schema.event_field is None:
        return None
    value = record.get(schema.event_field)
    if isinstance(value, str) and value:
        return value
    return None


def _validate_fields(
    log_name: str,
    record: dict[str, Any],
    required: dict[str, FieldSpec],
    optional: dict[str, FieldSpec],
    *,
    file: str | None,
    line: int | None,
    event_name: str | None,
    event_timestamp: str | None,
) -> list[EventValidationIssue]:
    issues: list[EventValidationIssue] = []
    for field_name, spec in required.items():
        if field_name not in record:
            issues.append(_issue(
                log_name,
                'missing_field',
                f"missing required field: {field_name}",
                file,
                line,
                event_name=event_name,
                field=field_name,
                event_timestamp=event_timestamp,
            ))
            continue
        if not _matches_spec(record[field_name], spec):
            issues.append(_issue(
                log_name,
                'invalid_type',
                f"field '{field_name}' must be {spec.kind}",
                file,
                line,
                event_name=event_name,
                field=field_name,
                event_timestamp=event_timestamp,
            ))
    for field_name, spec in optional.items():
        if field_name in record and not _matches_spec(record[field_name], spec):
            issues.append(_issue(
                log_name,
                'invalid_type',
                f"field '{field_name}' must be {spec.kind}",
                file,
                line,
                event_name=event_name,
                field=field_name,
                event_timestamp=event_timestamp,
            ))
    return issues


def _matches_spec(value: Any, spec: FieldSpec) -> bool:
    if value is None:
        return spec.allow_none
    if spec.kind == 'str':
        return isinstance(value, str)
    if spec.kind == 'int':
        return isinstance(value, int) and not isinstance(value, bool)
    if spec.kind == 'number':
        return isinstance(value, int | float) and not isinstance(value, bool)
    if spec.kind == 'bool':
        return isinstance(value, bool)
    if spec.kind == 'list':
        return isinstance(value, list)
    if spec.kind == 'dict':
        return isinstance(value, dict)
    return False


def _validate_query_record_semantics(
    record: dict[str, Any],
    *,
    file: str | None,
    line: int | None,
    event_name: str | None,
    event_timestamp: str | None,
) -> list[EventValidationIssue]:
    """Validate the completeness claim of the current query result format.

    The current version represents every delivered channel and every
    computed-only row. Count mismatches would make coverage, weak-recall mining,
    and the memory dashboard confidently wrong, so they are semantic errors
    rather than tolerated analytics drift. A record another version wrote
    follows its own rules and is skipped.
    """
    version = record.get('result_schema_version')
    if type(version) is not int or version != QUERY_RESULT_SCHEMA_VERSION:
        return []

    issues: list[EventValidationIssue] = []

    def add(code: str, message: str, *, field_name: str | None = None) -> None:
        issues.append(_issue(
            'queries',
            code,
            message,
            file,
            line,
            event_name=event_name,
            field=field_name,
            event_timestamp=event_timestamp,
        ))

    chunks = record.get('chunks')
    if not isinstance(chunks, list):
        return issues

    delivered_by_channel = {'corpus': 0, 'memory': 0}
    computed_by_channel = {'corpus': 0, 'memory': 0}
    for index, chunk in enumerate(chunks):
        field_name = f'chunks[{index}]'
        if not isinstance(chunk, dict):
            add(
                'invalid_type',
                f"field '{field_name}' must be dict",
                field_name=field_name,
            )
            continue
        shown = chunk.get('shown')
        if shown not in {'delivered', 'computed_only'}:
            add(
                'invalid_value',
                f"field '{field_name}.shown' must be 'delivered' or "
                "'computed_only'",
                field_name=f'{field_name}.shown',
            )
            continue
        channel = (
            'memory'
            if isinstance(chunk.get('memory_id'), str)
            or chunk.get('source') == 'generated_memory'
            else 'corpus'
        )
        target = (
            computed_by_channel
            if shown == 'computed_only'
            else delivered_by_channel
        )
        target[channel] += 1

    delivered_total = sum(delivered_by_channel.values())
    if record.get('chunk_count') != delivered_total:
        add(
            'count_mismatch',
            "field 'chunk_count' must equal the number of delivered chunks",
            field_name='chunk_count',
        )

    status = record.get('channel_status')
    if not isinstance(status, dict):
        add(
            'missing_field',
            "query schema v2 requires field 'channel_status'",
            field_name='channel_status',
        )
        return issues

    for channel in ('corpus', 'memory'):
        channel_status = status.get(channel)
        field_name = f'channel_status.{channel}'
        if not isinstance(channel_status, dict):
            add(
                'missing_field',
                f"query schema v2 requires field '{field_name}'",
                field_name=field_name,
            )
            continue
        for count_field, observed in (
            ('delivered_rows', delivered_by_channel[channel]),
            ('computed_only_rows', computed_by_channel[channel]),
        ):
            value = channel_status.get(count_field)
            count_name = f'{field_name}.{count_field}'
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or value < 0
            ):
                add(
                    'invalid_type',
                    f"field '{count_name}' must be a non-negative int",
                    field_name=count_name,
                )
            elif value != observed:
                add(
                    'count_mismatch',
                    f"field '{count_name}' does not match logged chunks",
                    field_name=count_name,
                )
        attempted = channel_status.get('attempted')
        if not isinstance(attempted, bool):
            add(
                'invalid_type',
                f"field '{field_name}.attempted' must be bool",
                field_name=f'{field_name}.attempted',
            )
        elif not attempted and (
            delivered_by_channel[channel] or computed_by_channel[channel]
        ):
            add(
                'invalid_value',
                f"field '{field_name}.attempted' cannot be false when rows "
                'exist',
                field_name=f'{field_name}.attempted',
            )
        degraded = channel_status.get('degraded')
        if not isinstance(degraded, bool):
            add(
                'invalid_type',
                f"field '{field_name}.degraded' must be bool",
                field_name=f'{field_name}.degraded',
            )
        reason = channel_status.get('degradation_reason')
        if reason is not None and not isinstance(reason, str):
            add(
                'invalid_type',
                f"field '{field_name}.degradation_reason' must be str",
                field_name=f'{field_name}.degradation_reason',
            )
    return issues


def _issue(
    log_name: str,
    code: str,
    message: str,
    file: str | None,
    line: int | None,
    *,
    event_name: str | None = None,
    field: str | None = None,
    event_timestamp: str | None = None,
) -> EventValidationIssue:
    return EventValidationIssue(
        log_name=log_name,
        code=code,
        message=message,
        file=file,
        line=line,
        event_name=event_name,
        field=field,
        event_timestamp=event_timestamp,
    )


__all__ = [
    'EventValidationIssue',
    'EventVerificationReport',
    'QUERY_RESULT_SCHEMA_VERSION',
    'known_event_names',
    'log_name_for_path',
    'runtime_issues_for_path',
    'validate_event_record',
    'verify_event_logs',
]
