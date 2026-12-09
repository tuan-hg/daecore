"""Semantic event convention tests."""
from __future__ import annotations

import json

import pytest

from tests._helpers.query_log import channel_status

_TELEMETRY_TEST_KEY = b'k' * 32


def _pin_telemetry_key() -> bytes:
    from daecore.observability.telemetry_seal import configure_telemetry_key

    configure_telemetry_key(_TELEMETRY_TEST_KEY)
    return _TELEMETRY_TEST_KEY


def _sealed_line(payload: dict) -> str:
    from daecore.observability.telemetry_seal import seal_line

    return seal_line(json.dumps(payload), _pin_telemetry_key()) + '\n'


def _rows(path):
    from daecore.observability.telemetry_seal import is_sealed_line, open_line

    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        if is_sealed_line(line):
            opened = open_line(line, _pin_telemetry_key())
            assert opened is not None, 'sealed test line must open with the pinned key'
            line = opened
        rows.append(json.loads(line))
    return rows


def test_registry_covers_current_event_surfaces() -> None:
    from daecore.observability.semconv import LOG_SCHEMAS, known_event_names

    assert 'read_audit' in known_event_names('mcp_events')
    assert 'mcp_tool_timed_out' in known_event_names('mcp_events')
    assert 'update.installed' in known_event_names('daemon_events')
    assert {
        'maintenance.entered',
        'maintenance.fenced',
        'maintenance.cutover_started',
        'maintenance.rollback_started',
        'maintenance.recovery_adopted',
        'maintenance.recovery_blocked',
        'maintenance.verifying',
        'maintenance.reopened',
        'lifecycle.demand_started',
        'lifecycle.final_detach',
        'lifecycle.stopped',
        'lifecycle.boot_stage',
    } <= known_event_names('daemon_events')
    assert 'native_memory_sync' in known_event_names('reindex_events')
    assert 'watcher_sweep' in known_event_names('reindex_events')
    assert 'recall_return' in known_event_names('mcp_events')
    assert 'query_recorded' in known_event_names('queries')
    # The adoption ledger is a keyed materialized summary, not an event log.
    assert 'adoption_ledger' not in LOG_SCHEMAS


def test_every_literal_daemon_event_name_and_level_is_valid() -> None:
    """An emitter given an unregistered name or an invalid level drops the event
    at runtime with a stderr note, so each literal one in source must be valid."""
    import ast
    from pathlib import Path

    from daecore.observability.semconv import known_event_names, validate_event_record

    def level_is_valid(level: str) -> bool:
        return not validate_event_record('daemon_events', {
            'timestamp': '2026-10-20T00:00:00Z', 'kind': 'maintenance.identity.unreadable',
            'level': level, 'reason': 'probe',
        })

    known = known_event_names('daemon_events')
    source = Path(__file__).resolve().parents[2] / 'src' / 'daecore'
    invalid = []
    for path in sorted(source.rglob('*.py')):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if (func.id if isinstance(func, ast.Name) else getattr(func, 'attr', None)) not in {
                    'emit_maintenance_event', 'append_daemon_event'}:
                continue
            where = f'{path.relative_to(source).as_posix()}:{node.lineno}'
            keywords = {keyword.arg: keyword.value for keyword in node.keywords}
            event = node.args[0] if node.args else keywords.get('kind')
            if isinstance(event, ast.Constant) and event.value not in known:
                invalid.append(f'{where} unregistered {event.value}')
            level = node.args[1] if len(node.args) > 1 else keywords.get('level')
            if isinstance(level, ast.Constant) and not level_is_valid(level.value):
                invalid.append(f'{where} level {level.value}')
    assert invalid == []


@pytest.mark.parametrize('kind,level,fields', [
    ('update.core_reuse', 'info', {'disposition': 'build_required'}),
    ('update.build_component', 'info', {'component': 'openssl', 'duration_ms': 812.5}),
    ('maintenance.entry_aborted', 'warn', {'operation': 'update', 'correlation_id': 'c-1', 'reason': 'refused'}),
    ('maintenance.entry_failed', 'error', {'operation': 'update', 'correlation_id': 'c-1', 'reason': 'unconfirmed'}),
    ('maintenance.identity.unreadable', 'warn', {'reason': 'encrypted store key plane unavailable'}),
])
def test_maintenance_diagnostics_are_recorded_as_emitted(tmp_path, kind, level, fields) -> None:
    from daecore.observability.event_log import append_event

    path = tmp_path / 'daemon_events.jsonl'
    assert append_event(path, kind, level, **fields)
    [row] = _rows(path)
    assert (row['kind'], row['level']) == (kind, level)


@pytest.mark.parametrize('outcome,fields', [
    ('timed_out', {'timeout_sec': 30, 'duration_ms': 30001.2, 'hard_exit_after_sec': 5, 'active_timed_workers': 1,
                   'stuck_at': 'dense.py:12 search < recall.py:80 run'}),
    ('busy', {'active_timed_workers': 4}),
    ('late_finished', {'duration_ms': 31000.0}),
    ('hard_exit', {'hard_exit_after_sec': 5, 'exit_code': 124}),
])
def test_retrieval_runtime_event_is_content_free(outcome, fields):
    from daecore.observability.semconv import validate_event_record

    row = {'timestamp': '2026-10-17T00:00:00Z', 'kind': 'retrieval.runtime', 'level': 'error',
           'route': '/retrieval', 'outcome': outcome, **fields}
    assert validate_event_record('daemon_events', row) == []
    assert validate_event_record('daemon_events', {**row, 'query': 'must not be logged'})
    assert validate_event_record('daemon_events', {key: value for key, value in row.items() if key != 'route'})


def test_return_outcome_is_registered_and_persisted(tmp_path, monkeypatch):
    from daecore.observability import event_log
    from daecore.observability.semconv import validate_event_record

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    assert event_log.append_mcp_event('recall_return', 'info', outcome='committed')
    row = json.loads((tmp_path / 'mcp_events.jsonl').read_text(encoding='utf-8'))
    assert (row['kind'], row['outcome']) == ('recall_return', 'committed')
    assert validate_event_record('mcp_events', row) == []
    del row['outcome']
    assert validate_event_record('mcp_events', row)


def test_reindex_replay_attribution_fields_are_registered() -> None:
    """Replayed deltas and the boot sweep validate; a mistyped flag does not."""
    from daecore.observability.semconv import validate_event_record

    replayed = {
        'ts': '2026-09-03T00:00:00Z',
        'kind': 'created',
        'source_path': 'docs/a.md',
        'duration_ms': 3,
        'inserted': 0,
        'deleted': 0,
        'unchanged': 1,
        'chunk_count': 1,
        'replay': True,
        'content_unchanged': True,
    }
    assert validate_event_record('reindex_events', replayed) == []
    assert validate_event_record(
        'reindex_events', {**replayed, 'replay': 'yes'},
    ) != []
    # Every outcome an applied update can log carries its stages; an event
    # that fails validation is dropped, so a missing registration loses it.
    for kind in ('created', 'modified', 'deleted', 'no_chunks', 'no_match', 'no_index'):
        timed = {**replayed, 'kind': kind, 'stage_ms': {'read': 1.5}}
        assert validate_event_record('reindex_events', timed) == [], kind
    assert validate_event_record('reindex_events', {**replayed, 'stage_ms': [1.5]}) != []
    sweep = {
        'ts': '2026-09-03T00:00:00Z',
        'kind': 'watcher_sweep',
        'pid': 4242,
        'workspace_count': 2,
        'skipped': 0,
        'degraded': 1,
        'enumerated': 512,
        'replay_count': 3,
        'substages': {
            'enumeration_ms': 12.5, 'stat_ms': 4.0, 'compare_ms': 1.5, 'enqueue_ms': 0.2,
        },
    }
    assert validate_event_record('reindex_events', sweep) == []
    assert validate_event_record(
        'reindex_events', {k: v for k, v in sweep.items() if k != 'substages'},
    ) != []


def test_maintenance_event_schema_requires_its_identity_fields() -> None:
    from daecore.observability.semconv import validate_event_record

    valid = {
        'timestamp': '2026-07-17T12:00:00Z',
        'kind': 'maintenance.fenced',
        'level': 'info',
        'operation': 'memory restore',
        'posture': 'offline',
        'correlation_id': 'a' * 32,
        'frozen_identity_digest': 'b' * 64,
    }

    assert validate_event_record('daemon_events', valid) == []
    invalid = dict(valid)
    invalid.pop('frozen_identity_digest')
    assert [issue.code for issue in validate_event_record('daemon_events', invalid)] == [
        'missing_field'
    ]


def test_append_event_drops_unknown_names_for_known_logs(tmp_path) -> None:
    from daecore.observability.event_log import append_event

    path = tmp_path / 'mcp_events.jsonl'

    assert append_event(path, 'read_audit_typo', 'info') is False
    assert not path.exists()

    assert append_event(
        path,
        'read_audit',
        'info',
        tool='recall_risks',
        records_read=2,
        duration_ms=12.5,
    ) is True

    rows = _rows(path)
    assert len(rows) == 1
    assert rows[0]['kind'] == 'read_audit'


def test_a_dropped_event_name_is_noted_once_per_process(tmp_path, capsys) -> None:
    from daecore.observability.event_log import append_event

    path = tmp_path / 'mcp_events.jsonl'
    assert append_event(path, 'unregistered_note_probe', 'info') is False
    assert append_event(path, 'unregistered_note_probe', 'info') is False

    notes = [line for line in capsys.readouterr().err.splitlines() if 'unregistered_note_probe' in line]
    assert len(notes) == 1
    assert 'dropped' in notes[0] and 'mcp_events.jsonl' in notes[0]
    assert not path.exists()


def test_append_reindex_event_wrapper_uses_semconv(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

    from daecore.observability.event_log import append_reindex_event

    assert append_reindex_event(
        'watcher_failed',
        'error',
        inserted=0,
        deleted=0,
        unchanged=0,
        chunk_count=0,
        error='observer thread terminated',
    ) is True
    rows = _rows(tmp_path / 'reindex_events.jsonl')
    assert rows[0]['kind'] == 'watcher_failed'


def test_watcher_deferral_requires_a_reason_and_process_bound_workspace_count():
    from daecore.observability.semconv import validate_event_record

    row = {'ts': '2026-01-01T00:00:00Z', 'kind': 'watcher_deferred',
           'pid': 123, 'reason': 'workspace_verification', 'workspace_count': 2}
    assert validate_event_record('reindex_events', row) == []
    for missing in ('pid', 'reason', 'workspace_count'):
        assert validate_event_record('reindex_events', {name: value for name, value in row.items() if name != missing})
    assert validate_event_record('reindex_events', {**row, 'workspace_count': 'unknown'})


def test_config_watcher_receipts_are_registered(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

    from daecore.observability.event_log import append_reindex_event

    accepted = [
        append_reindex_event(
            'watcher_rebuild_preempted', 'warn',
            scope='ws-a', detail='manual maintenance', pid=7,
        ),
        append_reindex_event(
            'watcher_policy_rebuild_failed', 'error',
            scope='ws-a', detail='build failed', pid=7,
        ),
        append_reindex_event(
            'watcher_rebuild_withheld', 'warn',
            scope='ws-a', detail='revision advanced', recovery='retry scheduled',
        ),
    ]

    assert accepted == [True, True, True]
    assert [row['kind'] for row in _rows(tmp_path / 'reindex_events.jsonl')] == [
        'watcher_rebuild_preempted',
        'watcher_policy_rebuild_failed',
        'watcher_rebuild_withheld',
    ]


def test_event_log_write_failure_is_best_effort(
    tmp_path, monkeypatch, capsys,
) -> None:
    from daecore.observability import event_log

    def _fail(*_args, **_kwargs):
        raise OSError('disk unavailable')

    monkeypatch.setattr(event_log, 'append_with_rotation', _fail)

    assert event_log.append_event(
        tmp_path / 'mcp_events.jsonl',
        'read_audit',
        'info',
        tool='recall_risks',
        records_read=0,
        scores=[],
        scope={},
        requester='test',
        duration_ms=1.0,
    ) is False
    assert 'event_log: append failed' in capsys.readouterr().err


@pytest.mark.parametrize('case', ['write_failed', 'rejected', 'withheld', 'observing'])
def test_a_failure_counts_as_a_fault_but_a_withheld_event_does_not(tmp_path, monkeypatch, case) -> None:
    from contextlib import contextmanager

    from daecore import read_posture
    from daecore.observability import event_log, rolling

    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())
    if case == 'write_failed':
        def _fail(*_args, **_kwargs):
            raise OSError('disk unavailable')

        monkeypatch.setattr(event_log, 'append_with_rotation', _fail)
    elif case == 'withheld':
        @contextmanager
        def _withheld():
            yield False

        monkeypatch.setattr('daecore.operations.context.diagnostic_log_write', _withheld)
    kind = 'read_audit_typo' if case == 'rejected' else 'read_audit'
    with read_posture.observation_read(case == 'observing'):
        assert event_log.append_event(tmp_path / 'mcp_events.jsonl', kind, 'info',
                                      tool='recall', records_read=0, duration_ms=1.0) is False
    assert not (tmp_path / 'mcp_events.jsonl').exists()
    lost = {'write_failed': {'event_log:write_failed': 1}, 'rejected': {'event_log:rejected': 1}}
    assert rolling.FAULTS.snapshot()['by_kind'] == lost.get(case, {})


def test_a_held_log_lock_costs_a_serving_row_at_most_the_serving_bound(tmp_path, monkeypatch) -> None:
    import threading
    import time

    from daecore import path_lock
    from daecore.observability import event_log, rolling

    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())
    held, release = threading.Event(), threading.Event()

    def reader():
        with path_lock.serialized_path(tmp_path / 'mcp_events.jsonl'):
            held.set()
            release.wait(10)

    holder = threading.Thread(target=reader)
    holder.start()
    try:
        assert held.wait(5)
        started = time.monotonic()
        appended = event_log.append_mcp_event('read_audit', 'info', tool='recall', outcome='completed',
                                              requester='unknown', duration_ms=1.0)
        waited = time.monotonic() - started
    finally:
        release.set()
        holder.join(5)
    assert appended is False
    # Lock waits on Windows can wake a few milliseconds early.
    assert path_lock.SERVING_LOCK_TIMEOUT_SECONDS - 0.1 <= waited < path_lock.SERVING_LOCK_TIMEOUT_SECONDS + 0.5
    assert rolling.FAULTS.snapshot()['by_kind'] == {'event_log:write_failed': 1}


@pytest.mark.parametrize('stage', ['admission', 'lease_release', 'lock_release'])
def test_a_failed_write_counts_once_whether_or_not_its_row_landed(tmp_path, monkeypatch, stage) -> None:
    from contextlib import contextmanager

    from daecore import path_lock
    from daecore.observability import event_log, rolling

    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())

    @contextmanager
    def failing_lease():
        if stage == 'admission':
            raise OSError('admission lease unavailable')
        yield True
        raise OSError('lease release failed')

    held = path_lock.serialized_path

    @contextmanager
    def failing_unlock(path, **kwargs):
        with held(path, **kwargs):
            yield
        raise OSError('unlock failed')

    if stage == 'lock_release':
        monkeypatch.setattr(path_lock, 'serialized_path', failing_unlock)
    else:
        monkeypatch.setattr('daecore.operations.context.diagnostic_log_write', failing_lease)
    assert event_log.append_event(tmp_path / 'mcp_events.jsonl', 'read_audit', 'info', tool='recall',
                                  outcome='completed', requester='unknown', duration_ms=1.0) is False
    assert (tmp_path / 'mcp_events.jsonl').exists() is (stage != 'admission')
    assert rolling.FAULTS.snapshot()['by_kind'] == {'event_log:write_failed': 1}


def test_query_log_validates_entries_before_append(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(tmp_path / 'queries.jsonl'))
    _pin_telemetry_key()

    from daecore.observability import query_log

    entry_id = query_log.append_recall(
        tool='prepare_brief',
        query='event schema drift',
        results=[],
        duration_ms=3,
        max_results=5,
        agent_runtime='codex-cli',
        agent_session='sess-1',
        channel_status=channel_status(),
    )

    assert entry_id is not None
    rows = _rows(tmp_path / 'queries.jsonl')
    assert rows[0]['tool'] == 'prepare_brief'
    assert rows[0]['chunks'] == []
    assert rows[0]['result_schema_version'] == 2


def test_query_schema_v2_requires_consistent_channel_dispositions() -> None:
    from daecore.observability.semconv import validate_event_record

    valid = {
        'id': 'q-1',
        'ts': '2026-07-28T00:00:00.000Z',
        'result_schema_version': 2,
        'tool': 'recall_risks',
        'query': 'deployment failure',
        'chunk_count': 2,
        'duration_ms': 1,
        'chunks': [
            {
                'chunk_id': 'c1',
                'source': 'docs',
                'shown': 'delivered',
            },
            {
                'chunk_id': 'm1',
                'memory_id': 'm1',
                'source': 'generated_memory',
                'shown': 'delivered',
            },
            {
                'chunk_id': 'm2',
                'memory_id': 'm2',
                'source': 'generated_memory',
                'shown': 'computed_only',
            },
        ],
        'channel_status': {
            'corpus': {
                'attempted': True,
                'delivered_rows': 1,
                'computed_only_rows': 0,
                'degraded': False,
            },
            'memory': {
                'attempted': True,
                'delivered_rows': 1,
                'computed_only_rows': 1,
                'degraded': False,
            },
        },
    }

    assert validate_event_record('queries', valid) == []

    invalid = {
        **valid,
        'chunk_count': 3,
        'channel_status': {
            **valid['channel_status'],
            'memory': {
                **valid['channel_status']['memory'],
                'computed_only_rows': 0,
            },
        },
    }
    assert [
        (issue.code, issue.field)
        for issue in validate_event_record('queries', invalid)
    ] == [
        ('count_mismatch', 'chunk_count'),
        ('count_mismatch', 'channel_status.memory.computed_only_rows'),
    ]
    # Another version's record follows its own rules: newer or older, it is not checked.
    for version in (1, 3):
        assert validate_event_record('queries', {**invalid, 'result_schema_version': version}) == []


def test_query_schema_v2_rejects_missing_channel_status_and_ambiguous_rows() -> None:
    from daecore.observability.semconv import validate_event_record

    issues = validate_event_record('queries', {
        'id': 'q-1',
        'ts': '2026-07-28T00:00:00.000Z',
        'result_schema_version': 2,
        'tool': 'recall_memory',
        'query': 'deployment failure',
        'chunk_count': 1,
        'duration_ms': 1,
        'chunks': [{
            'chunk_id': 'm1',
            'memory_id': 'm1',
            'source': 'generated_memory',
        }],
    })

    assert [(issue.code, issue.field) for issue in issues] == [
        ('invalid_value', 'chunks[0].shown'),
        ('count_mismatch', 'chunk_count'),
        ('missing_field', 'channel_status'),
    ]


@pytest.mark.ci
def test_current_event_writers_pass_whole_home_verification(
    tmp_path, monkeypatch,
) -> None:
    """The CI contract is non-empty and uses the real writers and verifier."""
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setenv('DAECORE_QUERY_LOG_PATH', str(tmp_path / 'queries.jsonl'))
    _pin_telemetry_key()

    from daecore.observability.event_log import append_event, append_reindex_event
    from daecore.observability.query_log import append_recall
    from daecore.observability.semconv import verify_event_logs

    assert append_event(
        tmp_path / 'mcp_events.jsonl',
        'read_audit',
        'info',
        tool='recall',
        records_read=1,
        duration_ms=2.0,
    )
    assert append_recall(
        tool='recall',
        query='current event contract',
        results=[],
        duration_ms=3,
        max_results=5,
        agent_runtime='contract-test',
        agent_session='session-1',
        channel_status=channel_status(),
    )
    assert append_reindex_event(
        'watcher_failed',
        'error',
        inserted=0,
        deleted=0,
        unchanged=0,
        chunk_count=0,
        error='contract probe',
    )

    report = verify_event_logs(tmp_path)

    assert report.ok, report.issues
    assert report.files_checked == 3
    assert report.records_checked == 3


def test_verify_event_logs_reports_unknown_and_invalid_rows(tmp_path) -> None:
    from daecore.observability.semconv import verify_event_logs

    (tmp_path / 'mcp_events.jsonl').write_text(
        json.dumps({
            'timestamp': '2026-05-26T00:00:00+00:00',
            'kind': 'read_audit_typo',
            'level': 'info',
        }) + '\n',
        encoding='utf-8',
    )
    (tmp_path / 'queries.jsonl').write_text(
        _sealed_line({
            'id': 'q-1',
            'ts': '2026-05-26T00:00:00.000Z',
            'tool': 'prepare_brief',
            'query': 'missing chunks',
            'chunk_count': 0,
            'duration_ms': 1,
        }),
        encoding='utf-8',
    )

    report = verify_event_logs(tmp_path)

    assert not report.ok
    assert report.records_checked == 2
    assert {issue.code for issue in report.issues} == {
        'unknown_event_name',
        'missing_field',
    }
    assert {issue.file for issue in report.issues} == {
        'mcp_events.jsonl',
        'queries.jsonl',
    }


def test_verify_event_logs_flags_unreadable_sealed_telemetry(tmp_path) -> None:
    """Plaintext in a sealed log is unreadable evidence, never quietly parsed;
    a missing key reports the whole file as unverified rather than invalid."""
    from daecore.observability.semconv import verify_event_logs
    from daecore.observability.telemetry_seal import configure_telemetry_key

    _pin_telemetry_key()
    (tmp_path / 'queries.jsonl').write_text(
        json.dumps({'id': 'q-plaintext'}) + '\n',
        encoding='utf-8',
    )

    report = verify_event_logs(tmp_path)
    assert {issue.code for issue in report.issues} == {'unreadable_sealed_line'}

    configure_telemetry_key(None)
    report = verify_event_logs(tmp_path)
    assert {issue.code for issue in report.issues} == {'telemetry_key_unavailable'}
    assert report.records_checked == 0


def test_verify_event_logs_checks_rotated_segments(tmp_path) -> None:
    from daecore.observability.semconv import verify_event_logs

    (tmp_path / 'mcp_events.jsonl').write_text(
        json.dumps({
            'timestamp': '2026-07-28T00:00:01Z',
            'kind': 'read_audit',
            'level': 'info',
        }) + '\n',
        encoding='utf-8',
    )
    (tmp_path / 'mcp_events.jsonl.1').write_text(
        '{not-json}\n',
        encoding='utf-8',
    )

    report = verify_event_logs(tmp_path)

    assert report.files_checked == 2
    assert report.records_checked == 2
    assert [(issue.code, issue.file, issue.line) for issue in report.issues] == [
        ('invalid_json', 'mcp_events.jsonl.1', 1),
    ]


def test_runtime_validation_rejects_retired_upgrade_name_even_before_cutover() -> None:
    from daecore.observability.semconv import validate_event_record

    issues = validate_event_record('daemon_events', {
        'timestamp': '2026-07-09T01:17:56Z',
        'kind': 'upgrade.installed',
        'level': 'info',
        'target_version': '0.1.0',
        'target_dir': '/opt/daecore/0.1.0',
    })

    assert [(issue.code, issue.event_name) for issue in issues] == [
        ('unknown_event_name', 'upgrade.installed'),
    ]


def test_verify_event_logs_rejects_retired_upgrade_history(tmp_path) -> None:
    from daecore.observability.semconv import verify_event_logs

    (tmp_path / 'daemon_events.jsonl').write_text(
        json.dumps({
            'timestamp': '2026-07-09T01:17:56Z',
            'kind': 'upgrade.installed',
            'level': 'info',
            'target_version': '0.1.0',
            'target_dir': '/opt/daecore/0.1.0',
        }) + '\n',
        encoding='utf-8',
    )

    report = verify_event_logs(tmp_path)

    assert [(issue.code, issue.event_name) for issue in report.issues] == [
        ('unknown_event_name', 'upgrade.installed'),
    ]


def test_retained_worker_busy_events_still_pass_log_verification(tmp_path):
    from daecore.observability.semconv import verify_event_logs

    row = {'timestamp': '2026-10-29T00:00:00Z', 'kind': 'mcp_tool_busy', 'level': 'error',
           'tool': 'recall', 'client_id': 'previous-runtime', 'active_timed_workers': 4}
    (tmp_path / 'mcp_events.jsonl.1').write_text(json.dumps(row) + '\n', encoding='utf-8')
    report = verify_event_logs(tmp_path)
    assert report.ok and report.records_checked == 1


def test_a_line_nested_too_deeply_to_decode_is_reported_and_the_next_one_still_checked(tmp_path):
    from daecore.observability.semconv import verify_event_logs
    from tests._helpers.deep_json import undecodable_nesting

    deep = '{"kind": "lifecycle.started", "x": ' + undecodable_nesting() + '}'
    row = {'timestamp': '2026-11-12T00:00:00Z', 'kind': 'code_references.round_unfinished', 'level': 'info',
           'reason': 'cancelled'}
    (tmp_path / 'daemon_events.jsonl').write_text(deep + '\n' + json.dumps(row) + '\n', encoding='utf-8')
    report = verify_event_logs(tmp_path)
    assert [(issue.code, issue.line) for issue in report.issues] == [('invalid_json', 1)]
    assert report.records_checked == 2


def test_retained_code_reference_project_notices_still_pass_log_verification(tmp_path):
    from daecore.observability.semconv import verify_event_logs

    # An earlier release wrote one of these for each project a check could not check.
    row = {'timestamp': '2026-11-12T00:00:00Z', 'kind': 'code_references.workspace_unjudged', 'level': 'warn',
           'workspace_id': 'ws-away', 'reason': 'scan_incomplete', 'detail': 'TraversalIncompleteError'}
    (tmp_path / 'daemon_events.jsonl.1').write_text(json.dumps(row) + '\n', encoding='utf-8')
    report = verify_event_logs(tmp_path)
    assert report.ok and report.records_checked == 1
