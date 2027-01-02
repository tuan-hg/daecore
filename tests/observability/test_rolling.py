"""The rolling windows health summarizes stay bounded and content-free."""
from __future__ import annotations

from daecore.observability import rolling


def test_a_window_keeps_only_the_last_thousand_records():
    window = rolling.RollingWindow()
    for index in range(rolling.WINDOW + 5):
        window.record(outcome='completed' if index % 2 else 'error:x', duration_ms=float(index))
    snapshot = window.snapshot()
    assert snapshot['window'] == rolling.WINDOW and snapshot['count'] == rolling.WINDOW
    assert window.entries()[0]['duration_ms'] == 5.0, 'the oldest five records were dropped'
    assert snapshot['by_outcome'] == {'completed': rolling.WINDOW // 2, 'error:x': rolling.WINDOW // 2}
    assert snapshot['p50_ms'] == 504.0 and snapshot['p95_ms'] == 954.0


def test_nearest_rank_percentiles_at_small_window_boundaries():
    def snapshot(durations):
        window = rolling.RollingWindow(capacity=len(durations))
        for duration in durations:
            window.record(outcome='served', duration_ms=duration)
        return window.snapshot()

    assert snapshot(range(1, 21))['p95_ms'] == 19
    assert snapshot([10, 20])['p50_ms'] == 10
    assert snapshot([10])['p95_ms'] == 10


def test_percentiles_ignore_records_without_a_duration():
    window = rolling.RollingWindow(capacity=10)
    window.record(outcome='served', duration_ms=None)
    window.record(outcome='served', duration_ms=12.34)
    snapshot = window.snapshot()
    assert snapshot['count'] == 2 and snapshot['p50_ms'] == 12.3 and snapshot['p95_ms'] == 12.3
    assert rolling.RollingWindow().snapshot()['p50_ms'] is None


def test_recall_records_carry_codes_counts_and_stage_timings_only(monkeypatch):
    monkeypatch.setattr(rolling, 'RECALLS', rolling.RollingWindow())
    rolling.record_recall(state='served', selection='confident', depth=3, duration_ms=41.26,
                          stages={'dense_ms': 10.04, 'rerank_ms': 20.0, 'candidates': 50, 'label': 'not-a-timing'})
    (entry,) = rolling.RECALLS.entries()
    assert set(entry) == {'at', 'state', 'selection', 'depth', 'duration_ms', 'stage_dense_ms', 'stage_rerank_ms'}
    assert entry['duration_ms'] == 41.3 and entry['stage_dense_ms'] == 10.0
    assert rolling.health_windows()['recalls']['stages']['dense'] == {'p50_ms': 10.0, 'p95_ms': 10.0}


def test_fault_window_forgets_faults_older_than_a_day(monkeypatch):
    faults = rolling.FaultWindow()
    now = {'value': 1_000_000.0}
    monkeypatch.setattr(rolling.time, 'time', lambda: now['value'])
    faults.record('rerank:timeout')
    now['value'] += rolling.FAULT_WINDOW_SECONDS + 1
    faults.record('index:integrity')
    snapshot = faults.snapshot()
    assert snapshot == {'window_seconds': rolling.FAULT_WINDOW_SECONDS, 'count': 1,
                        'by_kind': {'index:integrity': 1}, 'last_at': now['value'],
                        'capacity': rolling.WINDOW, 'complete': True}


def test_attempt_history_and_daily_faults_keep_their_distinct_windows(monkeypatch):
    now = [1_000_000.0]
    monkeypatch.setattr(rolling.time, 'time', lambda: now[0])
    monkeypatch.setattr(rolling, 'RERANK_ATTEMPTS', rolling.RollingWindow())
    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())
    rolling.record_rerank_attempt('rerank-failed')
    rolling.record_rerank_attempt('rerank-failed')
    now[0] += rolling.FAULT_WINDOW_SECONDS + 1
    assert rolling.FAULTS.snapshot()['count'] == 0
    attempts = rolling.health_windows()['rerank_attempts']
    assert attempts['window'] == 1000 and attempts['count'] == 2
    assert attempts['objective']['breached'], 'low traffic must not erase the last-attempts objective'


def test_fault_count_names_incomplete_coverage_until_dropped_faults_expire(monkeypatch):
    faults = rolling.FaultWindow()
    now = {'value': 1_000_000.0}
    monkeypatch.setattr(rolling.time, 'time', lambda: now['value'])
    for _ in range(rolling.WINDOW + 1):
        faults.record('index:unavailable')
    snapshot = faults.snapshot()
    assert snapshot['count'] == rolling.WINDOW and snapshot['complete'] is False
    now['value'] += rolling.FAULT_WINDOW_SECONDS + 1
    assert faults.snapshot()['complete'] is True and faults.snapshot()['count'] == 0


def test_all_health_groupings_use_the_same_captured_calls(monkeypatch):
    class AdvancingWindow(rolling.RollingWindow):
        def entries(self):
            rows = super().entries()
            self.record(tool='recall', outcome='completed', state='served', selection='confident',
                        duration_ms=1., stage_dense_ms=1.)
            return rows

    monkeypatch.setattr(rolling, 'MCP_CALLS', AdvancingWindow())
    monkeypatch.setattr(rolling, 'RECALLS', AdvancingWindow())
    windows = rolling.health_windows()
    for name, fields in (('mcp_calls', ('by_tool', 'by_outcome')), ('recalls', ('by_state', 'by_selection'))):
        assert windows[name]['count'] == 0
        assert all(windows[name][field] == {} for field in fields)
    assert windows['recalls']['stages'] == {}


def test_a_degraded_rerank_attempt_is_also_a_fault(monkeypatch):
    monkeypatch.setattr(rolling, 'RERANK_ATTEMPTS', rolling.RollingWindow())
    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())
    rolling.record_rerank_attempt('served', 30.0)
    rolling.record_rerank_attempt('served', 31.0)
    rolling.record_rerank_attempt('rerank-timeout', None)
    windows = rolling.health_windows()
    assert windows['rerank_attempts']['by_outcome'] == {'rerank-timeout': 1, 'served': 2}
    assert windows['rerank_attempts']['degraded'] == 1
    assert windows['rerank_attempts']['objective'] == {'max_degraded_per_window': 1, 'breached': False}
    assert rolling.FAULTS.snapshot()['by_kind'] == {'rerank:rerank-timeout': 1}
    rolling.record_rerank_attempt('rerank-failed', None)
    assert rolling.health_windows()['rerank_attempts']['objective']['breached'] is True


def test_health_windows_report_calls_by_tool_and_outcome(monkeypatch):
    monkeypatch.setattr(rolling, 'MCP_CALLS', rolling.RollingWindow())
    rolling.record_mcp_call('recall', 'completed', 100.0)
    rolling.record_mcp_call('remember', 'refused:invalid_request', 2.0)
    windows = rolling.health_windows()
    assert set(windows) == {'mcp_calls', 'recalls', 'rerank_attempts', 'write_attribution', 'background_model_holds',
                            'store_lease_holds'}
    assert windows['mcp_calls']['by_tool'] == {'recall': 1, 'remember': 1}
    assert windows['mcp_calls']['by_outcome'] == {'completed': 1, 'refused:invalid_request': 1}
    assert windows['mcp_calls']['count'] == 2


def test_store_lease_holds_are_summarized_by_operation_with_each_longest(monkeypatch):
    monkeypatch.setattr(rolling, 'STORE_LEASE_HOLDS', rolling.RollingWindow())
    rolling.record_store_lease_hold('remember', 0.25)
    rolling.record_store_lease_hold('remember', 0.5)
    rolling.record_store_lease_hold('name observation', 2.0)

    holds = rolling.health_windows()['store_lease_holds']

    assert holds['by_operation'] == {'name observation': 1, 'remember': 2}
    assert holds['longest_ms'] == {'name observation': 2000.0, 'remember': 500.0}


def test_served_attempts_are_not_degraded_and_a_failed_one_is(monkeypatch):
    monkeypatch.setattr(rolling, 'RERANK_ATTEMPTS', rolling.RollingWindow())
    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())
    rolling.record_rerank_attempt('served', 30.0)
    rolling.record_rerank_attempt('cached', 1.0)
    snapshot = rolling.RERANK_ATTEMPTS.snapshot()
    assert snapshot['count'] == 2
    assert rolling.rerank_degraded_count(snapshot) == 0
    assert rolling.health_windows()['rerank_attempts']['objective']['breached'] is False
    assert rolling.FAULTS.snapshot()['count'] == 0
    rolling.record_rerank_attempt('rerank-failed', None)
    assert rolling.rerank_degraded_count(rolling.RERANK_ATTEMPTS.snapshot()) == 1


def test_temporary_gpu_pressure_remains_degraded_without_becoming_a_provider_fault(monkeypatch):
    from daecore.inference.failures import TEMPORARY_ACCELERATOR_CODES

    monkeypatch.setattr(rolling, 'RERANK_ATTEMPTS', rolling.RollingWindow())
    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())
    for code in TEMPORARY_ACCELERATOR_CODES:
        rolling.record_rerank_attempt(code, 2., provider_fault=False)
    assert rolling.rerank_degraded_count(rolling.RERANK_ATTEMPTS.snapshot()) == len(TEMPORARY_ACCELERATOR_CODES)
    assert rolling.FAULTS.snapshot()['count'] == 0
    rolling.record_rerank_attempt('gpu_execution_timeout', 30.)
    assert rolling.FAULTS.snapshot()['by_kind'] == {'rerank:gpu_execution_timeout': 1}


def test_reranks_a_slow_device_cut_short_are_counted_but_never_degraded(monkeypatch):
    """A laptop that reranks only its top candidates, or none, on every search would otherwise keep health
    at recent degradation, advising Doctor for a model that is not failing."""
    from daecore.retrieval.reranking import RERANK_TIME_LIMITED

    monkeypatch.setattr(rolling, 'RERANK_ATTEMPTS', rolling.RollingWindow())
    monkeypatch.setattr(rolling, 'FAULTS', rolling.FaultWindow())
    for outcome in ('partial', RERANK_TIME_LIMITED, RERANK_TIME_LIMITED):
        rolling.record_rerank_attempt(outcome, 29000., provider_fault=False)
    snapshot = rolling.RERANK_ATTEMPTS.snapshot()
    assert snapshot['by_outcome'] == {'partial': 1, RERANK_TIME_LIMITED: 2}
    assert rolling.rerank_degraded_count(snapshot) == 0
    assert rolling.health_windows()['rerank_attempts']['objective']['breached'] is False
    assert rolling.FAULTS.snapshot()['count'] == 0


def test_write_attributions_count_each_host_by_where_its_model_came_from(monkeypatch):
    monkeypatch.setattr(rolling, 'WRITE_ATTRIBUTIONS', rolling.RollingWindow(capacity=3))
    for client, source in (('claude-code', 'caller_declared'), ('codex-mcp-client', 'host_reported'),
                           ('codex-mcp-client', 'host_reported'), ('codex-mcp-client', 'caller_declared')):
        rolling.record_write_attribution(client, source)
    window = rolling.health_windows()['write_attribution']
    # The window keeps the last three writes.
    assert window == {'window': 3, 'count': 3, 'by_client': {
        'codex-mcp-client': {'caller_declared': 1, 'host_reported': 2}}}


def test_searches_that_run_out_of_time_in_a_row_repeat_until_one_answers_or_half_an_hour_passes(monkeypatch):
    now = {'value': 1_000_000.0}
    monkeypatch.setattr(rolling.time, 'time', lambda: now['value'])
    assert rolling.search_timeouts() == {'count': 0, 'repeating': False}
    rolling.record_search_timeout({'reranking_ms': 900.0, 'search_ms': 50.0, 'other_ms': 10.0})
    assert rolling.search_timeouts() == {'count': 1, 'repeating': False, 'last_at': now['value'],
                                         'stage': 'reranking'}
    # Unnamed work that took longer than every measured step names no step.
    rolling.record_search_timeout({'model_queue_wait_ms': 500.0, 'work_ms': 300.0, 'other_ms': 400.0})
    window = rolling.search_timeouts()
    assert (window['count'], window['repeating'], window['stage']) == (2, True, None)
    assert rolling.describe_search_timeouts(window) == '2 searches in a row ran out of time in the last 30 minutes'
    rolling.record_search_timeout({'model_queue_wait_ms': 700.0})
    assert rolling.describe_search_timeouts(rolling.search_timeouts()) == (
        '3 searches in a row ran out of time in the last 30 minutes, the last spending most of its time waiting for '
        'a model')
    rolling.record_search_answered()
    assert rolling.search_timeouts() == {'count': 0, 'repeating': False}
    rolling.record_search_timeout(None)
    now['value'] += rolling.TimeoutStreak.seconds + 1
    rolling.record_search_timeout({'search_ms': 5.0})
    assert rolling.search_timeouts()['count'] == 1, 'a timeout older than half an hour no longer counts'
