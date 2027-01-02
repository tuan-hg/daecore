"""The real tool guard carries timing through its worker into health and the call's record."""
import time

import pytest

from daecore.observability import rolling
from daecore.retrieval.searcher import query_variant_pairs
from daecore.server.tool_calls import mcp_tool_guard
from daecore.server.tool_calls.audit import call_audit
from daecore.storage.database import ReadPool


def test_guard_records_real_embedding_and_reader_phases(monkeypatch):
    from daecore.stage_timings import stage

    monkeypatch.setattr(rolling, 'MCP_CALLS', rolling.RollingWindow())

    class Model:
        def embed(self, texts, *, input_role):
            assert input_role == 'query'
            with stage('model_queue_wait'):
                time.sleep(.002)
            return [[1., 0.] for _ in texts]

    class Reader:
        def close(self):
            pass

    pool = ReadPool(Reader)

    @mcp_tool_guard('health')
    def call():
        time.sleep(.002)
        with pool.acquire():
            return query_variant_pairs(Model(), 'cache behavior')

    try:
        with call_audit('health', None) as audit:
            assert call() == [('cache behavior', [1., 0.])]
    finally:
        pool.close()
    (row,) = rolling.MCP_CALLS.entries()
    assert row['stage_query_embedding_ms'] >= 0
    assert row['stage_model_queue_wait_ms'] >= 1
    assert row['stage_worker_wait_ms'] >= 0
    assert row['stage_reader_wait_ms'] >= 0
    # The gates before the tool and the tool's own work have names of their own.
    assert row['stage_admission_ms'] > 0
    assert row['stage_work_ms'] >= 1
    assert sum(value for key, value in row.items() if key.startswith('stage_')) == pytest.approx(
        row['duration_ms'], abs=.5)
    health = rolling.health_windows()['mcp_calls']['stages_by_tool']['health']
    assert health['model_queue_wait']['p50_ms'] == row['stage_model_queue_wait_ms']
    assert audit.facts['call_stages']['work_ms'] == row['stage_work_ms']
    assert {'call_ms', 'service_ms'} <= set(audit.facts['processor']) <= {'call_ms', 'service_ms', 'computer_percent'}
