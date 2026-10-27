"""Q3 conformance: a saturated timed-worker pool refuses immediately.

Amended Q3 (2026-07-23) requires that when all four timed-worker slots are
occupied, the next call returns the stable busy code with ``retryable=true``
and the honest ``short_backoff`` retry class — without executing the tool,
without waiting or polling for a slot, and without consuming another
request. Maintenance/build refusals carry their own distinct retry classes
(pinned by the operation-refusal suites); this file pins the saturation leg.
"""
from __future__ import annotations

import json
import threading
import time

import pytest

from daecore.relay_support import protocol
from daecore.server import tool_codes, tool_runtime


def _events(tmp_path):
    path = tmp_path / 'mcp_events.jsonl'
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def _wait_until(predicate, *, timeout_sec: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def test_saturated_worker_pool_refuses_fast_with_the_short_backoff_class(
    monkeypatch, tmp_path,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    monkeypatch.setattr(protocol, 'TOOL_TIMEOUT_SEC', 30.0)
    release = threading.Event()
    results: list[str] = []

    def _blocked(ctx=None):
        release.wait(timeout=10.0)
        return 'ok'

    wrapped = tool_runtime.mcp_tool_guard('recall')(_blocked)
    workers = [
        threading.Thread(
            target=lambda: results.append(wrapped()),
            name=f'saturation-worker-{index}',
            daemon=True,
        )
        for index in range(4)
    ]
    try:
        for worker in workers:
            worker.start()
        assert _wait_until(
            lambda: tool_runtime._active_worker_count() == 4
        ), 'four timed workers must be active before the conformance probe'

        def _never_runs(ctx=None):
            pytest.fail('a saturated pool must refuse before executing the tool')

        probe = tool_runtime.mcp_tool_guard('browse')(_never_runs)
        with pytest.raises(tool_runtime.MCPError) as exc_info:
            probe()

        # Structural immediacy: the refusal arrived while every slot was still
        # genuinely occupied — nothing waited, polled, or reposted for a slot.
        assert not release.is_set()
        assert tool_runtime._active_worker_count() == 4

        err = exc_info.value
        assert err.code == tool_codes.MCP_TOOL_BUSY_ERROR_CODE
        assert err.message.startswith('browse did not start, so nothing was changed')
        # Four calls still inside their deadlines fill the pool: the refusal names
        # the full pool, never a timeout that did not happen.
        assert 'all 4 tool workers are in use' in err.message and 'timed out' not in err.message
        assert err.data['action_by'] == 'agent' and 'daecore restart' in err.data['action']
        assert err.data['tool'] == 'browse'
        assert err.data['retryable'] is True
        assert err.data['retry_after_class'] == 'short_backoff'
        assert err.data['active_timed_workers'] == 4
        busy_events = [ev for ev in _events(tmp_path) if ev['kind'] == 'mcp_tool_busy']
        assert len(busy_events) == 1
        assert busy_events[0]['tool'] == 'browse'
        assert 'timed-out' not in busy_events[0]['action_hint']
    finally:
        release.set()
        for worker in workers:
            worker.join(timeout=10.0)

    # The refusal consumed nothing: all four occupied calls complete normally,
    # the pool drains, and the next call executes.
    assert results == ['ok', 'ok', 'ok', 'ok']
    assert _wait_until(lambda: tool_runtime._active_worker_count() == 0)
    follow_up = tool_runtime.mcp_tool_guard('recall')(lambda ctx=None: 'after')
    assert follow_up() == 'after'
