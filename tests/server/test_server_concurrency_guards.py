"""Concurrency guards on server-shared state.

The MCP server runs tool calls on up to four concurrent worker threads
(``tool_runtime``'s timed-worker slots), so the one-shot accelerator probe is
genuinely shared state. This pins the guard contract deterministically — no
timing races, only barrier/event-sequenced interleavings.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

from daecore.server import health as server_health

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_accelerator_probe_runs_once_under_contention(monkeypatch):
    # Kills the check-then-set race in accelerator_info_cached: two threads
    # entering before DONE is set must yield exactly ONE detection probe
    # (the probe spawns subprocesses; a duplicate stalls /health polling).
    from daecore.inference import accelerator as accel_mod

    monkeypatch.setattr(server_health, '_ACCEL_INFO_CACHE', None)
    monkeypatch.setattr(server_health, '_ACCEL_INFO_DONE', False)

    calls: list[float] = []
    first_inside = threading.Event()

    class _Status:
        accelerated_providers = ('WebGpuExecutionProvider',)
        gpu_hardware_detail = 'AMD Radeon'

    def slow_detect():
        calls.append(time.monotonic())
        first_inside.set()
        time.sleep(0.15)  # hold the winner inside long enough to overlap
        return _Status()

    monkeypatch.setattr(accel_mod, 'detect_accelerator_status', slow_detect)

    results: list[dict | None] = []

    def worker():
        results.append(server_health.accelerator_info_cached())

    t1 = threading.Thread(target=worker)
    t1.start()
    assert first_inside.wait(timeout=5.0), 'first probe never started'
    t2 = threading.Thread(target=worker)  # enters while t1 is mid-probe
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert len(calls) == 1, f'probe ran {len(calls)} times; must run once'
    assert results[0] == results[1] == {
        'providers': ['WebGpuExecutionProvider'], 'label': 'Vulkan', 'device': 'AMD Radeon',
    }
