"""Concurrency guards on server-shared state.

The MCP server runs tool calls on up to four concurrent worker threads
(``tool_runtime``'s timed-worker slots), so the result cache, its mtime
watermark, and the one-shot accelerator probe are all genuinely shared
state. These tests pin the guard contracts deterministically — no timing
races, only barrier/event-sequenced interleavings.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.server import cache as server_cache  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_cache(monkeypatch):
    monkeypatch.setenv('DAECORE_RESULT_CACHE', '1')
    server_cache.clear()
    server_cache.set_index_mtime(0.0)
    yield
    server_cache.clear()
    server_cache.set_index_mtime(0.0)


def test_advanced_watermark_is_not_regressed_by_get(tmp_path):
    # Kills the shadow-watermark defect class: an out-of-band watermark
    # advance (refresh_archive / watcher) must survive a subsequent get —
    # the old server.__init__ round-trip stomped it with a stale module
    # copy, spuriously clearing the cache on the next read.
    index = tmp_path / 'index.db'
    index.write_bytes(b'x')  # real file; its mtime is "old" vs the watermark

    key = ('t', 'q', 0.0, 1)
    server_cache.put(key, 'BODY', 1)
    advanced = index.stat().st_mtime + 10_000.0
    server_cache.set_index_mtime(advanced)

    # get() must neither regress the watermark nor clear the entry: the
    # file's mtime is BELOW the advanced watermark, so nothing is stale.
    assert server_cache.get(key, index) == ('BODY', 1, None)
    assert server_cache.index_mtime() == advanced


def test_newer_index_mtime_still_invalidates(tmp_path):
    # The companion direction: a file mtime ABOVE the watermark clears the
    # cache and adopts the new watermark (kills a `>` -> `<` flip in the
    # locked compare and a set-without-clear mutant).
    index = tmp_path / 'index.db'
    index.write_bytes(b'x')

    key = ('t', 'q', 0.0, 1)
    server_cache.put(key, 'STALE', 1)
    server_cache.set_index_mtime(index.stat().st_mtime - 10_000.0)

    assert server_cache.get(key, index) is None  # cleared as stale
    assert server_cache.index_mtime() == index.stat().st_mtime


def test_accelerator_probe_runs_once_under_contention(monkeypatch):
    # Kills the check-then-set race in _accelerator_info_cached: two threads
    # entering before DONE is set must yield exactly ONE detection probe
    # (the probe spawns subprocesses; a duplicate stalls /health polling).
    from daecore.inference import accelerator as accel_mod
    from daecore.server import transport as server_daemon

    monkeypatch.setattr(server_daemon, '_ACCEL_INFO_CACHE', None)
    monkeypatch.setattr(server_daemon, '_ACCEL_INFO_DONE', False)

    calls: list[float] = []
    first_inside = threading.Event()

    class _Status:
        accelerated_providers = ('DmlExecutionProvider',)

    def slow_detect():
        calls.append(time.monotonic())
        first_inside.set()
        time.sleep(0.15)  # hold the winner inside long enough to overlap
        return _Status()

    monkeypatch.setattr(accel_mod, 'detect_accelerator_status', slow_detect)

    results: list[dict | None] = []

    def worker():
        results.append(server_daemon._accelerator_info_cached())

    t1 = threading.Thread(target=worker)
    t1.start()
    assert first_inside.wait(timeout=5.0), 'first probe never started'
    t2 = threading.Thread(target=worker)  # enters while t1 is mid-probe
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert len(calls) == 1, f'probe ran {len(calls)} times; must run once'
    assert results[0] == results[1] == {
        'providers': ['DmlExecutionProvider'], 'label': 'DirectML',
    }


def test_cache_ops_hold_shape_under_two_writers():
    # Gross-corruption smoke for the lock: two writers hammering put/get/
    # clear must never raise and must leave the LRU within its bound. (A
    # deterministic per-interleaving oracle is not constructible here; this
    # catches lock-removal-grade breakage, not subtle orderings.)
    errors: list[BaseException] = []

    def hammer(tag: str):
        try:
            for i in range(300):
                server_cache.put((tag, i % 40), f'{tag}{i}', i)
                server_cache.get((tag, (i + 7) % 40), 'no-such-index-path')
                if i % 97 == 0:
                    server_cache.clear()
        except BaseException as exc:  # noqa: BLE001 — capture for assertion
            errors.append(exc)

    threads = [threading.Thread(target=hammer, args=(t,)) for t in ('a', 'b')]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30.0)

    assert not errors, f'cache ops raised under contention: {errors!r}'
    assert len(server_cache._RESULT_CACHE) <= server_cache.CACHE_MAX
