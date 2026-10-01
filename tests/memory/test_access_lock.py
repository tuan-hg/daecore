"""The advertised store lease timeout also bounds same-process contention."""
from __future__ import annotations

import threading
import time

import pytest

from daecore.memory.canonical.access_lock import StoreAccessBusyError, store_access


def test_nonblocking_store_access_does_not_wait_for_another_thread(tmp_path):
    entered = threading.Event()
    finish = threading.Event()

    def writer():
        with store_access(tmp_path, operation='writer'):
            entered.set()
            finish.wait(5)

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        assert entered.wait(2)
        started = time.monotonic()
        with pytest.raises(StoreAccessBusyError, match='another thread'):
            with store_access(tmp_path, operation='cleanup', timeout_seconds=0):
                pytest.fail('a contended cleanup acquired the writer lease')
        assert time.monotonic() - started < 0.5
    finally:
        finish.set()
        thread.join(2)
    assert not thread.is_alive()
    with store_access(tmp_path, operation='outer', timeout_seconds=0):
        with store_access(tmp_path, operation='nested', timeout_seconds=0):
            pass
