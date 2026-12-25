"""One builder at a time holds an index."""
from __future__ import annotations

import pytest

from daecore.storage.index.generations import lease

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def test_generation_lease_covers_entire_local_lifecycle(tmp_path):
    base = tmp_path / 'index.db'

    with lease.generation_lease(base):
        with pytest.raises(lease.GenerationLeaseHeldError):
            with lease.generation_lease(base):
                pass

    with lease.generation_lease(base):
        assert lease.generation_lease_path(base).exists()


def test_a_waiting_lease_outlasts_a_short_holder_but_not_a_long_one(tmp_path):
    import threading

    base = tmp_path / 'index.db'
    held, release = threading.Event(), threading.Event()

    def hold():
        with lease.generation_lease(base):
            held.set()
            release.wait(5)

    holder = threading.Thread(target=hold)
    holder.start()
    assert held.wait(5)
    with pytest.raises(lease.GenerationLeaseHeldError):
        with lease.generation_lease(base, wait_seconds=0.1):
            pass
    threading.Timer(0.2, release.set).start()
    with lease.generation_lease(base, wait_seconds=5):
        assert not holder.is_alive() or release.is_set()
    holder.join()
