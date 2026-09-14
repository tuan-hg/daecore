"""Acceptance proof for suite-wide shutdown of owned serving workers.

Deliberately a NON-server directory: the quiesce used to be scoped to
``tests/server/conftest.py``; these tests prove the root-conftest fixture
(a) applies outside ``tests/server`` and (b) tears down BEFORE the root
environment restoration, so a late worker resolves the sandbox it was
spawned under, never the restored environment or a later test's sandbox.

Mechanism: the worker sleeps briefly after the test body ends and then reads
the environment. Environment-fixture teardown itself is near-instant, so
without a blocking join ordered before it, the worker would observe
post-restore values; with the quiesce ordered correctly, the join holds
teardown open inside the sandbox until the worker has recorded it.
"""
from __future__ import annotations

import os
import threading
import time

_RECORDS: list[tuple[str | None, str | None, dict]] = []


def test_spawn_abandoned_writer_under_sandbox():
    seen: dict = {}
    gate = threading.Event()

    def _worker() -> None:
        gate.wait(timeout=10)
        time.sleep(0.2)
        seen['userprofile'] = os.environ.get('USERPROFILE')
        seen['home'] = os.environ.get('HOME')

    from daecore.server.lifecycle import get_context

    get_context().run_background('daecore-rebuild-quiesce-proof', _worker)
    _RECORDS.append(
        (os.environ.get('USERPROFILE'), os.environ.get('HOME'), seen),
    )
    gate.set()
    # No join here on purpose: the worker outlives the test body and must be
    # joined by the root quiesce fixture during teardown.


def test_worker_finished_inside_its_own_sandbox():
    sandbox_userprofile, sandbox_home, seen = _RECORDS[-1]
    assert not any(
        t.name == 'daecore-rebuild-quiesce-proof' for t in threading.enumerate()
    ), 'quiesce fixture failed to join the abandoned worker'
    assert seen.get('userprofile') == sandbox_userprofile
    assert seen.get('home') == sandbox_home
