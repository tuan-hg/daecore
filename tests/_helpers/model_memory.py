"""What the user-wide memory ledger shows model sessions holding."""
from __future__ import annotations

import time


def held_sessions():
    """Each model session the ledger shows held, as ``(process id, session)``."""
    from daecore.inference.memory_budget import MEMORY_BUDGET

    return {(owner['identity'][0], session) for device in MEMORY_BUDGET.snapshot()['devices'].values()
            for owner in device['owners'].values() for session in owner['models']}


def wait_until_released(sessions, seconds=10.):
    """Wait for a worker to run the queued release of ``sessions``, which no later model work drives."""
    deadline = time.monotonic() + seconds
    while remaining := sessions & held_sessions():
        assert time.monotonic() < deadline, f'the worker still holds {sorted(remaining)}'
        time.sleep(.05)
