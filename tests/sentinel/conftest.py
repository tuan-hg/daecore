"""Dir-boundary isolation for sentinel tests.

The sentinel lifecycle module resolves the user-scope disable sentinel
under ``DAECORE_HOME`` (falling back to the real ``~/.daecore``). A test
that forgets to redirect that env var would create/delete a sentinel in
the operator's live install. Per-test discipline is fragile — one missed
redirect pollutes the real home. This autouse fixture redirects every
sentinel test at the directory boundary and asserts the redirect took
hold, so the failure mode surfaces as a test error rather than as live
state damage.
"""
from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_daecore_home(checked_daecore_home):
    return checked_daecore_home
