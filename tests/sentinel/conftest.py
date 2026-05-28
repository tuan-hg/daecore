"""Dir-boundary isolation for sentinel tests.

The sentinel lifecycle module resolves the user-scope disable sentinel
under ``DAECORE_HOME`` (falling back to the real ``~/.daecore``). A test
that forgets to redirect that env var would create/delete a sentinel in
the operator's live install. Per-test discipline is fragile — one missed
redirect pollutes the real home. This autouse fixture redirects every
sentinel test at the directory boundary and asserts the redirect took
hold, so the failure mode surfaces as a test error rather than as live
state damage.

The assertion is the load-bearing part: if a future refactor makes
``paths.home()`` cache its result at import time (defeating the env
redirect), this fixture fails loud instead of silently writing to the
real home.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import paths  # noqa: E402  (after sys.path bootstrap)


@pytest.fixture(autouse=True)
def _isolate_daecore_home(monkeypatch, tmp_path):
    """Redirect DAECORE_HOME to a per-test tmp dir and prove it stuck.

    Autouse fixtures fire around ``unittest.TestCase`` methods even though
    those methods cannot take funcargs, so this protects every test in the
    package without per-test opt-in.
    """
    home = tmp_path / 'daecore_home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    resolved = paths.home()
    assert paths.paths_equal(resolved, home), (
        f'DAECORE_HOME isolation failed: paths.home() resolved to {resolved!r}, '
        f'expected {home!r}. A test would have touched the live install.'
    )
    yield home
