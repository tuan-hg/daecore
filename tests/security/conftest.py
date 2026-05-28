"""Dir-boundary isolation for security tests.

The keystore module resolves the DPAPI sealed-file path under ``DAECORE_HOME``
(via ``daecore.paths.home()``). A test that forgets to redirect that env var
would create/delete sealed files in the operator's live ``~/.daecore/.keystore``
tree. Per-test discipline is fragile — one missed redirect touches the real
home. This autouse fixture redirects every security test at the directory
boundary and asserts the redirect took hold, so the failure mode surfaces as a
test error rather than as live state damage.

OS-keychain isolation: ``keychain_common.resolve_key`` calls
``keyring.set_password`` which writes to the real Windows Credential Manager
regardless of ``DAECORE_HOME``. Tests in this directory MUST NOT call
``resolve_key()`` without either ``prefer_machine_derived=True`` or an
injected ``fake_keyring`` fixture (see ``test_keychain_backends.py``). The
``DAECORE_HOME`` redirect here covers sealed-file paths only; it does not
stub the OS keyring.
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
