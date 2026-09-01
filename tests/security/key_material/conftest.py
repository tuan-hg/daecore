"""Isolation for key-material tests.

Two live surfaces have to be redirected, not just one:

``DAECORE_HOME``
    The sealed-file provider and both custody records resolve under it. A test
    that forgot the redirect would create or delete key material in the
    operator's real ``~/.daecore/.keystore``.

the OS credential store
    ``keyring`` writes to the real Windows Credential Manager (or Keychain, or
    Secret Service) regardless of ``DAECORE_HOME``. Every test that can reach
    that adapter must take :func:`fake_keyring`.

Both redirects are asserted rather than assumed, so a broken fixture surfaces
as a test error instead of as damage to the live installation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore import paths  # noqa: E402  (after sys.path bootstrap)


@pytest.fixture(autouse=True)
def isolated_home(monkeypatch, tmp_path):
    """Redirect ``DAECORE_HOME`` to a per-test directory and prove it stuck."""
    home = tmp_path / 'daecore_home'
    home.mkdir()
    monkeypatch.setenv('DAECORE_HOME', str(home))
    monkeypatch.delenv('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', raising=False)
    resolved = paths.home()
    assert paths.paths_equal(resolved, home), (
        f'DAECORE_HOME isolation failed: paths.home() resolved to {resolved!r}, '
        f'expected {home!r}. A test would have touched the live install.'
    )
    yield home


@pytest.fixture(autouse=True)
def _clear_proof_cache():
    """Drop the per-process ciphertext-proof memo between tests."""
    from daecore.security import key_material as km

    km._proved.clear()
    yield
    km._proved.clear()


class FakeKeyring:
    """An in-memory stand-in for the OS credential store."""

    def __init__(self) -> None:
        self.entries: dict[tuple[str, str], str] = {}
        self.reads: list[tuple[str, str]] = []
        self.writes: list[tuple[str, str]] = []
        self.deletes: list[tuple[str, str]] = []
        self.fail_on: set[str] = set()

    def get_password(self, service, account):
        self.reads.append((service, account))
        if 'get' in self.fail_on:
            raise RuntimeError('credential backend unavailable')
        return self.entries.get((service, account))

    def set_password(self, service, account, value):
        self.writes.append((service, account))
        if 'set' in self.fail_on:
            raise RuntimeError('credential backend refused the write')
        self.entries[(service, account)] = value

    def delete_password(self, service, account):
        self.deletes.append((service, account))
        if 'delete' in self.fail_on:
            raise RuntimeError('credential backend refused the delete')
        self.entries.pop((service, account), None)


@pytest.fixture
def fake_keyring(monkeypatch):
    """Install an in-memory credential store for the duration of one test."""
    fake = FakeKeyring()
    monkeypatch.setitem(sys.modules, 'keyring', fake)
    return fake


@pytest.fixture
def no_dpapi(monkeypatch):
    """Make the Windows sealed-storage provider report itself unusable."""
    from daecore.security.key_material import _dpapi

    monkeypatch.setattr(_dpapi, 'available', lambda: False)
    monkeypatch.setattr(_dpapi, 'get', lambda **_kwargs: None)
    monkeypatch.setattr(_dpapi, 'create', lambda **_kwargs: None)
    monkeypatch.setattr(_dpapi, 'deletion_targets', lambda **_kwargs: ())


@pytest.fixture
def keychain_only(monkeypatch, no_dpapi, fake_keyring):
    """Force the OS credential store to be the only usable provider.

    The interface binds ``provisioning_order`` at import, so the patch has to
    land on the interface's own name rather than on the registry behind it.
    """
    from daecore.security import key_material as km
    from daecore.security.key_material._registry import ProviderId

    monkeypatch.setattr(km, 'provisioning_order', lambda: (ProviderId.OS_KEYCHAIN,))
    return fake_keyring
