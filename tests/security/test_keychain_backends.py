"""Real round-trip tests for the OS-keychain + TPM tiers.

The security closeout replaces the earlier scaffold-era hasattr smoke tests
with substantive verification of:

  - keychain_common.resolve_key get-or-create round trip against an
    in-memory fake keyring
  - resilient None-fallback on ImportError + RuntimeError (DBus / OSError
    transport simulation)
  - sqlcipher_keystore._try_os_keychain_backend wires through to the
    platform keychain shim (returns KeystoreBackend.OS_KEYCHAIN verdict)
  - sqlcipher_keystore.resolve_key end-to-end lands on OS_KEYCHAIN
    instead of MACHINE_DERIVED when keychain is available
  - sqlcipher_keystore.resolve_key wired through to the TPM Windows
    DPAPI backend (KeystoreBackend.TPM verdict, sealed file persisted
    under tmp_path)
"""
from __future__ import annotations

import sys

import pytest

from daecore.security import (
    keychain_common,
    keychain_linux,
    keychain_macos,
    keychain_windows,
)
from daecore.security import (
    sqlcipher_keystore as sk,
)


class _FakeKeyring:
    """In-memory drop-in for the ``keyring`` library.

    Implements the two methods ``keychain_common.resolve_key`` exercises
    (``get_password`` / ``set_password``) plus optional raise hooks the
    failure-mode tests use.
    """

    def __init__(self):
        self._store: dict[tuple[str, str], str] = {}
        self.raise_on_get: Exception | None = None
        self.raise_on_set: Exception | None = None

    def get_password(self, service: str, account: str) -> str | None:
        if self.raise_on_get is not None:
            raise self.raise_on_get
        return self._store.get((service, account))

    def set_password(self, service: str, account: str, password: str) -> None:
        if self.raise_on_set is not None:
            raise self.raise_on_set
        self._store[(service, account)] = password


@pytest.fixture
def fake_keyring(monkeypatch):
    """Inject an in-memory keyring module so keychain_common round-trips
    against a deterministic store instead of the operator's real
    Credential Manager / Keychain Services / libsecret."""
    fake = _FakeKeyring()
    monkeypatch.setitem(sys.modules, "keyring", fake)
    return fake


class KeychainCommonResolveKeyTests:
    """Round-trip + ImportError fallthrough + runtime-error fallthrough."""

    def test_round_trip_returns_same_bytes_on_second_call(self, fake_keyring):
        first = keychain_common.resolve_key()
        assert first is not None
        assert first.created is True
        assert isinstance(first.key, bytes)
        assert len(first.key) == keychain_common.KEY_BYTES

        second = keychain_common.resolve_key()
        assert second is not None
        assert second.created is False
        assert second.key == first.key

    def test_returns_none_when_keyring_import_fails(self, monkeypatch):
        # `monkeypatch.setitem(sys.modules, "keyring", None)` makes
        # `import keyring` raise ModuleNotFoundError (subclass of
        # ImportError) — the documented stdlib idiom for simulating a
        # missing top-level module without touching builtins.
        monkeypatch.setitem(sys.modules, "keyring", None)
        assert keychain_common.resolve_key() is None

    def test_returns_none_when_keyring_backend_raises_dbus_like_error(self, fake_keyring):
        # Simulate libsecret/DBus transport failure on get_password —
        # narrowed-except path swallows + emits WARN log + returns None.
        fake_keyring.raise_on_get = RuntimeError("dbus connection refused")
        assert keychain_common.resolve_key() is None

        # OSError simulates lower-level transport failure (e.g. unix
        # socket missing); should also fall through cleanly.
        fake_keyring.raise_on_get = OSError("keychain transport unavailable")
        assert keychain_common.resolve_key() is None

    def test_non_narrowed_exception_propagates_instead_of_falling_through(self, fake_keyring):
        # AttributeError is NOT in the narrowed tuple (ImportError,
        # RuntimeError, OSError, ValueError) `resolve_key` catches around
        # `keyring.get_password` / `set_password` (see the docstring:
        # "Everything else is treated as a programming bug and
        # re-raised"). Sibling of the DBus/OSError fallthrough test
        # above, but for the complementary case: a programming bug must
        # raise, not be swallowed into the same silent None return.
        fake_keyring.raise_on_get = AttributeError("keyring lib: unexpected result shape")
        with pytest.raises(AttributeError, match="unexpected result shape"):
            keychain_common.resolve_key()


class SqlcipherKeystoreOsKeychainTierTests:
    """Wires through to OS_KEYCHAIN tier end-to-end."""

    def test_try_os_keychain_backend_returns_os_keychain_verdict(self, fake_keyring):
        verdict = sk._try_os_keychain_backend()
        assert verdict is not None
        assert verdict.backend is sk.KeystoreBackend.OS_KEYCHAIN
        assert verdict.key is not None
        assert len(verdict.key) == sk.KEYSTORE_KEY_BYTES

    def test_resolve_key_lands_on_os_keychain_when_tpm_unavailable(self, fake_keyring, monkeypatch):
        # Force the TPM tier to fall through so the OS_KEYCHAIN tier wins.
        # Windows DPAPI has its own tier; without this patch Windows would
        # land on TPM instead of OS_KEYCHAIN.
        monkeypatch.setattr(sk, "_try_tpm_backend", lambda: None)
        verdict = sk.resolve_key()
        assert verdict.backend is sk.KeystoreBackend.OS_KEYCHAIN
        assert verdict.key is not None
        assert len(verdict.key) == sk.KEYSTORE_KEY_BYTES

    def test_try_os_keychain_backend_propagates_non_narrowed_exception(self, fake_keyring):
        # TypeError is NOT in the narrowed tuple (ImportError, OSError,
        # ValueError, RuntimeError) `_try_os_keychain_backend` catches
        # around `module.resolve_key()`. Exercises the REAL call chain
        # (`_try_os_keychain_backend` -> `keychain_windows.resolve_key`
        # (same object as `keychain_common.resolve_key`, see
        # `KeychainShimUniformityTests`) -> `keyring.get_password`), so
        # this pins BOTH except-tuples on that path in one assertion: a
        # future broadening of either one would swallow the bug into a
        # silent None (demoting the daemon to MACHINE_DERIVED) instead
        # of raising.
        fake_keyring.raise_on_get = TypeError("keyring lib: bad argument shape")
        with pytest.raises(TypeError, match="bad argument shape"):
            sk._try_os_keychain_backend()


class SqlcipherKeystoreTpmTierTests:
    """`_try_tpm_backend` exception-narrowing discipline.

    Platform-agnostic (unlike `SqlcipherKeystoreTpmWindowsTierTests`
    below, which needs real DPAPI/win32crypt): mocks whichever TPM shim
    `_platform_module_name` resolves to on the current test platform, so
    it runs the same way on Windows/macOS/Linux CI.
    """

    def test_try_tpm_backend_propagates_non_narrowed_exception(self, monkeypatch):
        # AttributeError is NOT in the narrowed tuple (ImportError,
        # OSError, ValueError, RuntimeError) `_try_tpm_backend` catches
        # around `module.resolve_key()` -- its own docstring names
        # "AttributeError on wrong contract shape" as the example
        # programming-bug category that must still raise. A future
        # `except Exception:` broadening here would swallow it into a
        # silent None (fall through to the OS-keychain tier) instead.
        import importlib

        module_name = sk._platform_module_name("tpm")
        tpm_module = importlib.import_module(module_name)

        def _raise():
            raise AttributeError("tpm backend: wrong contract shape")

        monkeypatch.setattr(tpm_module, "resolve_key", _raise)
        with pytest.raises(AttributeError, match="wrong contract shape"):
            sk._try_tpm_backend()


@pytest.mark.skipif(sys.platform != "win32", reason="DPAPI is Windows-only")
class SqlcipherKeystoreTpmWindowsTierTests:
    """DPAPI sealed file round-trip via tmp_path."""

    def test_resolve_key_lands_on_tpm_via_dpapi_sealed_file(self, tmp_path, monkeypatch):
        pytest.importorskip("win32crypt")
        # Redirect the sealed file under tmp_path so the test does not
        # collide with the operator's real ~/.daecore/.keystore tree.
        from daecore.security import tpm_windows

        sealed_dir = tmp_path / ".keystore"
        sealed_path = sealed_dir / tpm_windows.SEALED_FILENAME
        monkeypatch.setattr(tpm_windows, "_sealed_path", lambda: sealed_path)

        # First call creates the sealed file.
        verdict_a = sk.resolve_key()
        assert verdict_a.backend is sk.KeystoreBackend.TPM
        assert verdict_a.key is not None
        assert len(verdict_a.key) == sk.KEYSTORE_KEY_BYTES
        assert sealed_path.exists()
        sealed_bytes_first = sealed_path.read_bytes()

        # Second call reuses the same sealed file and returns the same
        # plaintext key — get-or-create round trip.
        verdict_b = sk.resolve_key()
        assert verdict_b.backend is sk.KeystoreBackend.TPM
        assert verdict_b.key == verdict_a.key
        # Sealed file on disk must be byte-identical (no rewrite on
        # the read path).
        assert sealed_path.read_bytes() == sealed_bytes_first


class PlatformShimContractTests:
    """Stable-contract surface lives across all three platform shims.

    Preserves the earlier hasattr smoke surface so importers downstream
    don't regress: every keychain shim re-exports the common helpers,
    every TPM shim exports ``seal_key`` / ``unseal_key`` / ``resolve_key``.
    """

    def test_keychain_shims_re_export_common_contract(self):
        for module in (keychain_linux, keychain_macos, keychain_windows):
            assert hasattr(module, "resolve_key")
            assert hasattr(module, "KEYCHAIN_ACCOUNT_MAIN")
            assert module.KEYCHAIN_ACCOUNT_MAIN == keychain_common.KEYCHAIN_ACCOUNT_MAIN

    def test_tpm_shims_expose_seal_unseal_resolve_contract(self):
        from daecore.security import tpm_linux, tpm_macos, tpm_windows

        for module in (tpm_linux, tpm_macos, tpm_windows):
            assert hasattr(module, "seal_key")
            assert hasattr(module, "unseal_key")
            assert hasattr(module, "resolve_key")
