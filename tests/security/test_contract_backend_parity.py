"""Contract tests for OS-keychain and TPM backend interface parity.

Defect class covered: BACKEND-INTERFACE PARITY (contract).

``test_keychain_backends.py::PlatformShimContractTests`` pins hasattr re-export
for keychain shims and TPM shims.  The gap it leaves:

  * ``_platform_module_name()`` dispatch logic — the routing that picks
    ``tpm_windows`` vs ``tpm_macos`` vs ``tpm_linux`` (or ``keychain_*``)
    per ``sys.platform`` is untested.  A regression in the dispatch string
    would silently land on the wrong backend or return None, meaning the
    strong TPM/keychain tier is silently skipped on the operator's platform
    without any test catching it.

  * TPM ``resolve_key`` return-type contract across platforms — the three TPM
    backends (windows, macos, linux) are separate modules (unlike the keychain
    shims which all re-export the same ``keychain_common`` object).  Each
    ``resolve_key`` must return ``bytes | None``; the type-level contract is
    pinned here so a future platform implementation that returns something else
    (e.g. a non-bytes object) fails at the contract boundary.

Tests monkeypatch ``sys.platform`` in-call to avoid relying on the current
host platform for routing assertions.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures('key_material_provision_authority')

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.mark.contract
class PlatformModuleNameDispatchTests(unittest.TestCase):
    """``_platform_module_name`` routes to the correct module per ``sys.platform``."""

    def _dispatch(self, platform_value: str, prefix: str) -> str | None:
        from unittest.mock import patch

        from daecore.security import sqlcipher_keystore as sk

        with patch.object(sys, 'platform', platform_value):
            return sk._platform_module_name(prefix)

    # --- tpm prefix ---

    def test_tpm_win32_routes_to_tpm_windows(self) -> None:
        result = self._dispatch('win32', 'tpm')
        self.assertEqual(result, 'daecore.security.tpm_windows')

    def test_tpm_darwin_routes_to_tpm_macos(self) -> None:
        result = self._dispatch('darwin', 'tpm')
        self.assertEqual(result, 'daecore.security.tpm_macos')

    def test_tpm_linux_routes_to_tpm_linux(self) -> None:
        result = self._dispatch('linux', 'tpm')
        self.assertEqual(result, 'daecore.security.tpm_linux')

    def test_tpm_linux2_routes_to_tpm_linux(self) -> None:
        # ``sys.platform`` is ``'linux'`` on Python 3.3+; older CPython
        # reported ``'linux2'``.  The module uses ``startswith('linux')``
        # so both must route correctly.
        result = self._dispatch('linux2', 'tpm')
        self.assertEqual(result, 'daecore.security.tpm_linux')

    def test_tpm_unknown_platform_returns_none(self) -> None:
        result = self._dispatch('freebsd14', 'tpm')
        self.assertIsNone(result)

    # --- keychain prefix ---

    def test_keychain_win32_routes_to_keychain_windows(self) -> None:
        result = self._dispatch('win32', 'keychain')
        self.assertEqual(result, 'daecore.security.keychain_windows')

    def test_keychain_darwin_routes_to_keychain_macos(self) -> None:
        result = self._dispatch('darwin', 'keychain')
        self.assertEqual(result, 'daecore.security.keychain_macos')

    def test_keychain_linux_routes_to_keychain_linux(self) -> None:
        result = self._dispatch('linux', 'keychain')
        self.assertEqual(result, 'daecore.security.keychain_linux')

    def test_keychain_unknown_platform_returns_none(self) -> None:
        result = self._dispatch('freebsd14', 'keychain')
        self.assertIsNone(result)

    def test_dispatch_module_names_are_importable(self) -> None:
        """Every module name the dispatcher can return must actually exist."""
        import importlib

        from daecore.security import sqlcipher_keystore as sk

        test_cases = [
            ('win32', 'tpm'),
            ('darwin', 'tpm'),
            ('linux', 'tpm'),
            ('win32', 'keychain'),
            ('darwin', 'keychain'),
            ('linux', 'keychain'),
        ]
        for platform_value, prefix in test_cases:
            with self.subTest(platform=platform_value, prefix=prefix):
                from unittest.mock import patch

                with patch.object(sys, 'platform', platform_value):
                    module_name = sk._platform_module_name(prefix)

                self.assertIsNotNone(module_name)
                # Must not raise ImportError — the module ships in the package.
                mod = importlib.import_module(module_name)
                self.assertIsNotNone(mod)


@pytest.mark.contract
class TpmResolveKeyReturnTypeTests(unittest.TestCase):
    """Each TPM backend's ``resolve_key`` returns ``bytes | None`` — no other type.

    The three TPM backends are independent modules (unlike the keychain shims
    which delegate to the same ``keychain_common`` object).  A future platform
    implementation could accidentally return a non-bytes value; this contract
    test pins the return-type invariant.

    ``tpm_linux`` and ``tpm_macos`` are stub implementations that return
    ``None``.  ``tpm_windows`` returns ``bytes | None`` depending on whether
    ``win32crypt`` is available and a sealed file exists.  The contract test
    exercises the no-pywin32 fallback path (returns None) on all platforms
    because ``win32crypt`` is absent on non-Windows CI; on Windows it uses
    tmp_path isolation via the conftest-injected DAECORE_HOME redirect.
    """

    def test_tpm_linux_resolve_key_returns_none_or_bytes(self) -> None:
        from daecore.security import tpm_linux

        result = tpm_linux.resolve_key()
        self.assertIsInstance(result, (bytes, type(None)))

    def test_tpm_macos_resolve_key_returns_none_or_bytes(self) -> None:
        from daecore.security import tpm_macos

        result = tpm_macos.resolve_key()
        self.assertIsInstance(result, (bytes, type(None)))

    def test_tpm_windows_resolve_key_returns_none_or_bytes(self) -> None:
        from daecore.security import tpm_windows

        # The conftest autouse fixture has already redirected DAECORE_HOME
        # to tmp_path, so if win32crypt is available and resolve_key
        # creates a sealed file it lands in the test-isolated directory.
        result = tpm_windows.resolve_key()
        self.assertIsInstance(result, (bytes, type(None)))

    def test_tpm_linux_stub_returns_none(self) -> None:
        """The linux scaffold is documented to return None — pin that promise."""
        from daecore.security import tpm_linux

        self.assertIsNone(tpm_linux.resolve_key())

    def test_tpm_macos_stub_returns_none(self) -> None:
        """The macos scaffold is documented to return None — pin that promise."""
        from daecore.security import tpm_macos

        self.assertIsNone(tpm_macos.resolve_key())

    def test_tpm_linux_seal_unseal_return_none_stubs(self) -> None:
        """Linux seal/unseal stubs return None (contract scaffold — not yet implemented)."""
        from daecore.security import tpm_linux

        self.assertIsNone(tpm_linux.seal_key(b'anything'))
        self.assertIsNone(tpm_linux.unseal_key(b'anything'))

    def test_tpm_macos_seal_unseal_return_none_stubs(self) -> None:
        """macOS seal/unseal stubs return None (contract scaffold — not yet implemented)."""
        from daecore.security import tpm_macos

        self.assertIsNone(tpm_macos.seal_key(b'anything'))
        self.assertIsNone(tpm_macos.unseal_key(b'anything'))


@pytest.mark.contract
class KeychainShimUniformityTests(unittest.TestCase):
    """All three keychain shims must re-export a uniform ``resolve_key`` callable.

    The three platform modules (windows/macos/linux) are thin re-export wrappers
    over ``keychain_common``.  This contract pins that the same callable object
    is re-exported by all three — not just that the attribute exists — ensuring
    a future refactor that introduces a per-platform override doesn't silently
    drift from the common interface.
    """

    def test_all_keychain_shims_re_export_same_resolve_key_implementation(self) -> None:
        from daecore.security import (
            keychain_common,
            keychain_linux,
            keychain_macos,
            keychain_windows,
        )

        for shim in (keychain_linux, keychain_macos, keychain_windows):
            with self.subTest(shim=shim.__name__):
                self.assertIs(
                    shim.resolve_key,
                    keychain_common.resolve_key,
                    msg=(
                        f'{shim.__name__}.resolve_key must be the same object as '
                        'keychain_common.resolve_key — per-platform override detected'
                    ),
                )

    def test_all_keychain_shims_export_same_account_constants(self) -> None:
        """Account constants must be identical across all platform shims."""
        from daecore.security import (
            keychain_common,
            keychain_linux,
            keychain_macos,
            keychain_windows,
        )

        for shim in (keychain_linux, keychain_macos, keychain_windows):
            with self.subTest(shim=shim.__name__):
                self.assertEqual(shim.KEYCHAIN_ACCOUNT_MAIN, keychain_common.KEYCHAIN_ACCOUNT_MAIN)
                self.assertEqual(
                    shim.KEYCHAIN_ACCOUNT_RECOVERY, keychain_common.KEYCHAIN_ACCOUNT_RECOVERY
                )
                self.assertEqual(
                    shim.KEYCHAIN_ACCOUNT_AUDIT_VAULT,
                    keychain_common.KEYCHAIN_ACCOUNT_AUDIT_VAULT,
                )


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
