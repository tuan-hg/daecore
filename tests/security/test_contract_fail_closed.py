"""Contract tests for the fail-closed keystore gate.

Defect class covered: FAIL-CLOSED CONTRACT (contract).

``test_keystore_safety.py`` already pins the two directions of the env-driven
fail-closed path (env ``DAECORE_ENCRYPT_AT_REST=1`` without / with
``DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK``).

The gaps tested here are:

  1. ``require_key(verdict)`` — untested public API.  Takes a
     ``KeystoreVerdict`` and either returns bytes (strong verdict) or raises
     ``KeystoreUnavailableError`` (UNAVAILABLE backend or ``key=None``).
     Zero I/O; tests call the function directly without any I/O setup.

  2. ``resolve_key(encryption_required=True)`` — the *param-driven* fail-closed
     path, distinct from the env-driven path the existing test covers.  The
     two code-paths share the same enforcement block but reach it through
     different condition branches; pinning both ensures neither can be removed
     without a test failure.

All tests use ``prefer_machine_derived=True`` (skips TPM and OS-keychain tiers,
no I/O, no keyring calls) so they cannot accidentally write to the live
``~/.daecore`` tree or the Windows Credential Manager.

Verified class name: ``KeystoreUnavailableError`` (not the summary's
``EcsRequiredButUnavailableError`` — that name does not exist in this module).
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
class RequireKeyTests(unittest.TestCase):
    """``require_key`` raises on an unavailable verdict, returns bytes otherwise."""

    def test_require_key_raises_on_unavailable_backend(self) -> None:
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreUnavailableError,
            KeystoreVerdict,
            require_key,
        )

        verdict = KeystoreVerdict(backend=KeystoreBackend.UNAVAILABLE, key=None)
        with self.assertRaises(KeystoreUnavailableError):
            require_key(verdict)

    def test_require_key_raises_when_key_is_none_even_with_non_unavailable_backend(self) -> None:
        # A verdict can have a non-UNAVAILABLE backend but still carry
        # key=None (e.g. a partially-constructed verdict from a misbehaving
        # backend shim).  require_key must still raise rather than returning
        # None to the caller.
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreUnavailableError,
            KeystoreVerdict,
            require_key,
        )

        for backend in (
            KeystoreBackend.TPM,
            KeystoreBackend.OS_KEYCHAIN,
            KeystoreBackend.MACHINE_DERIVED,
        ):
            with self.subTest(backend=backend.value):
                verdict = KeystoreVerdict(backend=backend, key=None)
                with self.assertRaises(KeystoreUnavailableError):
                    require_key(verdict)

    def test_require_key_returns_bytes_for_strong_verdict(self) -> None:
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
            require_key,
        )

        raw_key = b'\xab' * 32
        for backend in (
            KeystoreBackend.TPM,
            KeystoreBackend.OS_KEYCHAIN,
            KeystoreBackend.MACHINE_DERIVED,
        ):
            with self.subTest(backend=backend.value):
                verdict = KeystoreVerdict(backend=backend, key=raw_key)
                result = require_key(verdict)
                self.assertIs(result, raw_key)

    def test_require_key_error_message_names_backend_and_key_state(self) -> None:
        """The error message must identify the backend so the operator can diagnose."""
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreUnavailableError,
            KeystoreVerdict,
            require_key,
        )

        verdict = KeystoreVerdict(backend=KeystoreBackend.UNAVAILABLE, key=None)
        with self.assertRaises(KeystoreUnavailableError) as ctx:
            require_key(verdict)

        msg = str(ctx.exception)
        self.assertIn('unavailable', msg.lower())


@pytest.mark.contract
class EncryptionRequiredParamTests(unittest.TestCase):
    """``resolve_key(encryption_required=True)`` fail-closed behaviour.

    These tests exercise the *param-driven* code path — ``encryption_required``
    passed directly rather than derived from the env / config.  The env-driven
    path is covered by ``test_keystore_safety.py``; both must be pinned so
    either branch can be removed in isolation and a test will catch it.

    All tests use ``prefer_machine_derived=True`` to avoid TPM/keychain I/O.
    """

    def test_encryption_required_true_raises_without_allow_weak(self, monkeypatch=None) -> None:
        # Can't use monkeypatch as a method arg on TestCase — use a fixture
        # approach with manual env manipulation instead.
        import os
        from unittest.mock import patch

        from daecore.security.sqlcipher_keystore import (
            KeystoreUnavailableError,
            resolve_key,
        )

        env = os.environ.copy()
        env.pop('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', None)
        env.pop('DAECORE_ENCRYPT_AT_REST', None)

        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(KeystoreUnavailableError) as ctx:
                resolve_key(prefer_machine_derived=True, encryption_required=True)

        self.assertIn('F-encstore-machine-derived-tier-refused', str(ctx.exception))

    def test_encryption_required_true_allows_machine_derived_with_allow_weak(self) -> None:
        import os
        from unittest.mock import patch

        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            resolve_key,
        )

        env_patch = {
            'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK': '1',
        }
        env = os.environ.copy()
        env.pop('DAECORE_ENCRYPT_AT_REST', None)
        env.update(env_patch)

        with patch.dict(os.environ, env, clear=True):
            verdict = resolve_key(prefer_machine_derived=True, encryption_required=True)

        self.assertIs(verdict.backend, KeystoreBackend.MACHINE_DERIVED)
        self.assertIsNotNone(verdict.key)
        self.assertIsNotNone(verdict.warning)
        self.assertIn('override', verdict.warning)

    def test_encryption_required_false_never_raises_on_machine_derived(self) -> None:
        """When encryption is explicitly NOT required, machine-derived is safe."""
        import os
        from unittest.mock import patch

        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            resolve_key,
        )

        env = os.environ.copy()
        env.pop('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', None)

        with patch.dict(os.environ, env, clear=True):
            verdict = resolve_key(prefer_machine_derived=True, encryption_required=False)

        self.assertIs(verdict.backend, KeystoreBackend.MACHINE_DERIVED)
        self.assertIsNotNone(verdict.key)

    def test_allow_weak_truthy_variants_all_permit_machine_derived(self) -> None:
        """All documented ALLOW_WEAK truthy tokens must unblock the weak branch."""
        import os
        from unittest.mock import patch

        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            resolve_key,
        )

        truthy_tokens = ('1', 'true', 'yes', 'on', 'TRUE', 'True', 'YES')
        for token in truthy_tokens:
            with self.subTest(token=token):
                env = os.environ.copy()
                env.pop('DAECORE_ENCRYPT_AT_REST', None)
                env['DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK'] = token

                with patch.dict(os.environ, env, clear=True):
                    verdict = resolve_key(
                        prefer_machine_derived=True, encryption_required=True
                    )

                self.assertIs(verdict.backend, KeystoreBackend.MACHINE_DERIVED)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
