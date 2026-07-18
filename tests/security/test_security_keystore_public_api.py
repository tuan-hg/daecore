"""SEC-003 — public __all__ surface of daecore.security.sqlcipher_keystore.

DAEMON_STATIC_PEPPER is an internal domain-separation constant used by the
machine-derived keystore backend. It must NOT appear in __all__: exporting
it would make a future rotation a breaking change for any downstream
consumer that `from sqlcipher_keystore import *`-ed it. The public surface
is the resolve_key() / KeystoreBackend / KeystoreVerdict trio plus the
encryption_enabled() probe.

Module-level access (`sqlcipher_keystore.DAEMON_STATIC_PEPPER`) is still
available for internal callers — this test only enforces that the symbol
is not part of the documented public API.
"""
from __future__ import annotations

import unittest

import pytest

pytestmark = pytest.mark.usefixtures('key_material_provision_authority')


class SqlcipherKeystorePublicApiTests(unittest.TestCase):
    def test_daemon_static_pepper_not_in_public_api(self):
        from daecore.security import sqlcipher_keystore
        self.assertNotIn('DAEMON_STATIC_PEPPER', sqlcipher_keystore.__all__)

    def test_pepper_still_accessible_internally(self):
        from daecore.security import sqlcipher_keystore
        self.assertTrue(hasattr(sqlcipher_keystore, 'DAEMON_STATIC_PEPPER'))
        self.assertIsInstance(sqlcipher_keystore.DAEMON_STATIC_PEPPER, bytes)

    def test_public_api_is_explicit_allowlist(self):
        from daecore.security import sqlcipher_keystore
        expected = {
            'KEYSTORE_KEY_BYTES',
            'KeystoreBackend',
            'KeystoreUnavailableError',
            'KeystoreVerdict',
            'encryption_enabled',
            'require_key',
            'resolve_key',
        }
        self.assertEqual(set(sqlcipher_keystore.__all__), expected)


class MachineDerivedKeyKDFConventionTests(unittest.TestCase):
    """SEC-004 — pin the HMAC KDF convention: pepper is the key, host_id is data.

    Guards against regression to the old wrong arg order where host_id was
    mistakenly passed as the HMAC key and pepper as the data.
    """

    def test_machine_derived_uses_pepper_as_key_not_data(self):
        """Derived key must match HMAC-SHA256(pepper, host_id), not the reverse."""
        import hashlib
        import hmac
        from unittest import mock

        from daecore.security import sqlcipher_keystore as sk

        fixed_host_id = b'fixed-test-host|fixed-user'
        expected = hmac.new(
            sk.DAEMON_STATIC_PEPPER,  # key — domain-separation constant
            fixed_host_id,            # data — machine identity
            hashlib.sha256,
        ).digest()[:sk.KEYSTORE_KEY_BYTES]

        with mock.patch.object(sk, '_machine_host_id', return_value='fixed-test-host|fixed-user'):
            verdict = sk._machine_derived_backend()
            self.assertEqual(verdict.key, expected)

    def test_pepper_is_32_bytes(self):
        """DAEMON_STATIC_PEPPER must be exactly 32 bytes (sha256 digest length)."""
        from daecore.security import sqlcipher_keystore as sk
        self.assertEqual(len(sk.DAEMON_STATIC_PEPPER), 32)

    def test_pepper_is_not_raw_ascii_label(self):
        """Pepper must be the sha256 hash, not the raw ASCII label bytes."""
        from daecore.security import sqlcipher_keystore as sk
        self.assertNotEqual(sk.DAEMON_STATIC_PEPPER, b'daecore-keystore-v1')


if __name__ == '__main__':
    unittest.main()
