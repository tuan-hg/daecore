"""Property tests for the machine-derived key KDF.

Defect class covered: KEY-DERIVATION DETERMINISM (property).

The existing unit tests pin two-call determinism and the HMAC arg-order
convention against a *fixed* host_id.  The gap they leave:

  * Determinism over *arbitrary* host identifiers — a body of
    ``return b'\\x00' * 32`` trivially passes the two-call test.
  * Sensitivity — distinct host_id inputs must produce distinct keys;
    without this a constant-key regression cannot be caught.

Both properties are load-bearing for the at-rest encryption threat model:
the daemon must derive the same key on restart (determinism) and a different
key on a different machine/user (sensitivity), so that a stolen disk image
from host A cannot unlock the encrypted store opened under host B.

Note: the KDF is HMAC-SHA256(pepper, host_id) — plain HMAC, not HKDF.
There is no salt parameter; the varying input is host_id only.
"""
from __future__ import annotations

import string
import sys
import unittest
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_PROFILE = settings(max_examples=40, deadline=2000)

# host_id is ``f"{hostname}|{username}"``; keep chars to printable ASCII so
# the strategy stays close to production values without introducing
# encoding edge-cases unrelated to the KDF contract.
_HOST_ID_CHARS = string.ascii_letters + string.digits + '._-|'
_HOST_ID = st.text(alphabet=_HOST_ID_CHARS, min_size=1, max_size=64)


@pytest.mark.property
class MachineDerivedDeterminismTests(unittest.TestCase):
    """Same host_id always produces the same key."""

    @_PROFILE
    @given(host_id=_HOST_ID)
    def test_same_host_id_produces_same_key(self, host_id: str) -> None:
        from unittest.mock import patch

        from daecore.security import sqlcipher_keystore as sk

        with patch.object(sk, '_machine_host_id', return_value=host_id):
            verdict_a = sk._machine_derived_backend()
            verdict_b = sk._machine_derived_backend()

        self.assertIsNotNone(verdict_a.key)
        self.assertEqual(verdict_a.key, verdict_b.key)

    @_PROFILE
    @given(host_id=_HOST_ID)
    def test_derived_key_is_32_bytes(self, host_id: str) -> None:
        from unittest.mock import patch

        from daecore.security import sqlcipher_keystore as sk

        with patch.object(sk, '_machine_host_id', return_value=host_id):
            verdict = sk._machine_derived_backend()

        self.assertEqual(len(verdict.key), sk.KEYSTORE_KEY_BYTES)


@pytest.mark.property
class MachineDerivedSensitivityTests(unittest.TestCase):
    """Distinct host_id inputs must produce distinct keys.

    This is the property that defends against a constant-key regression:
    a body of ``return KeystoreVerdict(backend=..., key=b'\\x00'*32)``
    passes determinism but fails here.
    """

    @_PROFILE
    @given(a=_HOST_ID, b=_HOST_ID)
    def test_distinct_host_ids_produce_distinct_keys(self, a: str, b: str) -> None:
        # When the two generated host_ids happen to be equal Hypothesis
        # cannot expect key inequality — skip that case explicitly.
        from unittest.mock import patch

        from daecore.security import sqlcipher_keystore as sk

        if a == b:
            return

        with patch.object(sk, '_machine_host_id', return_value=a):
            key_a = sk._machine_derived_backend().key

        with patch.object(sk, '_machine_host_id', return_value=b):
            key_b = sk._machine_derived_backend().key

        self.assertNotEqual(
            key_a,
            key_b,
            msg=f"host_id {a!r} and {b!r} produced the same derived key",
        )


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
