"""SQLCipher keystore contract tests for the mandatory encrypted posture."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures('key_material_provision_authority')

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.security.sqlcipher_keystore import (  # noqa: E402
    KEYSTORE_KEY_BYTES,
    KeystoreBackend,
    resolve_key,
)


class ResolveKeyTests:
    def test_resolve_key_returns_machine_derived_when_strong_tiers_unavailable(self, monkeypatch):
        # Pin the chain semantic: when both strong tiers explicitly
        # return None, resolve_key lands on machine-derived. Windows DPAPI
        # is now wired as a strong tier, so this monkeypatches
        # both _try_*_backend hooks to None to exercise the fallback
        # leg without depending on platform availability.
        from daecore.security import sqlcipher_keystore as sk
        monkeypatch.setattr(sk, '_try_tpm_backend', lambda: None)
        monkeypatch.setattr(sk, '_try_os_keychain_backend', lambda: None)
        verdict = resolve_key(encryption_required=False)
        assert verdict.backend == KeystoreBackend.MACHINE_DERIVED
        assert verdict.key is not None
        assert len(verdict.key) == KEYSTORE_KEY_BYTES
        assert verdict.warning is not None
        assert 'machine-derived' in verdict.warning

    def test_machine_derived_key_is_deterministic(self, monkeypatch):
        from daecore.security import sqlcipher_keystore as sk
        monkeypatch.setattr(sk, '_try_tpm_backend', lambda: None)
        monkeypatch.setattr(sk, '_try_os_keychain_backend', lambda: None)
        a = resolve_key(encryption_required=False)
        b = resolve_key(encryption_required=False)
        assert a.key == b.key

    def test_prefer_machine_derived_skips_secure_backends(self):
        verdict = resolve_key(prefer_machine_derived=True, encryption_required=False)
        assert verdict.backend == KeystoreBackend.MACHINE_DERIVED
        assert verdict.key is not None


class KeyLengthTests:
    def test_default_key_length_is_256_bits(self):
        assert KEYSTORE_KEY_BYTES == 32
