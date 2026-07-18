"""SQLCipher keystore contract tests.

Covers the keystore contract surface only.  Loaded configs default encryption
on; these tests guard the lower-level keystore helper semantics:

  - encryption_enabled defaults to False when called without a config
  - env var DAECORE_ENCRYPT_AT_REST flips the default
  - resolve_key falls back to machine-derived when TPM/keychain unavailable
  - machine-derived key is deterministic across calls
  - machine-derived key length matches SQLCipher's 256-bit contract
  - resolve_key surfaces a warning on the weak branch
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.usefixtures('key_material_provision_authority')

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.security.sqlcipher_keystore import (  # noqa: E402
    KEYSTORE_KEY_BYTES,
    KeystoreBackend,
    encryption_enabled,
    resolve_key,
)


class EncryptionFlagTests:
    def test_default_is_off(self, monkeypatch):
        monkeypatch.delenv('DAECORE_ENCRYPT_AT_REST', raising=False)
        assert encryption_enabled() is False

    def test_env_var_flips_default(self, monkeypatch):
        for token in ('1', 'true', 'yes', 'on', 'TRUE'):
            monkeypatch.setenv('DAECORE_ENCRYPT_AT_REST', token)
            assert encryption_enabled() is True
        for token in ('0', 'false', 'no', 'off', ''):
            monkeypatch.setenv('DAECORE_ENCRYPT_AT_REST', token)
            assert encryption_enabled() is False

    def test_config_override(self, monkeypatch):
        monkeypatch.delenv('DAECORE_ENCRYPT_AT_REST', raising=False)
        cfg_on = SimpleNamespace(security=SimpleNamespace(encrypt_at_rest=True))
        cfg_off = SimpleNamespace(security=SimpleNamespace(encrypt_at_rest=False))
        cfg_missing = SimpleNamespace()
        assert encryption_enabled(config=cfg_on) is True
        assert encryption_enabled(config=cfg_off) is False
        assert encryption_enabled(config=cfg_missing) is False

    def test_env_overrides_config(self, monkeypatch):
        cfg_on = SimpleNamespace(security=SimpleNamespace(encrypt_at_rest=True))
        monkeypatch.setenv('DAECORE_ENCRYPT_AT_REST', '0')
        assert encryption_enabled(config=cfg_on) is False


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
        verdict = resolve_key()
        assert verdict.backend == KeystoreBackend.MACHINE_DERIVED
        assert verdict.key is not None
        assert len(verdict.key) == KEYSTORE_KEY_BYTES
        assert verdict.warning is not None
        assert 'machine-derived' in verdict.warning

    def test_machine_derived_key_is_deterministic(self, monkeypatch):
        from daecore.security import sqlcipher_keystore as sk
        monkeypatch.setattr(sk, '_try_tpm_backend', lambda: None)
        monkeypatch.setattr(sk, '_try_os_keychain_backend', lambda: None)
        a = resolve_key()
        b = resolve_key()
        assert a.key == b.key

    def test_prefer_machine_derived_skips_secure_backends(self):
        verdict = resolve_key(prefer_machine_derived=True)
        assert verdict.backend == KeystoreBackend.MACHINE_DERIVED
        assert verdict.key is not None


class KeyLengthTests:
    def test_default_key_length_is_256_bits(self):
        assert KEYSTORE_KEY_BYTES == 32
