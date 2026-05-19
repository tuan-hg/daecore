"""SQLCipher keystore contract tests.

Covers the keystore contract surface only.  The actual SQLCipher storage
integration and TPM/OS-keychain backends are gated behind compatibility work;
until then the tests guard:

  - encryption_enabled defaults to False (compat-spike gate)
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


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.security.sqlcipher_keystore import (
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
    def test_resolve_key_returns_machine_derived_in_scaffold(self):
        verdict = resolve_key()
        # TPM and keychain stubs return None today; chain lands on
        # machine-derived until those backends ship.
        assert verdict.backend == KeystoreBackend.MACHINE_DERIVED
        assert verdict.key is not None
        assert len(verdict.key) == KEYSTORE_KEY_BYTES
        assert verdict.warning is not None
        assert 'machine-derived' in verdict.warning

    def test_machine_derived_key_is_deterministic(self):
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
