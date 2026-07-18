from __future__ import annotations

import pytest

pytestmark = pytest.mark.usefixtures('key_material_provision_authority')


def test_encrypt_at_rest_refuses_machine_derived_without_override(monkeypatch):
    from daecore.security import sqlcipher_keystore as sk

    monkeypatch.setenv("DAECORE_ENCRYPT_AT_REST", "1")
    monkeypatch.delenv("DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK", raising=False)
    monkeypatch.setattr(sk, "_try_tpm_backend", lambda: None)
    monkeypatch.setattr(sk, "_try_os_keychain_backend", lambda: None)

    with pytest.raises(sk.KeystoreUnavailableError, match="F-encstore-machine-derived-tier-refused"):
        sk.resolve_key()


def test_encrypt_at_rest_allows_machine_derived_with_explicit_override(monkeypatch):
    from daecore.security import sqlcipher_keystore as sk

    monkeypatch.setenv("DAECORE_ENCRYPT_AT_REST", "1")
    monkeypatch.setenv("DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK", "1")
    monkeypatch.setattr(sk, "_try_tpm_backend", lambda: None)
    monkeypatch.setattr(sk, "_try_os_keychain_backend", lambda: None)

    verdict = sk.resolve_key()

    assert verdict.backend is sk.KeystoreBackend.MACHINE_DERIVED
    assert verdict.warning and "override" in verdict.warning
