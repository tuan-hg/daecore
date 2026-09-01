"""Every named domain key is separate, deterministic, and master-bound.

Two properties are load-bearing for the at-rest threat model: the daemon must
derive the same key on restart, and no two domains may ever collide — a
leaked store key must not open the telemetry log, the erasure ledger, or the
retrieval index.
"""
from __future__ import annotations

import string
from unittest import mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from daecore.security import key_material as km
from daecore.security.key_material import _machine

_PROFILE = settings(max_examples=40, deadline=2000)

_MASTER = b'\x11' * 32

DOMAINS = (
    'derive_memory_key',
    'derive_meta_key',
    'derive_index_key',
    'derive_delivery_receipt_key',
    'derive_erasure_ledger_key',
    'derive_erasure_fingerprint_key',
    'derive_telemetry_key',
)


class TestDomainSeparation:
    def test_every_named_domain_produces_a_distinct_key(self):
        derived = {name: getattr(km, name)(_MASTER) for name in DOMAINS}
        derived['project'] = km.derive_project_key(_MASTER, 'workspace-a')

        assert len(set(derived.values())) == len(derived)

    def test_the_memory_store_uses_the_historical_project_domain(self):
        """Renaming this domain would make the shipped store unreadable."""
        assert km.derive_memory_key(_MASTER) == km.derive_project_key(_MASTER, 'default')

    def test_two_workspaces_never_share_a_key(self):
        assert km.derive_project_key(_MASTER, 'a') != km.derive_project_key(_MASTER, 'b')

    @pytest.mark.parametrize('name', DOMAINS)
    def test_derivation_is_deterministic(self, name):
        assert getattr(km, name)(_MASTER) == getattr(km, name)(_MASTER)

    @pytest.mark.parametrize('name', DOMAINS)
    def test_every_domain_key_is_256_bits(self, name):
        assert len(getattr(km, name)(_MASTER)) == 32

    @pytest.mark.parametrize('name', DOMAINS)
    def test_a_different_master_yields_a_different_key(self, name):
        assert getattr(km, name)(_MASTER) != getattr(km, name)(b'\x22' * 32)


class TestMasterValidation:
    @pytest.mark.parametrize('bad', [b'', b'\x00' * 31, b'\x00' * 33])
    def test_a_wrong_length_master_is_refused(self, bad):
        with pytest.raises(ValueError, match='32 bytes'):
            km.derive_memory_key(bad)

    @pytest.mark.parametrize('bad', ['a' * 32, 32, None])
    def test_a_non_bytes_master_is_refused(self, bad):
        with pytest.raises(TypeError, match='bytes-like'):
            km.derive_memory_key(bad)

    def test_an_empty_workspace_id_is_refused(self):
        with pytest.raises(ValueError, match='non-empty'):
            km.derive_project_key(_MASTER, '')


# host_id is ``f"{hostname}|{username}"``; keep to printable ASCII so the
# strategy stays close to production values without introducing encoding
# edge-cases unrelated to the KDF contract.
_HOST_ID = st.text(
    alphabet=string.ascii_letters + string.digits + '._-|',
    min_size=1,
    max_size=64,
)


@pytest.mark.property
class TestDevelopmentKeyProperties:
    """The development key must be stable per host and distinct across hosts.

    Determinism keeps a dev store readable across restarts; sensitivity is what
    a constant-key regression would break — a body of ``return b'\\x00' * 32``
    passes determinism and fails here.
    """

    @_PROFILE
    @given(host_id=_HOST_ID)
    def test_the_same_host_derives_the_same_key(self, host_id):
        with mock.patch.object(_machine, '_host_id', return_value=host_id):
            assert _machine.derive() == _machine.derive()

    @_PROFILE
    @given(host_id=_HOST_ID)
    def test_the_derived_key_is_32_bytes(self, host_id):
        with mock.patch.object(_machine, '_host_id', return_value=host_id):
            assert len(_machine.derive()) == _machine.KEY_BYTES

    @_PROFILE
    @given(a=_HOST_ID, b=_HOST_ID)
    def test_distinct_hosts_derive_distinct_keys(self, a, b):
        if a == b:
            return
        with mock.patch.object(_machine, '_host_id', return_value=a):
            key_a = _machine.derive()
        with mock.patch.object(_machine, '_host_id', return_value=b):
            key_b = _machine.derive()

        assert key_a != key_b, f'{a!r} and {b!r} produced the same key'


class TestDevelopmentKeyConvention:
    def test_the_pepper_is_the_hmac_key_and_the_host_is_the_data(self, monkeypatch):
        """Guards the arg order: reversing it silently weakens the KDF."""
        import hashlib
        import hmac

        monkeypatch.setattr(_machine, '_host_id', lambda: 'fixed-host|fixed-user')
        expected = hmac.new(
            _machine._PEPPER,
            b'fixed-host|fixed-user',
            hashlib.sha256,
        ).digest()[:_machine.KEY_BYTES]

        assert _machine.derive() == expected

    def test_the_pepper_is_a_hashed_label_not_the_raw_ascii(self):
        assert len(_machine._PEPPER) == 32
        assert _machine._PEPPER != b'daecore-keystore-v1'

    def test_the_pepper_is_not_part_of_the_public_interface(self):
        """Exporting it would make a future rotation a breaking change."""
        assert '_PEPPER' not in km.__all__
        assert not hasattr(km, '_PEPPER')
