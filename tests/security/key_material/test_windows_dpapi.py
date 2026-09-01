"""Real Windows DPAPI behaviour, and the honesty of what Daecore claims for it.

These exercise the actual operating-system call, so they are skipped anywhere
DPAPI does not exist. The naming tests run everywhere: the product must never
describe user-bound OS sealing as hardware-backed protection, on any platform.
"""
from __future__ import annotations

import pytest

from daecore.security import key_material as km
from daecore.security.key_material import _dpapi, _machine, _os_keychain

requires_dpapi = pytest.mark.skipif(
    not _dpapi.available(),
    reason='Windows DPAPI is not available on this host',
)


@requires_dpapi
class TestSealedStorage:
    def test_create_then_get_round_trips_the_same_key(self, isolated_home):
        created = _dpapi.create()

        assert len(created) == 32
        assert _dpapi.get() == created

    def test_get_only_never_seals_a_fresh_key(self, isolated_home):
        assert _dpapi.get() is None
        assert not _dpapi.sealed_path().exists()

    def test_the_sealed_file_never_holds_the_plaintext_key(self, isolated_home):
        created = _dpapi.create()

        assert created not in _dpapi.sealed_path().read_bytes()

    def test_a_corrupt_blob_degrades_to_no_key_instead_of_raising(self, isolated_home):
        """pywintypes.error is not an OSError; an unreadable blob must not crash."""
        _dpapi.create()
        _dpapi.sealed_path().write_bytes(b'corrupt' * 8)

        assert _dpapi.get() is None

    def test_a_truncated_blob_degrades_to_no_key(self, isolated_home):
        _dpapi.create()
        blob = _dpapi.sealed_path().read_bytes()
        _dpapi.sealed_path().write_bytes(blob[: len(blob) // 2])

        assert _dpapi.get() is None

    def test_publication_leaves_no_temp_sidecar(self, isolated_home):
        _dpapi.create()

        assert [p.name for p in _dpapi.sealed_path().parent.glob('*.tmp')] == []

    def test_the_current_file_is_the_only_deletion_target(self, isolated_home):
        _dpapi.create()

        assert _dpapi.deletion_targets() == (_dpapi.sealed_path(),)


class TestHonestNaming:
    """Daecore must not claim protection it does not provide."""

    FORBIDDEN = ('tpm', 'secure enclave', 'hardware-backed', 'hardware backed')

    def test_no_provider_id_claims_hardware_protection(self):
        for provider in km.ProviderId:
            assert not any(word in provider.value.lower() for word in self.FORBIDDEN)

    def test_no_provider_description_claims_hardware_protection(self):
        for module in (_dpapi, _os_keychain, _machine):
            lowered = module.DESCRIPTION.lower()
            assert not any(word in lowered for word in self.FORBIDDEN), module.DESCRIPTION

    def test_the_windows_provider_is_named_for_what_it_is(self):
        assert _dpapi.PROVIDER_ID == 'windows-dpapi'
        assert 'os-sealed' in _dpapi.DESCRIPTION.lower()

    def test_the_current_sealed_filename_does_not_say_tpm(self):
        assert 'tpm' not in _dpapi.SEALED_FILENAME.lower()

    def test_linux_and_macos_offer_no_hardware_provider(self, monkeypatch):
        from daecore.security.key_material import _registry

        for platform in ('linux', 'darwin'):
            monkeypatch.setattr(_registry.sys, 'platform', platform)
            order = _registry.provisioning_order()
            assert order == (km.ProviderId.OS_KEYCHAIN,)

    def test_no_shipped_module_offers_a_placeholder_hardware_backend(self):
        from pathlib import Path

        import daecore.security as security_pkg

        names = {p.name for p in Path(security_pkg.__file__).parent.rglob('*.py')}
        assert not {n for n in names if n.startswith('tpm')}
        assert not {n for n in names if n.startswith('keychain_')}
