"""Resolution proves its bytes against real ciphertext before accepting them.

A provider handing back 32 bytes proves nothing — SQLCipher accepts a
connection before it reads the first page. These tests use real encrypted
artifacts so a candidate that cannot open them is genuinely rejected.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.security import key_material as km

pytestmark = pytest.mark.usefixtures('key_material_provision_authority')


def _write_meta(home, master: bytes) -> None:
    """Create a real encrypted meta store under ``master``."""
    from daecore.storage.encrypted import open_encrypted_db

    connection = open_encrypted_db(home / 'meta.enc', km.derive_meta_key(master))
    connection.execute('CREATE TABLE IF NOT EXISTS probe (id INTEGER PRIMARY KEY)')
    connection.commit()
    connection.close()


def _write_index_generation(home, master: bytes):
    """Create a real encrypted index generation under ``master``."""
    from daecore.storage.encrypted import open_encrypted_db

    path = home / 'index.db.gen-0001'
    connection = open_encrypted_db(path, km.derive_index_key(master))
    connection.execute('CREATE TABLE IF NOT EXISTS probe (id INTEGER PRIMARY KEY)')
    connection.commit()
    connection.close()
    return path


class TestExistingCiphertext:
    def test_a_recorded_home_resolves_get_only_without_writing(
        self, isolated_home, keychain_only,
    ):
        master = km.bootstrap_master()
        _write_meta(isolated_home, master.key)
        writes_before = len(keychain_only.writes)

        resolved = km.resolve_master()

        assert resolved.key == master.key
        assert len(keychain_only.writes) == writes_before

    def test_resolution_refuses_an_unrecorded_home_even_when_bytes_open_it(
        self, isolated_home, keychain_only,
    ):
        master = km.bootstrap_master()
        _write_meta(isolated_home, master.key)
        km.provider_record_path().unlink()

        with pytest.raises(km.KeyMaterialUnavailableError, match='no valid provider'):
            km.resolve_master()

    def test_an_unrecorded_home_refuses_material_that_does_not_open_it(
        self, isolated_home, keychain_only,
    ):
        master = km.bootstrap_master()
        _write_meta(isolated_home, master.key)
        km.provider_record_path().unlink()
        # Replace the stored credential with unrelated key material.
        for account in list(keychain_only.entries):
            keychain_only.entries[account] = (b'\x99' * 32).hex()

        with pytest.raises(km.KeyMaterialUnavailableError) as excinfo:
            km.resolve_master()
        assert 'no valid provider record' in str(excinfo.value)

    def test_bootstrap_repairs_the_current_material_before_record_crash(
        self, isolated_home, keychain_only,
    ):
        master = km.bootstrap_master()
        _write_meta(isolated_home, master.key)
        km.provider_record_path().unlink()
        writes_before = len(keychain_only.writes)

        recovered = km.bootstrap_master()

        assert recovered.key == master.key
        assert len(keychain_only.writes) == writes_before

    def test_bootstrap_refuses_rather_than_minting_when_ciphertext_is_unopenable(
        self, isolated_home, keychain_only,
    ):
        """The worst outcome — a fresh key over a live store — must be impossible."""
        master = km.bootstrap_master()
        _write_meta(isolated_home, master.key)
        km.provider_record_path().unlink()
        keychain_only.entries.clear()

        with pytest.raises(km.KeyMaterialUnavailableError):
            km.bootstrap_master()
        assert (isolated_home / 'meta.enc').is_file()

    def test_a_recorded_provider_must_still_open_existing_ciphertext(
        self, isolated_home, keychain_only,
    ):
        master = km.bootstrap_master()
        _write_meta(isolated_home, master.key)
        for account in list(keychain_only.entries):
            keychain_only.entries[account] = '77' * 32

        with pytest.raises(km.KeyMaterialUnavailableError, match='does not open'):
            km.resolve_master()

    def test_an_external_index_participates_in_resolution_and_freshness(
        self, isolated_home, keychain_only, tmp_path,
    ):
        from daecore.storage.encrypted import open_encrypted_db

        master = km.bootstrap_master()
        index_path = tmp_path / 'external' / 'index.db'
        index_path.parent.mkdir()
        connection = open_encrypted_db(index_path, km.derive_index_key(master.key))
        connection.execute('CREATE TABLE probe (id INTEGER PRIMARY KEY)')
        connection.commit()
        connection.close()
        config = SimpleNamespace(index_path=index_path)
        km.provider_record_path().unlink()

        assert km.bootstrap_master(config=config, home=isolated_home).key == master.key
        for account in list(keychain_only.entries):
            keychain_only.entries[account] = '99' * 32
        with pytest.raises(km.KeyMaterialUnavailableError):
            km.resolve_master(config=config, home=isolated_home)


class TestValidateMaster:
    def test_a_fresh_home_has_nothing_to_prove(self, isolated_home):
        km.validate_master(b'\x01' * 32)

    def test_a_wrong_master_is_rejected_against_a_real_store(
        self, isolated_home, keychain_only,
    ):
        from daecore.storage.encrypted import open_encrypted_db

        master = km.bootstrap_master().key
        store = isolated_home / 'projects' / 'default' / 'store.enc'
        store.parent.mkdir(parents=True)
        connection = open_encrypted_db(store, km.derive_project_key(master, 'default'))
        connection.execute('CREATE TABLE probe (id INTEGER PRIMARY KEY)')
        connection.commit()
        connection.close()

        km.validate_master(master)

        with pytest.raises(km.KeyMaterialUnavailableError, match='rejected'):
            km.validate_master(b'\x77' * 32)

    def test_validation_creates_no_files(self, isolated_home):
        before = sorted(p.name for p in isolated_home.iterdir())

        km.validate_master(b'\x01' * 32)

        assert sorted(p.name for p in isolated_home.iterdir()) == before


class TestArtifactProbe:
    def test_an_unscannable_probe_root_reads_as_present(
        self, isolated_home, monkeypatch,
    ):
        """Fail-closed: an inconclusive probe must never license minting."""
        from pathlib import Path

        def exploding_glob(self, pattern):
            raise OSError('permission denied')

        monkeypatch.setattr(Path, 'glob', exploding_glob)

        assert km.encrypted_artifacts_present(isolated_home) is True

    def test_an_empty_home_reads_as_absent(self, isolated_home):
        assert km.encrypted_artifacts_present(isolated_home) is False

    @pytest.mark.parametrize('relative', [
        '.keystore/windows-dpapi.sealed',
        'meta.enc',
        'projects/default/store.enc',
        'index.db.gen-0001',
    ])
    def test_each_artifact_family_is_detected(self, isolated_home, relative):
        target = isolated_home / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'x')

        assert km.encrypted_artifacts_present(isolated_home) is True


class TestWitnessCoverage:
    """Recorded and interrupted-current custody cover every artifact shape."""

    def test_a_home_whose_only_ciphertext_is_an_index_still_resolves(
        self, isolated_home, keychain_only,
    ):
        master = km.bootstrap_master()
        _write_index_generation(isolated_home, master.key)

        resolved = km.resolve_master()

        assert resolved.key == master.key

    def test_an_index_only_home_still_refuses_the_wrong_key(
        self, isolated_home, keychain_only,
    ):
        """Coverage widens what can be proved, it does not stop proving."""
        master = km.bootstrap_master()
        _write_index_generation(isolated_home, master.key)
        for account in list(keychain_only.entries):
            keychain_only.entries[account] = '99' * 32  # 32 unrelated bytes, hex

        with pytest.raises(km.KeyMaterialUnavailableError):
            km.resolve_master()

    def test_bootstrap_repairs_a_current_sealed_only_partial_publication(
        self, isolated_home, keychain_only,
    ):
        """Not every artifact that marks a home encrypted can be opened.

        A sealed key file says "a provider holds this home's key"; it is not
        ciphertext a candidate can be proved against. Demanding proof anyway
        would refuse the only key such a home has.
        """
        master = km.bootstrap_master()
        km.provider_record_path().unlink()
        keystore = isolated_home / '.keystore'
        keystore.mkdir(exist_ok=True)
        (keystore / 'windows-dpapi.sealed').write_bytes(b'sealed-by-a-provider')
        assert km.encrypted_artifacts_present(isolated_home)
        assert km._ciphertext_witnesses(isolated_home) == []

        assert km.bootstrap_master().key == master.key
        assert km.provider_record_path().is_file()
