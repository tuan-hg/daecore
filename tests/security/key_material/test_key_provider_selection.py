"""One provider owns a home, and nothing later overrides that choice."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from daecore.security import key_material as km
from daecore.security.key_material import _bootstrap, _records
from tests._helpers.processes import PROCESS_START

pytestmark = pytest.mark.usefixtures('key_material_provision_authority')


class TestFreshHome:
    @pytest.mark.parametrize('raw', ['1', 'true', '', 'invalid'])
    def test_ordinary_bootstrap_never_uses_the_test_key(self, monkeypatch, raw):
        monkeypatch.delenv('DAECORE_TEST_LAUNCH', raising=False)
        monkeypatch.setenv('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', raw)
        monkeypatch.setattr(_bootstrap, 'provisioning_order', tuple)

        assert not km.development_key_enabled()
        with pytest.raises(km.KeyMaterialUnavailableError, match='refuses to provision') as error:
            km.bootstrap_master()
        assert 'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK' not in str(error.value)
        assert not km.provider_record_path().exists()

    def test_bootstrap_records_the_selected_provider(self, keychain_only):
        master = km.bootstrap_master()

        record = json.loads(km.provider_record_path().read_text(encoding='utf-8'))
        assert record['provider'] == master.provider.value
        assert record['home_id'] == km.home_identity()
        assert record['version'] == 1

    def test_the_record_carries_no_key_material(self, keychain_only):
        master = km.bootstrap_master()

        raw = km.provider_record_path().read_bytes()
        assert master.key not in raw
        assert master.key.hex().encode('utf-8') not in raw
        assert set(json.loads(raw)) == {
            'version', 'provider', 'home_id', 'selected_at',
        }

    def test_the_record_exists_before_any_encrypted_artifact(self, keychain_only):
        assert not km.encrypted_artifacts_present()

        km.bootstrap_master()

        assert km.provider_record_path().is_file()

    def test_resolution_refuses_before_anything_is_provisioned(self):
        with pytest.raises(km.KeyMaterialUnavailableError, match='no key material'):
            km.resolve_master()

    def test_windows_prefers_sealed_storage_then_the_credential_store(self):
        from daecore.security.key_material._registry import ProviderId

        order = km._registry.provisioning_order()
        if km._registry.sys.platform == 'win32':
            assert order == (ProviderId.WINDOWS_DPAPI, ProviderId.OS_KEYCHAIN)
        else:
            assert order == (ProviderId.OS_KEYCHAIN,)

    def test_no_usable_provider_refuses_rather_than_falling_back(
        self, monkeypatch, no_dpapi, fake_keyring,
    ):
        monkeypatch.setattr(_bootstrap, 'provisioning_order', tuple)

        with pytest.raises(km.KeyMaterialUnavailableError, match='refuses to provision'):
            km.bootstrap_master()
        assert not km.provider_record_path().exists()

    def test_two_concurrent_bootstraps_publish_one_durable_master(
        self, keychain_only, monkeypatch,
    ):
        real_create = km._os_keychain.create
        entered = threading.Barrier(2)
        create_count = 0
        count_lock = threading.Lock()

        def slow_create(**kwargs):
            nonlocal create_count
            with count_lock:
                create_count += 1
            time.sleep(0.1)
            return real_create(**kwargs)

        def bootstrap():
            entered.wait(timeout=2)
            return km.bootstrap_master()

        monkeypatch.setattr(km._os_keychain, 'create', slow_create)
        with ThreadPoolExecutor(max_workers=2) as pool:
            first, second = tuple(pool.map(lambda _index: bootstrap(), range(2)))

        durable = km.resolve_master()
        assert create_count == 1
        assert first.key == second.key == durable.key
        assert first.provider is second.provider is durable.provider

    def test_two_processes_adopt_one_dpapi_master(
        self, isolated_home,
    ):
        """The fresh-home exclusion must work across processes, not only threads."""
        from daecore.security.key_material import _dpapi

        if not _dpapi.available():
            pytest.skip('Windows DPAPI is not available on this host')
        gate = isolated_home.parent / 'start-bootstrap'
        program = '''\
import hashlib
import json
import os
import time
from pathlib import Path
from daecore.security import key_material as km
from daecore.security.key_material import _bootstrap

_bootstrap.provisioning_order = lambda: (km.ProviderId.WINDOWS_DPAPI,)
gate = Path(os.environ['DAECORE_TEST_BOOTSTRAP_GATE'])
deadline = time.monotonic() + 10
while not gate.exists():
    if time.monotonic() >= deadline:
        raise SystemExit('bootstrap test gate did not open')
    time.sleep(0.005)
master = km.bootstrap_master()
print(json.dumps({
    'provider': master.provider.value,
    'sha256': hashlib.sha256(master.key).hexdigest(),
}))
'''
        env = os.environ.copy()
        env['PYTHONPATH'] = str(Path(__file__).resolve().parents[3] / 'src')
        env['DAECORE_HOME'] = str(isolated_home)
        env['DAECORE_TEST_BOOTSTRAP_GATE'] = str(gate)
        env.pop('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', None)
        flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
        children = [
            subprocess.Popen(
                [sys.executable, '-c', PROCESS_START + program],
                cwd=isolated_home.parent,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                creationflags=flags,
            )
            for _ in range(2)
        ]
        gate.touch()
        outputs = []
        for child in children:
            stdout, stderr = child.communicate(timeout=30)
            assert child.returncode == 0, stderr
            outputs.append(json.loads(stdout.strip().splitlines()[-1]))

        assert {item['provider'] for item in outputs} == {'windows-dpapi'}
        assert len({item['sha256'] for item in outputs}) == 1
        record = json.loads(km.provider_record_path().read_text(encoding='utf-8'))
        assert record['provider'] == 'windows-dpapi'
        assert _dpapi.get(home=isolated_home) is not None


class TestSelectionIsSticky:
    def test_a_second_bootstrap_never_rotates_a_valid_master(self, keychain_only):
        first = km.bootstrap_master()

        second = km.bootstrap_master()

        assert second.key == first.key
        assert second.provider is first.provider

    def test_resolution_consults_only_the_recorded_provider(
        self, monkeypatch, keychain_only,
    ):
        km.bootstrap_master()
        from daecore.security.key_material import _dpapi

        competing = b'\xbb' * 32
        monkeypatch.setattr(_dpapi, 'available', lambda: True)
        monkeypatch.setattr(_dpapi, 'get', lambda **_kwargs: competing)

        assert km.resolve_master().key != competing

    def test_a_recorded_provider_that_fails_never_falls_through(
        self, monkeypatch, keychain_only,
    ):
        km.bootstrap_master()
        from daecore.security.key_material import _dpapi

        keychain_only.entries.clear()
        monkeypatch.setattr(_dpapi, 'available', lambda: True)
        monkeypatch.setattr(_dpapi, 'get', lambda **_kwargs: b'\xcc' * 32)

        with pytest.raises(km.KeyMaterialUnavailableError) as excinfo:
            km.resolve_master()
        assert 'will not consult another provider' in str(excinfo.value)

    def test_bootstrap_over_a_recorded_home_resolves_instead_of_minting(
        self, keychain_only,
    ):
        first = km.bootstrap_master()
        writes_before = len(keychain_only.writes)

        again = km.bootstrap_master()

        assert again.key == first.key
        assert len(keychain_only.writes) == writes_before


class TestInterruptedPublication:
    def test_material_without_a_record_is_adopted_not_re_minted(
        self, keychain_only, monkeypatch,
    ):
        """A crash between minting and recording must not rotate the key."""
        minted: dict[str, bytes] = {}
        real_create = km._os_keychain.create

        def capture(**kwargs):
            key = real_create(**kwargs)
            minted['key'] = key
            return key

        with monkeypatch.context() as ctx:
            ctx.setattr(km._os_keychain, 'create', capture)
            ctx.setattr(
                _records, 'write_provider_record',
                lambda *a, **k: (_ for _ in ()).throw(OSError('crash before publish')),
            )
            with pytest.raises(OSError):
                km.bootstrap_master()
        assert minted['key'] is not None
        assert not km.provider_record_path().exists()

        recovered = km.bootstrap_master()

        assert recovered.key == minted['key']
        assert km.provider_record_path().is_file()

    def test_a_concurrent_record_wins_over_this_process_choice(
        self, keychain_only, monkeypatch,
    ):
        """Losing the publication race adopts the published choice."""
        km.home_identity(create=True)
        published: dict[str, object] = {}

        real_write = _records.write_provider_record

        def racing_write(provider, home_id, *, home=None):
            # Simulate another process publishing first.
            real_write(provider, home_id, home=home)
            published['provider'] = provider
            return False

        monkeypatch.setattr(_records, 'write_provider_record', racing_write)

        master = km.bootstrap_master()

        assert master.provider.value == published['provider']


class TestDamagedRecords:
    def test_a_corrupt_provider_record_is_never_treated_as_absence(
        self, keychain_only,
    ):
        km.bootstrap_master()
        km.provider_record_path().write_text('{not json', encoding='utf-8')

        with pytest.raises(km.ProviderRecordError):
            km.resolve_master()

    def test_a_record_naming_an_unknown_provider_refuses(self, keychain_only):
        km.bootstrap_master()
        payload = json.loads(km.provider_record_path().read_text(encoding='utf-8'))
        payload['provider'] = 'imaginary-hsm'
        km.provider_record_path().write_text(json.dumps(payload), encoding='utf-8')

        with pytest.raises(km.ProviderRecordError, match='unknown provider'):
            km.resolve_master()

    def test_a_provider_record_bound_to_another_home_refuses(self, keychain_only):
        km.bootstrap_master()
        payload = json.loads(km.provider_record_path().read_text(encoding='utf-8'))
        payload['home_id'] = 'f' * 32
        km.provider_record_path().write_text(json.dumps(payload), encoding='utf-8')

        with pytest.raises(km.ProviderRecordError, match='does not belong'):
            km.resolve_master()

    def test_status_reports_a_damaged_record_without_raising(self, keychain_only):
        km.bootstrap_master()
        km.provider_record_path().write_text('{not json', encoding='utf-8')

        status = km.provider_status()

        assert status.provider is None
        assert status.recorded is False
        assert status.available is False


class TestDevelopmentOverride:
    def test_the_weak_key_is_unreachable_without_the_override(
        self, monkeypatch, no_dpapi, fake_keyring,
    ):
        monkeypatch.setattr(_bootstrap, 'provisioning_order', tuple)

        with pytest.raises(km.KeyMaterialUnavailableError):
            km.bootstrap_master()

    @pytest.mark.parametrize('token', ['1', 'true', 'TRUE', ' True '])
    def test_documented_truthy_tokens_all_enable_it(
        self, monkeypatch, no_dpapi, fake_keyring, token,
    ):
        monkeypatch.setattr(_bootstrap, 'provisioning_order', tuple)
        monkeypatch.setenv('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', token)

        master = km.bootstrap_master()

        assert master.provider is km.ProviderId.MACHINE_DERIVED
        assert master.strong is False

    @pytest.mark.parametrize('token', ['', 'yes', 'no', 'on', 'off', 'tru'])
    def test_invalid_weak_key_choice_refuses_without_selecting_a_provider(
        self, monkeypatch, no_dpapi, fake_keyring, token,
    ):
        from daecore import envconf

        monkeypatch.setattr(_bootstrap, 'provisioning_order', tuple)
        monkeypatch.setenv('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', token)
        with pytest.raises(envconf.EnvironmentValueError, match='DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK must be'):
            km.bootstrap_master()
        assert not km.provider_record_path().exists()

    def test_it_never_records_itself_as_this_home_provider(
        self, monkeypatch, no_dpapi, fake_keyring,
    ):
        """A recomputed key is not persisted material and must bind nothing."""
        monkeypatch.setattr(_bootstrap, 'provisioning_order', tuple)
        monkeypatch.setenv('DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK', '1')

        km.bootstrap_master()

        assert not km.provider_record_path().exists()
