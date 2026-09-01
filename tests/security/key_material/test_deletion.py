"""Deletion is home-bound, journal-safe, and deterministic."""
from __future__ import annotations

import pytest

from daecore.security import key_material as km


@pytest.fixture
def provisioned(keychain_only, key_material_provision_authority):
    return km.bootstrap_master()


class TestPlan:
    def test_an_empty_home_plans_nothing(self, isolated_home):
        plan = km.plan_key_deletion()

        assert plan.targets == ()
        assert plan.refused is False

    def test_the_plan_names_only_this_home_account(self, provisioned, keychain_only):
        home_id = km.home_identity()

        plan = km.plan_key_deletion()

        assert plan.home_id == home_id
        assert [t.locator for t in plan.targets] == [f'daecore.main.{home_id}']

    def test_a_foreign_home_entry_is_never_planned(self, provisioned, keychain_only):
        foreign = 'daecore.main.' + 'f' * 32
        keychain_only.entries[('daecore', foreign)] = 'aa' * 32

        plan = km.plan_key_deletion()

        assert foreign not in [t.locator for t in plan.targets]

    def test_an_unestablishable_identity_refuses_rather_than_sweeping(
        self, isolated_home, keychain_only,
    ):
        path = km.home_id_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"version": 1, "home_id": "not-a-uuid"}', encoding='utf-8')

        plan = km.plan_key_deletion()

        assert plan.refused is True
        assert plan.targets == ()

    def test_the_primary_entry_is_ordered_last(
        self, provisioned, keychain_only, monkeypatch, isolated_home,
    ):
        """Auxiliary material first so a mid-sequence failure keeps the key."""
        from daecore.security.key_material import _dpapi

        auxiliary = isolated_home / '.keystore' / 'master.dpapi'
        auxiliary.parent.mkdir(parents=True, exist_ok=True)
        auxiliary.write_bytes(b'auxiliary')
        monkeypatch.setattr(
            _dpapi, 'deletion_targets', lambda **_kwargs: (auxiliary,),
        )
        plan = km.plan_key_deletion()

        assert [target.provider for target in plan.targets] == [
            km.ProviderId.WINDOWS_DPAPI,
            km.ProviderId.OS_KEYCHAIN,
        ]
        assert [target.primary for target in plan.targets] == [False, True]

    def test_material_without_a_provider_record_refuses(
        self, isolated_home, monkeypatch,
    ):
        from daecore.security.key_material import _dpapi

        sealed = isolated_home / '.keystore' / 'master.dpapi'
        sealed.parent.mkdir(parents=True, exist_ok=True)
        sealed.write_bytes(b'sealed')
        monkeypatch.setattr(
            _dpapi, 'deletion_targets', lambda **_kwargs: (sealed,),
        )

        plan = km.plan_key_deletion()

        assert plan.refused is True
        assert 'no provider record' in str(plan.refusal)

    def test_journal_round_trip_rebuilds_only_the_same_home_target(
        self, provisioned, keychain_only,
    ):
        plan = km.plan_key_deletion()

        restored = km.key_deletion_plan_from_dict(plan.as_dict())

        assert restored == plan

    def test_journal_target_for_another_home_is_refused(
        self, provisioned, keychain_only,
    ):
        payload = km.plan_key_deletion().as_dict()
        payload['targets'][0]['locator'] = 'daecore.main.' + 'f' * 32

        with pytest.raises(ValueError, match='does not belong'):
            km.key_deletion_plan_from_dict(payload)

    def test_credential_backend_availability_probes_the_real_operation(
        self, fake_keyring,
    ):
        assert km.credential_backend_available() is True

        fake_keyring.fail_on.add('get')

        assert km.credential_backend_available() is False


class TestExecution:
    def test_a_refused_plan_deletes_nothing(
        self, isolated_home, keychain_only, key_material_management_authority,
    ):
        path = km.home_id_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"version": 1, "home_id": "not-a-uuid"}', encoding='utf-8')

        outcome = km.execute_key_deletion(km.plan_key_deletion())

        assert outcome.complete is False
        assert keychain_only.deletes == []

    def test_execution_removes_this_home_material(
        self, provisioned, keychain_only, key_material_management_authority,
    ):
        home_id = km.home_identity()

        outcome = km.execute_key_deletion(km.plan_key_deletion())

        assert outcome.complete is True
        assert set(outcome.as_dict().values()) == {'removed'}
        assert ('daecore', f'daecore.main.{home_id}') not in keychain_only.entries

    def test_a_sibling_home_entry_survives(
        self, provisioned, keychain_only, key_material_management_authority,
    ):
        sibling = ('daecore', 'daecore.main.' + 'b' * 32)
        keychain_only.entries[sibling] = 'cc' * 32

        km.execute_key_deletion(km.plan_key_deletion())

        assert sibling in keychain_only.entries

    def test_a_backend_failure_stops_and_reports_honestly(
        self, provisioned, keychain_only, key_material_management_authority,
    ):
        plan = km.plan_key_deletion()
        keychain_only.fail_on.add('delete')

        outcome = km.execute_key_deletion(plan)

        assert outcome.complete is False
        assert 'failed' in outcome.as_dict().values()

    def test_execution_requires_destroy_authority(self, provisioned):
        from daecore.operations.errors import OperationAuthorityError

        with pytest.raises(OperationAuthorityError):
            km.execute_key_deletion(km.plan_key_deletion())

    def test_sealed_material_is_planned_and_removed(
        self, isolated_home, monkeypatch, fake_keyring,
        key_material_provision_authority, key_material_management_authority,
    ):
        from daecore.security.key_material import _dpapi

        if not _dpapi.available():
            pytest.skip('Windows sealed storage is not available on this host')
        monkeypatch.setattr(
            km, 'provisioning_order', lambda: (km.ProviderId.WINDOWS_DPAPI,),
        )
        km.bootstrap_master()
        sealed = _dpapi.sealed_path()
        assert sealed.is_file()

        outcome = km.execute_key_deletion(km.plan_key_deletion())

        assert outcome.complete is True
        assert not sealed.exists()
