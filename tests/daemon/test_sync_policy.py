from __future__ import annotations

import json

import pytest

from daecore.daemon.sync_policy import (
    SyncPolicyError,
    read_sync_policy,
    replace_sync_policy,
    restore_sync_policy_preimage,
    sync_policy_path,
)


def test_missing_sync_policy_defaults_to_automatic_without_writing(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

    policy = read_sync_policy()

    assert policy.automatic is True
    assert policy.source == 'default'
    assert not sync_policy_path().exists()


def test_sync_policy_round_trips_atomically(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

    disabled = replace_sync_policy(automatic=False).policy
    reread = read_sync_policy()

    assert disabled.automatic is False
    assert reread.automatic is False
    assert reread.source == 'operator'
    payload = json.loads(sync_policy_path().read_text(encoding='utf-8'))
    assert payload['schema_version'] == 1
    assert payload['automatic'] is False


def test_sync_policy_write_reports_an_uncreatable_home(monkeypatch, tmp_path):
    blocked_home = tmp_path / 'not-a-directory'
    blocked_home.write_text('occupied', encoding='utf-8')
    monkeypatch.setenv('DAECORE_HOME', str(blocked_home))

    with pytest.raises(SyncPolicyError, match='could not create'):
        replace_sync_policy(automatic=False)


def test_unreadable_sync_policy_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    sync_policy_path().write_text('{broken', encoding='utf-8')

    with pytest.raises(SyncPolicyError, match='unreadable'):
        read_sync_policy()


@pytest.mark.parametrize(
    'payload',
    [
        {'schema_version': 2, 'automatic': True, 'updated_at': None},
        {'schema_version': 1, 'automatic': 'yes', 'updated_at': None},
        {'schema_version': 1, 'automatic': True, 'updated_at': 7},
    ],
)
def test_sync_policy_refuses_invalid_values(monkeypatch, tmp_path, payload):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    sync_policy_path().write_text(json.dumps(payload), encoding='utf-8')

    with pytest.raises(SyncPolicyError, match='unreadable'):
        read_sync_policy()


def test_schema_one_keeps_its_optional_timestamp_contract(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    sync_policy_path().write_text(
        json.dumps({'schema_version': 1, 'automatic': True}),
        encoding='utf-8',
    )

    policy = read_sync_policy()

    assert policy.automatic is True
    assert policy.updated_at is None


def test_policy_rollback_restores_unreadable_bytes_exactly(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    original = b'{broken-but-owned-policy\r\n'
    sync_policy_path().write_bytes(original)

    transition = replace_sync_policy(automatic=True)
    restore_sync_policy_preimage(transition.preimage)

    assert sync_policy_path().read_bytes() == original


def test_policy_rollback_restores_an_absent_default(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))

    transition = replace_sync_policy(automatic=True)
    restore_sync_policy_preimage(transition.preimage)

    assert transition.preimage is None
    assert not sync_policy_path().exists()


def test_policy_rollback_never_overwrites_a_newer_operator_choice(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    transition = replace_sync_policy(automatic=True)
    replace_sync_policy(automatic=False)

    with pytest.raises(SyncPolicyError, match='newer operator choice'):
        restore_sync_policy_preimage(
            transition.preimage,
            expected_current=transition.policy,
        )

    assert read_sync_policy().automatic is False
