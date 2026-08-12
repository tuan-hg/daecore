from __future__ import annotations

import json

import pytest

from daecore.daemon.sync_policy import (
    SyncPolicyError,
    read_sync_policy,
    sync_policy_path,
    write_sync_policy,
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

    disabled = write_sync_policy(automatic=False)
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
        write_sync_policy(automatic=False)


def test_unreadable_sync_policy_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path))
    sync_policy_path().write_text('{broken', encoding='utf-8')

    with pytest.raises(SyncPolicyError, match='unreadable'):
        read_sync_policy()
