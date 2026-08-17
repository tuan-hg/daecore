"""Locked daemon mode exposes diagnostics, never content or maintenance work."""
from __future__ import annotations

import pytest

from daecore.security import lock_state
from daecore.security.lock_state import StoreLockedError
from daecore.server import transport


@pytest.fixture(autouse=True)
def _clear_process_lock_state():
    lock_state.clear_locked()
    yield
    lock_state.clear_locked()


def test_locked_common_boot_runs_no_content_or_maintenance_hook(monkeypatch):
    from daecore.observability import query_log

    monkeypatch.setenv('DAECORE_EAGER_LOAD', '1')
    monkeypatch.setattr(
        transport.threading,
        'Thread',
        lambda **_kwargs: pytest.fail('locked mode must not start warmup'),
    )
    monkeypatch.setattr(
        query_log,
        'read_entries',
        lambda **_kwargs: pytest.fail('locked mode must not inspect query telemetry'),
    )
    lock_state.set_locked('test key unavailable')

    transport._common_boot()


def test_locked_mcp_resources_refuse_before_reading_content(monkeypatch):
    import daecore.server as server
    from daecore.observability import query_log

    monkeypatch.setattr(
        server,
        '_get_config',
        lambda: pytest.fail('locked resources must not resolve content config'),
    )
    monkeypatch.setattr(
        query_log,
        'read_eval_candidates',
        lambda **_kwargs: pytest.fail('locked resources must not read query text'),
    )
    lock_state.set_locked('test key unavailable')

    for resource in (
        server.resource_sources,
        server.resource_index_stats,
        server.resource_memory_stats,
        server.resource_eval_candidates,
    ):
        with pytest.raises(StoreLockedError):
            resource()


def test_locked_health_snapshot_does_not_try_to_open_index(monkeypatch):
    calls: list[str] = []

    monkeypatch.setattr(
        'daecore.storage.open_db_readonly',
        lambda *_args, **_kwargs: calls.append('open') or pytest.fail(
            'locked health must not try to decrypt the index'
        ),
    )
    lock_state.set_locked('test key unavailable')

    assert transport._read_last_index_duration_ms() is None
    assert calls == []
