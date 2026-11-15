"""Locked daemon mode exposes diagnostics, never content or maintenance work."""
from __future__ import annotations

import pytest

import daecore.server.application as server_application
from daecore.security import lock_state
from daecore.security.lock_state import StoreLockedError
from daecore.server import boot as server_boot
from daecore.server import health as server_health
from daecore.server import transport
from daecore.server.lifecycle import get_context as serving_context


@pytest.fixture(autouse=True)
def _clear_process_lock_state():
    lock_state.clear_locked()
    yield
    lock_state.clear_locked()


def test_locked_common_boot_runs_no_content_or_maintenance_hook(monkeypatch):
    from daecore.observability import semconv

    monkeypatch.setattr(
        transport.threading, 'Thread',
        lambda **_kwargs: pytest.fail('locked mode must not start warmup'),
    )
    monkeypatch.setattr(
        semconv, 'verify_event_logs',
        lambda *_args, **_kwargs: pytest.fail('locked mode must not inspect query telemetry'),
    )
    lock_state.set_locked('test key unavailable')

    server_boot.common_boot()


def test_locked_mcp_resources_refuse_before_reading_content(monkeypatch):

    monkeypatch.setattr(
        serving_context(),
        'config',
        lambda: pytest.fail('locked resources must not resolve content config'),
    )
    lock_state.set_locked('test key unavailable')

    for resource in (
        server_application.resource_sources, server_application.resource_index_stats,
        server_application.resource_memory_stats,
    ):
        with pytest.raises(StoreLockedError):
            resource()


def test_locked_health_snapshot_does_not_try_to_open_index(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from daecore.storage.index import connections

    index = tmp_path / 'index.db'
    connections.open_db(index).close()
    monkeypatch.setattr(serving_context(), 'config', lambda: SimpleNamespace(index_path=index))
    calls: list[str] = []

    monkeypatch.setattr(
        'daecore.storage.index.connections.open_db_readonly',
        lambda *_a, **_k: calls.append('open')
        or pytest.fail('locked health must not try to decrypt the index'),
    )
    lock_state.set_locked('test key unavailable')

    assert server_health.build_health_snapshot()['last_index_duration_ms'] is None
    assert calls == []


def test_locked_health_reads_no_review_queue_and_says_why(monkeypatch):
    import json

    from daecore.server.tools.admin import health
    from tests._server_test_helpers import text_of

    monkeypatch.setattr(serving_context(), 'inspection_store',
                        lambda: pytest.fail('locked health must not open the memory store'))
    lock_state.set_locked('test key unavailable')

    packet = json.loads(text_of(health(include=['citations', 'code_references'])))

    assert packet['readiness']['memory'] == 'locked'
    reasons = {notice['code']: notice.get('reason') for notice in packet['notices']}
    assert reasons['citation_queue_unavailable'] == 'the memory store is locked'
    assert reasons['code_reference_queue_unavailable'] == 'the memory store is locked'
