"""Server tests use the daemon's read-only model posture and owned shutdown."""

import pytest


@pytest.fixture
def manual_memory_projection(monkeypatch):
    """Let a fixture publish explicitly without occupying the publication lease.

    Disabling wake notifications does not stop the periodic poll. Prevent
    worker startup so real correction and source coordination remains usable.
    """
    from daecore.memory.projection_outbox import OutboxDrainer

    monkeypatch.setattr(OutboxDrainer, 'start', lambda _worker: None)


@pytest.fixture(autouse=True)
def _isolated_search_cache(monkeypatch):
    """Warm-up binds a budget to the process-global dense cache and starts a
    preload; each server test gets its own cache so neither leaks onward."""
    from daecore.retrieval import dense
    from daecore.retrieval.resource_budget import DENSE_CACHE_BYTES

    monkeypatch.setattr(dense, 'DENSE_CACHE', dense.ByteCache(DENSE_CACHE_BYTES))


@pytest.fixture(autouse=True)
def _recorded_replies(monkeypatch):
    """Each reply stays paired with the internal packet it rendered."""
    from tests._helpers.replies import record_serializations

    record_serializations(monkeypatch)


@pytest.fixture(autouse=True)
def _serving_model_posture(_daecore_env_isolation, _reset_loaded_daemon_process_state, monkeypatch):
    from daecore.inference.model.assets import enforce_read_only_model_opens
    from daecore.server.lifecycle import close_serving

    enforce_read_only_model_opens()
    yield
    # Finish accepted work while its model posture and injected dependencies
    # still apply, before the root fixture resets process state and paths.
    close_serving()


@pytest.fixture
def watched_corpus(monkeypatch, request):
    from contextlib import closing
    from pathlib import Path
    from types import SimpleNamespace

    import watchdog.observers
    from watchdog.observers.polling import PollingObserver

    from daecore.config import LiveReindexConfig
    from daecore.daemon import sync_policy
    from daecore.server.lifecycle import close_serving, get_context
    from daecore.storage.index import connections, metadata
    from daecore.workspace.registry import load_registry
    from tests._helpers.serving_index import create_index
    from tests._helpers.watching import CorpusHarness, wait_for
    from tests._server_test_helpers import configured_server

    quiet = getattr(request, 'param', 50)
    configured_server(
        'schema_version = 2\n'
        '[[workspace."ws-test".sources]]\n'
        'name = "docs"\npath = "docs"\nfiles = ["/*", "!/drafts/"]\n'
        '[workspace."ws-test".discovery]\ncascade = false\n',
        live_reindex=LiveReindexConfig(quiet_window_ms=quiet, max_wait_ms=quiet),
    )
    root = Path(load_registry().get('ws-test').root_path)
    (root / 'docs').mkdir()
    observers = []

    def observer():
        # Actual dispatcher, handlers, and worker; tests supply OS events so a
        # polling cycle cannot duplicate or reorder their controlled inputs.
        instance = PollingObserver(timeout=60)
        observers.append(instance)
        return instance

    monkeypatch.setattr(watchdog.observers, 'Observer', observer)
    monkeypatch.setattr(sync_policy, 'read_sync_policy', lambda: SimpleNamespace(automatic=True))
    serving = get_context()
    base = serving.config().index_path
    create_index(base)
    with closing(connections.open_db(base)) as conn:
        metadata.set_meta(conn, 'config_hash', serving.config().registry_signature)
        metadata.set_meta(conn, 'authority_geometry_hash', serving.config().authority_geometry_hash)
        conn.commit()
    serving.watchers.start_corpus()
    assert len(observers) == 1 and observers[0].is_alive()
    yield CorpusHarness(serving, root, observers)
    close_serving()
    # Closing asks each observer to stop; its thread ends on its own schedule.
    wait_for(lambda: all(not item.is_alive() and not item.emitters for item in observers))


@pytest.fixture
def health():
    import asyncio

    import httpx

    from daecore.daemon.attachments import AttachmentRegistry, install_registry
    from daecore.server import application
    from daecore.server.lifecycle import get_context
    from tests._server_test_helpers import _BASIC_TOML, configured_server
    from tests.server._auth_support import ticket_header

    configured_server(_BASIC_TOML)
    base = get_context().config().index_path
    registry = install_registry(AttachmentRegistry())
    registry.install_attach_token('health-test')
    app = application.create_application(application.AgentFeatures(classifier_installed=True)).streamable_http_app()

    def read():
        async def request():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://localhost') as client:
                response = await client.get('/health', headers=ticket_header(registry, 'health-test'))
                assert response.status_code == 200
                return response.json()
        return asyncio.run(request())

    return base, read
