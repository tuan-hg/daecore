"""First startup publishes a valid generation or an honest refusal."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from mcp.shared.exceptions import MCPError

from daecore.server import content_access, lifecycle, model_residency, readiness
from tests._helpers.serving_index import config_for_index, publish_index

pytestmark = pytest.mark.usefixtures('generation_publication_authority')


def _settle_build(serving):
    deadline = time.monotonic() + 5
    while serving.index_build_in_progress() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert not serving.index_build_in_progress(), 'the initial build never finished'


def _prepared_models(monkeypatch):
    from daecore.inference import profile as execution_profile
    from daecore.inference.model import registry
    from daecore.memory import write_classifier

    class Model:
        def embed(self, texts, **_kwargs):
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setenv('DAECORE_RERANK_MODE', 'off')
    monkeypatch.setattr(execution_profile, 'active_profile', lambda *_a, **_k: execution_profile.ActiveProfile(execution_profile.FLOOR_PROFILE, 'record', None, None))
    monkeypatch.setattr(registry, 'embed_bundle', lambda _model: None)
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: None)
    monkeypatch.setattr(model_residency, 'make_embedder', lambda **_kw: Model())
    monkeypatch.setattr(model_residency, 'query_path_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(write_classifier, 'warm_write_classifier', lambda: None)


@pytest.mark.parametrize('failure', [False, RuntimeError('build interrupted')])
def test_failed_build_has_no_placeholder_and_the_next_request_can_retry(monkeypatch, tmp_path, failure):
    base = tmp_path / 'index.db'
    entered, release = threading.Event(), threading.Event()
    calls = 0

    def build():
        nonlocal calls
        calls += 1
        if calls == 1:
            entered.set()
            assert release.wait(5)
            if isinstance(failure, Exception):
                raise failure
            return False
        publish_index(base)
        return True

    with lifecycle.ServingContext(config_for_index(base)) as serving:
        monkeypatch.setattr(serving.index_rebuilds, 'rebuild', build)
        try:
            assert serving.searcher() is None
            assert entered.wait(5)
            with ThreadPoolExecutor(4) as pool:
                futures = [pool.submit(serving.searcher) for _ in range(4)]
                assert [future.result(1) for future in futures] == [None] * 4
            assert calls == 1
            assert not base.exists(), 'a schema-only placeholder escaped as a serving index'
            assert serving.cold_component() == 'index'
        finally:
            release.set()
        _settle_build(serving)
        assert serving.searcher() is None
        _settle_build(serving)
        reader = serving.searcher(allow_build=False)
        assert reader.generation == 1
        assert reader.chunk_count == 0
        assert serving.searcher() is reader
        assert calls == 2


def test_initial_readiness_waits_for_publication_and_tools_report_building(monkeypatch, tmp_path):
    _prepared_models(monkeypatch)
    base = tmp_path / 'index.db'
    entered, release = threading.Event(), threading.Event()

    def build():
        entered.set()
        assert release.wait(5)
        publish_index(base)
        return True

    with lifecycle.ServingContext(config_for_index(base)) as serving:
        monkeypatch.setattr(serving.index_rebuilds, 'rebuild', build)
        monkeypatch.setattr(content_access, 'get_context', lambda: serving)
        try:
            serving.readiness.begin()
            assert entered.wait(5)
            assert serving.readiness.snapshot().phase == readiness.PHASE_WARMING
            with pytest.raises(MCPError) as caught:
                content_access.check_content_access('recall', content_readiness=True)
            assert caught.value.data == {'index_building': True, 'retryable': True, 'retry_after_sec': 5}
            assert not base.exists()
        finally:
            release.set()
        assert serving.readiness.wait(5).ready
        assert serving.is_warm()
        assert serving.searcher().generation == 1


def test_external_refresh_recovers_initial_readiness_without_restarting(monkeypatch, tmp_path):
    _prepared_models(monkeypatch)
    base = tmp_path / 'index.db'
    with lifecycle.ServingContext(config_for_index(base)) as serving:
        monkeypatch.setattr(serving.index_rebuilds, 'rebuild', lambda: False)
        monkeypatch.setattr(content_access, 'get_context', lambda: serving)
        serving.readiness.begin()
        failed = serving.readiness.wait(5)
        assert failed.failure_class == readiness.FAILURE_INDEX_UNAVAILABLE
        assert failed.repair == 'daecore refresh'
        _settle_build(serving)
        serving.readiness.begin()
        assert serving.readiness.snapshot() == failed, 'unchanged failure started an automatic retry loop'
        publish_index(base)
        content_access.wait_content_path_ready(5)
        assert serving.readiness.wait(5).ready
        content_access.check_content_access('recall', content_readiness=True)
        assert serving.searcher().generation == 1


def test_shutdown_wakes_warmup_but_keeps_the_running_build_owned(monkeypatch, tmp_path):
    _prepared_models(monkeypatch)
    entered, release = threading.Event(), threading.Event()
    serving = lifecycle.ServingContext(config_for_index(tmp_path / 'index.db'))

    def build():
        entered.set()
        assert release.wait(5)
        return False

    monkeypatch.setattr(serving.index_rebuilds, 'rebuild', build)
    try:
        serving.readiness.begin()
        assert entered.wait(5)
        with pytest.raises(ExceptionGroup, match='shutdown is incomplete'):
            serving.close(timeout=0.1)
        assert serving.index_build_in_progress()
        assert serving.readiness.wait(0).terminal
    finally:
        release.set()
        serving.close(timeout=5)


@pytest.mark.parametrize('maintenance', ['quiescence', 'manual-priority'])
@pytest.mark.parametrize('index_exists', [False, True])
def test_automatic_builds_respect_maintenance_admission(monkeypatch, tmp_path, maintenance, index_exists):
    from daecore.daemon.quiescence import get_quiescence_controller
    from daecore.storage.index import generations as gens

    if maintenance == 'quiescence':
        get_quiescence_controller().request_quiescence('offline maintenance')
    else:
        monkeypatch.setattr(gens, 'manual_build_priority_requested_by_other', lambda: True)
    index_path = tmp_path / 'index.db'
    if index_exists:
        publish_index(index_path)
        monkeypatch.setenv('DAECORE_AUTO_REFRESH_ON_STALE', '1')
        monkeypatch.setattr(lifecycle, 'index_is_stale', lambda _config: True)
    calls = []
    with lifecycle.ServingContext(config_for_index(index_path)) as serving:
        monkeypatch.setattr(serving.index_rebuilds, 'rebuild', lambda: calls.append(True))
        assert (serving.searcher() is not None) is index_exists
        _settle_build(serving)
    assert calls == []


def test_running_build_yields_when_a_manual_refresh_preempts(monkeypatch, tmp_path, capsys):
    from daecore.inference.model import registry
    from daecore.inference.residency import ResidencyMode
    from daecore.retrieval import rebuild, resource_posture
    from daecore.retrieval.build.vectors import BuildCancelled

    monkeypatch.setattr(resource_posture, 'decide_daemon_build_residency',
                        lambda _cfg: SimpleNamespace(mode=ResidencyMode.CORESIDENT, reason='test'))
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: None)

    def preempted(*_a, **_kw):
        raise BuildCancelled('manual refresh holds build priority')

    monkeypatch.setattr(rebuild, 'rebuild_while_leased', preempted)
    with lifecycle.ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
        assert serving.index_rebuilds.rebuild() is False
    assert 'yielded to a manual refresh' in capsys.readouterr().err


def test_the_first_build_waits_for_a_valid_settings_file(monkeypatch, tmp_path, capsys):
    # The daemon may run on the last accepted copy, but the first generation is
    # built from the file itself, and starts once the file is fixed.
    from daecore.paths import home

    home().mkdir(parents=True, exist_ok=True)
    active = home() / 'daecore.toml'
    (home() / 'daecore.toml.last-valid').write_text('schema_version = 2\n', encoding='utf-8')
    active.write_text('schema_version = 2\n[daemon]\nkeep_runing = true\n', encoding='utf-8')
    calls = []
    with lifecycle.ServingContext(config_for_index(tmp_path / 'index.db')) as serving:
        monkeypatch.setattr(serving.index_rebuilds, 'rebuild', lambda: calls.append(True))
        serving.index_rebuilds.start_first_build()
        time.sleep(0.3)
        assert serving.index_rebuilds.first_build_in_progress() and calls == []
        active.write_text('schema_version = 2\n', encoding='utf-8')
        serving.index_rebuilds.wait_for_first_build()
    assert calls == [True]
    assert 'waits for a valid settings file' in capsys.readouterr().err
