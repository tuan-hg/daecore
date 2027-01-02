"""An index the installed models cannot serve makes Daecore unavailable until it is rebuilt."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest
from mcp.shared.exceptions import MCPError

from daecore.retrieval.searcher import SemanticSearcher
from daecore.server import lifecycle, readiness, tool_calls
from daecore.server.tool_calls import content_access
from daecore.storage.index import connections, metadata, pointer
from daecore.storage.index.errors import SchemaMismatchError
from tests._helpers.serving_index import config_for_index, publish_index
from tests.server.test_first_build_async import _prepared_models

pytestmark = pytest.mark.usefixtures('generation_publication_authority')

# Exact reads, writes and searches alike: an index fault leaves no content tool serving.
_CONTENT_TOOLS = (('recall', True), ('remember', False), ('browse', False), ('inspect', False))


def _publish_faulty(base, key, value):
    with closing(connections.open_db(publish_index(base))) as conn:
        metadata.set_meta(conn, key, value)
        conn.commit()


def _assert_every_content_call_refused():
    for tool, needs_query in _CONTENT_TOOLS:
        with pytest.raises(MCPError) as caught:
            tool_calls.check_content_access(tool, content_readiness=needs_query)
        data = caught.value.data
        assert (data['code'], data['retryable'], data['action']) == (
            'index_fault', False, 'The operator runs `daecore refresh --all`.',
        )


@pytest.mark.parametrize(('key', 'value'), [
    ('embed_compat_contract', 'another.release.v1'),
    ('embedder_model', 'another-embedder'),
], ids=['embedding-identity', 'embedder-model'])
def test_an_index_fault_at_startup_refuses_every_content_call_until_a_rebuild(monkeypatch, tmp_path, key, value):
    _prepared_models(monkeypatch)
    base = tmp_path / 'index.db'
    _publish_faulty(base, key, value)
    with lifecycle.ServingContext(config_for_index(base)) as serving:
        monkeypatch.setattr(content_access, 'get_context', lambda: serving)
        serving.readiness.begin()
        failed = serving.readiness.wait(5)
        assert (failed.phase, failed.failure_class, failed.repair) == (
            'failed', 'index-fault', 'daecore refresh --all',
        )
        assert 'refresh --all' in failed.detail
        _assert_every_content_call_refused()
        # Nothing rebuilds behind the operator's back; the fault stays until they act.
        assert not serving.index_build_in_progress()
        publish_index(base)
        content_access.wait_content_path_ready(5)  # re-arms readiness for the new generation
        assert serving.readiness.wait(5).ready
        for tool, needs_query in _CONTENT_TOOLS:
            tool_calls.check_content_access(tool, content_readiness=needs_query)


def _overwrite(served):
    served.write_bytes(b'\0' * served.stat().st_size)


def _cut_short(served):
    served.write_bytes(served.read_bytes()[:3000])


@pytest.mark.parametrize('damage', [_overwrite, _cut_short, Path.unlink], ids=['overwritten', 'cut-short', 'missing'])
def test_an_index_file_that_cannot_be_read_at_startup_names_its_repair_until_a_rebuild(monkeypatch, tmp_path, damage):
    _prepared_models(monkeypatch)
    base = tmp_path / 'index.db'
    damage(publish_index(base))
    with lifecycle.ServingContext(config_for_index(base)) as serving:
        monkeypatch.setattr(content_access, 'get_context', lambda: serving)
        serving.readiness.begin()
        failed = serving.readiness.wait(5)
        assert (failed.failure_class, failed.repair) == ('index-fault', 'daecore refresh --all')
        assert 'index is damaged' in failed.detail and 'key' not in failed.detail
        _assert_every_content_call_refused()
        publish_index(base)
        content_access.wait_content_path_ready(5)
        assert serving.readiness.wait(5).ready


def test_the_fault_stands_while_a_refresh_repairs_the_index(tmp_path):
    """The repair first removes the pointer. Until the new index is published, tools still name the damage."""
    base = tmp_path / 'index.db'
    publish_index(base)
    coordinator = readiness.ReadinessCoordinator(SimpleNamespace(config=lambda: SimpleNamespace(index_path=base)))
    coordinator.record_index_fault(pointer.generation_token(base), 'damaged')
    pointer.unselect_generation(base)
    assert coordinator.snapshot().index_faulted and coordinator.index_fault() == 'damaged'
    publish_index(base)
    assert coordinator.index_fault() is None and not coordinator.snapshot().index_faulted


def test_a_faulty_generation_published_while_serving_makes_daecore_unavailable(monkeypatch, tmp_path):
    _prepared_models(monkeypatch)
    base = tmp_path / 'index.db'
    publish_index(base)
    with lifecycle.ServingContext(config_for_index(base)) as serving:
        monkeypatch.setattr(content_access, 'get_context', lambda: serving)
        serving.readiness.begin()
        assert serving.readiness.wait(5).ready
        _publish_faulty(base, 'embed_compat_contract', 'another.release.v1')
        # The first read that needs the index finds the fault and records it.
        with pytest.raises(SchemaMismatchError, match='does not register'):
            serving.searcher(allow_build=False)
        _assert_every_content_call_refused()
        publish_index(base)
        content_access.wait_content_path_ready(5)
        tool_calls.check_content_access('remember')


def test_damage_a_read_finds_in_the_served_generation_makes_daecore_unavailable(monkeypatch, tmp_path):
    _prepared_models(monkeypatch)
    base = tmp_path / 'index.db'
    publish_index(base)
    damage = 'Index contains malformed vector bytes. Run `daecore refresh --all` to rebuild.'

    def found_by(searcher):
        with pytest.raises(SchemaMismatchError) as caught, searcher.read_snapshot():
            raise SchemaMismatchError(damage)
        return caught.value

    with lifecycle.ServingContext(config_for_index(base)) as serving:
        monkeypatch.setattr(content_access, 'get_context', lambda: serving)
        serving.readiness.begin()
        assert serving.readiness.wait(5).ready
        served = serving.searcher(allow_build=False)
        config = serving.config()
        other = SemanticSearcher(served.db_path, embedder_model=config.embedder_model,
                                 reranker_model=config.reranker_model)
        try:
            # Damage a reader of no served generation finds refuses only its own call.
            refusal = tool_calls.content_error('recall', 'test-client', found_by(other))
            assert refusal.data['code'] == 'index_fault'
            tool_calls.check_content_access('remember')
        finally:
            other.close()
        # The served generation's reader records it, however the caller handles the error.
        found_by(served)
        _assert_every_content_call_refused()
        assert serving.readiness.snapshot().detail == damage
        publish_index(base)
        content_access.wait_content_path_ready(5)
        tool_calls.check_content_access('remember')


def test_a_fault_recorded_before_warm_up_neither_settles_it_nor_outlives_a_repair(monkeypatch, tmp_path):
    _prepared_models(monkeypatch)
    base = tmp_path / 'index.db'
    publish_index(base)
    drivers = []
    serving = SimpleNamespace(
        config=lambda: config_for_index(base), warm=lambda: None, cold_component=lambda: None,
        warmed_posture=lambda: readiness.POSTURE_FULL,
        run_background=lambda _name, driver: drivers.append(driver) or True,
    )
    coordinator = readiness.ReadinessCoordinator(serving)
    faulty = pointer.generation_token(base)
    coordinator.record_index_fault(faulty, 'Index has chunks but no vec_chunks table.')
    assert coordinator.snapshot().index_faulted
    coordinator.begin()
    publish_index(base)  # the operator's rebuild replaces the faulty generation
    # A late report from the replaced generation changes nothing.
    coordinator.record_index_fault(faulty, 'Index has chunks but no vec_chunks table.')
    assert coordinator.index_fault() is None and not coordinator.snapshot().terminal
    (driver,) = drivers
    driver()
    assert coordinator.wait(0).ready


def test_an_index_fault_never_hides_an_earlier_failure_of_another_kind(tmp_path):
    base = tmp_path / 'index.db'
    publish_index(base)
    coordinator = readiness.ReadinessCoordinator(SimpleNamespace(config=lambda: config_for_index(base)))
    coordinator.begin(locked_reason='the keychain is locked')
    coordinator.record_index_fault(pointer.generation_token(base), 'Index has chunks but no vec_chunks table.')
    assert coordinator.snapshot().failure_class == readiness.FAILURE_LOCKED
