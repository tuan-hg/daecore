"""Automatic builds can share a serving encoder. Standalone builds stay independent."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.inference import profile, providers
from daecore.inference.model import registry
from daecore.inference.roles import embedding
from daecore.retrieval.embedders import BuildEmbedderLease, make_embedder
from daecore.server import lifecycle
from tests._helpers.memory_capacity import capacity
from tests._helpers.serving_index import config_for_index


@pytest.fixture
def serving(tmp_path, monkeypatch):
    encoders = []
    active = [profile.profile_for_mode('cpu')]
    monkeypatch.setattr(profile, 'placement', lambda role: active[0].placement(role))
    monkeypatch.setattr(providers, 'placement', lambda role: active[0].placement(role))
    monkeypatch.setattr(registry, 'register_embed_model', lambda *_a, **_kw: str(tmp_path))

    class Encoder:
        def __init__(self, spec, **kwargs):
            self.model = self
            self.providers = list(kwargs['providers'])
            self.closed = 0
            encoders.append(self)

        def get_providers(self):
            return self.providers

        def tokenize(self, texts, *, input_role):
            return [SimpleNamespace(attention_mask=[1] * len(text), text=text, role=input_role) for text in texts]

        def device_memory(self):
            return capacity(16 << 30)

        def embed(self, rows, _longest):
            return iter([row.text for row in rows])

        def close(self):
            self.closed += 1

    monkeypatch.setattr(embedding, '_RoleEncoder', Encoder)
    context = lifecycle.ServingContext(config_for_index(tmp_path / 'index.db'))
    yield context, active, encoders
    context.close()


@pytest.mark.parametrize('mode, count', [('cpu', 1), ('cuda', 1), ('vulkan', 2)])
@pytest.mark.parametrize('order', ['query', 'watcher', 'concurrent'])
def test_serving_routes_share_only_matching_placements(serving, mode, count, order):
    context, active, encoders = serving
    active[0] = profile.profile_for_mode(mode)
    if order == 'concurrent':
        with ThreadPoolExecutor(max_workers=2) as pool:
            query_future = pool.submit(context._get_model)
            watcher_future = pool.submit(context._resident_delta_embedder)
            query, watcher = query_future.result(timeout=5), watcher_future.result(timeout=5)
    else:
        methods = [context._get_model, context._resident_delta_embedder]
        if order == 'watcher':
            methods.reverse()
        for method in methods:
            method()
        query, watcher = context._get_model(), context._resident_delta_embedder()
    assert len(encoders) == count
    assert (query.execution_identity == watcher.execution_identity) is (count == 1)
    assert query._geometry is not watcher._geometry
    assert list(query.embed(['question'], input_role='query')) == ['question']
    assert list(watcher.embed(['passage'])) == ['passage']
    context.close()
    assert [encoder.closed for encoder in encoders] == [1] * count


def test_build_session_does_not_borrow_from_serving(serving):
    context, _active, encoders = serving
    query = context._get_model()
    build = make_embedder(providers=['CPUExecutionProvider'])
    assert len(encoders) == 2
    assert query.execution_identity != build.execution_identity
    build.close()
    assert encoders[0].closed == 0 and encoders[1].closed == 1
    assert list(query.embed(['still live'])) == ['still live']


def _automatic_build(context, **options):
    return BuildEmbedderLease(
        model_id=context.config().embedder_model,
        embedder_factory=context.index_rebuilds.build_embedder,
        **options,
    )


@pytest.mark.parametrize('mode', ['cpu', 'cuda', 'vulkan'])
@pytest.mark.parametrize('order', ['serving', 'building', 'concurrent'])
def test_automatic_builds_keep_separate_plans_on_the_matching_serving_encoder(serving, mode, order):
    context, active, encoders = serving
    active[0] = profile.profile_for_mode(mode)
    build = _automatic_build(context)
    assert not build.live and not encoders
    if order == 'concurrent':
        with ThreadPoolExecutor(max_workers=2) as pool:
            query_job = pool.submit(context._get_model)
            build_job = pool.submit(build.session)
            query, writer = query_job.result(timeout=5), build_job.result(timeout=5)
    elif order == 'building':
        writer, query = build.session(), context._get_model()
    else:
        query, writer = context._get_model(), build.session()
    watcher = context._resident_delta_embedder()
    assert len(encoders) == (2 if mode == 'vulkan' else 1)
    assert (writer.execution_identity == query.execution_identity) is (mode != 'vulkan')
    assert writer.execution_identity == watcher.execution_identity
    assert len({id(view._geometry) for view in (writer, watcher, query)}) == 3
    assert list(build.embed(['passage'])) == ['passage']
    build.release()
    assert writer.execution_identity is None
    assert list(query.embed(['question'], input_role='query')) == ['question']
    assert list(watcher.embed(['file'])) == ['file']
    assert all(encoder.closed == 0 for encoder in encoders)
    context.close()
    assert all(encoder.closed == 1 for encoder in encoders)


def test_finished_build_cannot_keep_an_unused_encoder_resident(serving):
    context, _, encoders = serving
    build = _automatic_build(context)
    view = build.session()
    build.release()
    assert encoders[0].closed == 1 and view.execution_identity is None
    assert list(context._get_model().embed(['question'], input_role='query')) == ['question']
    assert len(encoders) == 2


@pytest.mark.parametrize('first', ['query', 'build'])
def test_a_retired_worker_cannot_supply_the_other_view(serving, first):
    context, _, encoders = serving
    build = _automatic_build(context)
    acquire, borrow = (context._get_model, build.session) if first == 'query' else (build.session, context._get_model)
    previous = acquire()
    encoders[0].execution_identity = None
    assert previous.execution_identity is None
    assert borrow().execution_identity is not None
    assert len(encoders) == 2
    build.release()
    context.close()
    assert [encoder.closed for encoder in encoders] == [1, 1]


def test_a_build_shares_the_serving_encoder_that_was_unloaded_for_lack_of_use(serving):
    context, _, encoders = serving
    query, build = context._get_model(), _automatic_build(context)
    encoders[0].execution_identity, encoders[0].unloaded = None, True
    assert query.unloaded and build.session().unloaded
    assert len(encoders) == 1, 'a second copy of the model would take its memory twice'
    build.release()
    assert encoders[0].closed == 0


@pytest.mark.parametrize('mismatch', ['realization', 'chain', 'paused'])
def test_build_does_not_borrow_an_ineligible_serving_view(serving, monkeypatch, mismatch):
    context, active, encoders = serving
    query = context._get_model()
    options = {}
    if mismatch == 'realization':
        active[0] = replace(active[0], placements=tuple(
            replace(p, realization='another-qualified-realization')
            if p.role is profile.ModelRole.CORPUS_EMBEDDING else p
            for p in active[0].placements
        ))
    elif mismatch == 'chain':
        options['providers'] = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    else:
        monkeypatch.setattr(profile, 'should_attempt', lambda _role: False)
    build = _automatic_build(context, **options)
    assert build.session().execution_identity != query.execution_identity
    build.release()
    assert [encoder.closed for encoder in encoders] == [0, 1]


@pytest.mark.usefixtures('isolated_daecore_home', 'index_and_store_write_authority', 'model_free_release')
@pytest.mark.parametrize('cancel', [False, True])
def test_service_rebuild_releases_its_view_on_publication_or_interruption(tmp_path, serving, monkeypatch, cancel):
    from daecore.config import load_config
    from daecore.retrieval import embedders
    from daecore.retrieval.build.vectors import BuildCancelled
    from daecore.storage.index.pointer import read_pointer
    from daecore.workspace.registry import Registry, WorkspaceEntry, load_registry
    from tests._authority_fixtures import docs_source_stanza, sync_authority_with_registry
    from tests._helpers.workspace_registry import register_workspace, save_registry

    root = tmp_path / 'project'
    (root / 'docs').mkdir(parents=True)
    (root / 'docs' / 'guide.md').write_text('# Guide\n\nA small file to index.\n', encoding='utf-8')
    register_workspace(WorkspaceEntry(workspace_id='ws-test', display_name='project', root_path=str(root)))
    sync_authority_with_registry({'ws-test': docs_source_stanza('ws-test')})
    # Keep the real embedding factory, lease, planner and generation switch.
    # Only model assets and execution are synthetic.
    monkeypatch.setattr(embedders, 'make_embedder', make_embedder)
    _, _, encoders = serving
    config = load_config(repo_root=root)
    builds = []
    with lifecycle.ServingContext(config) as context:
        query = context._get_model()
        identity = query.execution_identity
        create = context.index_rebuilds.build_embedder

        def observe(**options):
            view = create(**options)
            builds.append((view, view.execution_identity))
            return view

        def encode(rows, _longest):
            if rows[0].role == 'query':
                return iter([row.text for row in rows])
            if cancel:
                raise BuildCancelled('interrupted during embedding')
            return iter([[1.0] * 768 for _ in rows])

        monkeypatch.setattr(context.index_rebuilds, 'build_embedder', observe)
        monkeypatch.setattr(encoders[0], 'embed', encode)
        assert context.index_rebuilds.rebuild() is not cancel
        assert len(builds) == len(encoders) == 1
        view, original = builds[0]
        assert original == identity and view.execution_identity is None
        assert query.execution_identity == identity
        assert list(query.embed(['question'], input_role='query')) == ['question']
        if not cancel:
            assert read_pointer(config.index_path).generation == 1
            # A returning workspace reaches the scoped builder through
            # the watcher. A new file forces it to request an encoder.
            entry, = load_registry().workspaces
            save_registry(Registry((replace(entry, availability='catchup'),)))
            (root / 'docs' / 'extra.md').write_text('# More\n\nA new passage.\n', encoding='utf-8')
            assert context.watchers.apply_workspace_policy('ws-test')
            assert read_pointer(config.index_path).generation == 2
            assert len(builds) == 2 and len(encoders) == 1
            other, shared = builds[1]
            assert shared == identity and other.execution_identity is None
            assert query.execution_identity == identity
    assert encoders[0].closed == 1


def test_realization_name_is_part_of_the_sharing_contract(serving):
    context, active, encoders = serving
    context._get_model()
    active[0] = replace(active[0], placements=tuple(
        replace(p, realization='another-qualified-realization')
        if p.role is profile.ModelRole.CORPUS_EMBEDDING else p
        for p in active[0].placements
    ))
    context._resident_delta_embedder()
    assert len(encoders) == 2


def test_refused_corpus_role_detaches_only_its_view(serving, monkeypatch):
    context, _active, encoders = serving
    query, watcher = context._get_model(), context._resident_delta_embedder()
    identity = query.execution_identity
    monkeypatch.setattr(profile, 'should_attempt', lambda _role: False)
    with pytest.raises(profile.ResidencyRefused):
        context._resident_delta_embedder()
    assert watcher.execution_identity is None
    assert query.execution_identity == identity
    assert encoders[0].closed == 0
    monkeypatch.setattr(profile, 'should_attempt', lambda _role: True)
    assert context._resident_delta_embedder().execution_identity == identity
    assert len(encoders) == 1


def test_failed_placement_retirement_stays_owned_until_shutdown(serving, monkeypatch):
    context, active, encoders = serving
    previous = context._resident_delta_embedder()
    close = previous.close
    attempts = []

    def close_once_available():
        attempts.append(True)
        if len(attempts) == 1:
            raise RuntimeError('release unavailable')
        close()

    monkeypatch.setattr(previous, 'close', close_once_available)
    active[0] = profile.profile_for_mode('cuda')
    with pytest.raises(RuntimeError, match='release unavailable'):
        context._resident_delta_embedder()
    context.close()
    assert [encoder.closed for encoder in encoders] == [1, 1]
