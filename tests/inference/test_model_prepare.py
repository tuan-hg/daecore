"""Shared preparation operation: honest outcomes and functional probes."""
from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.inference import model_preparation as prepare_mod
from daecore.inference.model.cache import CacheCollectionReport
from daecore.inference.model_preparation import (
    PREPARE_DEGRADED,
    PREPARE_FAILED,
    PREPARE_READY,
    prepare_models,
)

pytestmark = pytest.mark.usefixtures('configuration_authority')


@pytest.fixture
def config():
    return SimpleNamespace(
        embedder_model='daecore/embeddinggemma-300m-memory-ft-v2',
        reranker_model='daecore/ettin-150m-memory-reranker-ft-v1',
    )


@pytest.fixture
def classifier_installed(model_home, configuration_authority):
    """A managed installation that chose the optional classifier."""
    from daecore.classifier.installation import publish_installation

    return publish_installation(True)


def test_prepare_models_reports_full_readiness(
    model_home, config, monkeypatch, prepared_model_ownership, classifier_installed,
):
    from daecore.classifier.installation import read_installation

    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: None)
    result = prepare_models(config, collect=CacheCollectionReport, require_mapping=lambda _reranker: None)
    assert result.state == PREPARE_READY
    assert [outcome.state for outcome in result.roles] == [PREPARE_READY] * 3
    assert read_installation() == classifier_installed, 'preparation only reads the choice'


def test_embedder_failure_fails_the_run_and_stops(model_home, config, monkeypatch):
    def boom(model_id):
        raise RuntimeError('download refused')

    touched = []
    monkeypatch.setattr(prepare_mod, 'prepare_embedder', boom)
    monkeypatch.setattr(
        prepare_mod, 'prepare_reranker', lambda model_id: touched.append('reranker'),
    )
    result = prepare_models(config, collect=CacheCollectionReport, require_mapping=lambda _reranker: None)
    assert result.state == PREPARE_FAILED
    assert [outcome.role for outcome in result.roles] == ['embedder']
    assert 'download refused' in result.roles[0].detail
    assert touched == [], 'a failed required embedder must stop the run'


def test_a_refused_model_folder_carries_its_path_and_remedy(model_home, config, monkeypatch):
    from daecore.paths import models_home
    from daecore.private_files import ControlCustodyError

    managed = models_home() / 'managed'

    def refuse(model_id):
        raise ControlCustodyError('control path has untrusted write access', managed, 'write')

    monkeypatch.setattr(prepare_mod, 'prepare_embedder', refuse)
    result = prepare_models(config, collect=CacheCollectionReport, require_mapping=lambda _reranker: None)
    assert result.state == PREPARE_FAILED
    [outcome] = result.roles
    assert outcome.detail == "Another account can change files in Daecore's model folder"
    assert outcome.path == str(managed)
    assert outcome.remedy == "remove other accounts' write access to that folder"


def test_a_failed_queue_lock_names_its_repair_on_the_failing_row(model_home, config, monkeypatch):
    from daecore._exclusive_lock import ExecutionQueueLockError

    fault = ExecutionQueueLockError('native', 13, 5)

    def refuse(model_id):
        raise fault

    monkeypatch.setattr(prepare_mod, 'prepare_embedder', refuse)
    [outcome] = prepare_models(config, collect=CacheCollectionReport, require_mapping=lambda _reranker: None).roles
    # The fault's own text carries the repair; no hook in preparation is needed for it.
    assert (outcome.state, outcome.detail) == (PREPARE_FAILED, f'{config.embedder_model}: {fault}')
    assert outcome.detail.endswith(f'{fault.action}.')


@pytest.mark.usefixtures('classifier_installed')
def test_provider_unavailable_reranker_is_supported_degradation(
    model_home, config, monkeypatch, prepared_model_ownership,
):
    from daecore.inference.roles.lora_reranker import RerankerProviderUnavailable

    def unavailable(model_id):
        raise RerankerProviderUnavailable('CUDAExecutionProvider is unavailable')

    monkeypatch.setattr('daecore.inference.providers.rerank_providers', lambda: ['CUDAExecutionProvider', 'CPUExecutionProvider'])
    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', unavailable)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: None)
    result = prepare_models(config, collect=CacheCollectionReport, require_mapping=lambda _reranker: None)
    assert result.state == PREPARE_DEGRADED
    by_role = {outcome.role: outcome for outcome in result.roles}
    assert by_role['reranker'].state == PREPARE_DEGRADED
    assert 'search ranks results without it' in by_role['reranker'].detail
    assert by_role['classifier'].state == PREPARE_READY


@pytest.mark.usefixtures('classifier_installed')
def test_a_cpu_reranker_that_cannot_be_built_fails_preparation(model_home, config, monkeypatch):
    """A CPU reranker needs no device, so a session that would not build is a
    failure, never the degraded posture a missing accelerator allows."""
    from daecore.inference.roles.lora_reranker import RerankerProviderUnavailable

    def unbuildable(model_id):
        raise RerankerProviderUnavailable('CPUExecutionProvider could not create the registered reranker session')

    monkeypatch.setattr('daecore.inference.providers.rerank_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', unbuildable)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: None)
    result = prepare_models(config, collect=CacheCollectionReport, require_mapping=lambda _reranker: None)
    by_role = {outcome.role: outcome for outcome in result.roles}
    assert by_role['reranker'].state == PREPARE_FAILED and not result.servable


def test_a_reranker_no_packaged_mapping_reads_fails_preparation(model_home, config, monkeypatch):
    """Setup and update count a reranker ready only once the relevance mapping
    fitted to the session they probed is packaged."""
    probed = SimpleNamespace(realization='cpu-fp32')
    checked = []

    def unmapped(identity):
        checked.append(identity)
        raise RuntimeError('no packaged relevance mapping reads the cpu-fp32 reranker')

    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', lambda model_id: probed)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: None)
    result = prepare_models(config, collect=CacheCollectionReport, require_mapping=unmapped)
    by_role = {outcome.role: outcome for outcome in result.roles}
    assert checked == [probed]
    assert by_role['reranker'].state == PREPARE_FAILED and not result.servable
    assert 'relevance mapping' in by_role['reranker'].detail


@pytest.mark.usefixtures('classifier_installed')
def test_other_reranker_failure_is_a_failure_not_a_degradation(
    model_home, config, monkeypatch,
):
    def boom(model_id):
        raise RuntimeError('scores were non-finite')

    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', boom)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: None)
    result = prepare_models(config, collect=CacheCollectionReport, require_mapping=lambda _reranker: None)
    assert result.state == PREPARE_FAILED
    by_role = {outcome.role: outcome for outcome in result.roles}
    assert by_role['reranker'].state == PREPARE_FAILED
    assert by_role['classifier'].state == PREPARE_READY


@pytest.mark.usefixtures('classifier_installed')
def test_classifier_failure_degrades_but_names_its_cause(
    model_home, config, monkeypatch, prepared_model_ownership,
):
    def boom():
        raise RuntimeError('checksum mismatch on model.onnx')

    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', boom)
    result = prepare_models(config, collect=CacheCollectionReport, require_mapping=lambda _reranker: None)
    assert result.state == PREPARE_DEGRADED
    classifier = result.roles[-1]
    assert classifier.state == PREPARE_DEGRADED
    assert 'checksum mismatch' in classifier.detail


@pytest.mark.usefixtures('classifier_installed')
def test_a_broken_failure_classifier_reports_the_original_fault(
    model_home, config, monkeypatch,
):
    # `classify_failure` raising must neither mask the role's real failure
    # nor leave the outcome unbound (an UnboundLocalError escaping the run).
    # Breaking the exception type the reranker classifier isinstance-checks
    # makes that classifier itself raise on entry.
    from daecore.inference.roles import lora_reranker

    def boom(model_id):
        raise RuntimeError('the real fault')

    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', boom)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: None)
    monkeypatch.setattr(
        lora_reranker, 'RerankerProviderUnavailable', object(),  # not a type
    )
    result = prepare_models(config, collect=CacheCollectionReport, require_mapping=lambda _reranker: None)
    by_role = {outcome.role: outcome for outcome in result.roles}
    assert by_role['reranker'].state == PREPARE_FAILED
    assert 'the real fault' in by_role['reranker'].detail
    assert by_role['classifier'].state == PREPARE_READY, 'the run continues'


def test_prepare_models_refuses_disallowed_ids_before_any_work(
    model_home, monkeypatch,
):
    config = SimpleNamespace(
        embedder_model='evil/typosquat',
        reranker_model='daecore/ettin-150m-memory-reranker-ft-v1',
    )
    monkeypatch.setattr(
        prepare_mod, 'prepare_embedder',
        lambda model_id: (_ for _ in ()).throw(AssertionError('must not run')),
    )
    with pytest.raises(ValueError):
        prepare_models(config, collect=CacheCollectionReport, require_mapping=lambda _reranker: None)


@pytest.mark.usefixtures('classifier_installed')
def test_prepare_models_reports_every_outcome_through_the_observer(
    model_home, config, monkeypatch,
):
    # The observer is presentation only: it wraps each role and receives the
    # classified outcome — no exception may escape into it, so a renderer can
    # end its row with the glyph the outcome earned.
    def boom(model_id):
        raise RuntimeError('digest mismatch')

    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', boom)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: None)
    seen: list[tuple[str, str]] = []

    @contextlib.contextmanager
    def observe(role, detail):
        received = []
        yield received.append
        seen.append((role, received[0].state))

    result = prepare_models(config, observe=observe, collect=CacheCollectionReport, require_mapping=lambda _reranker: None)
    assert result.state == PREPARE_FAILED
    assert seen == [
        ('embedder', PREPARE_READY),
        ('reranker', PREPARE_FAILED),
        ('classifier', PREPARE_READY),
    ]


def test_managed_classifier_bundle_gets_the_functional_probe(
    model_home, monkeypatch, tmp_path,
):
    # Byte identity cannot prove a session still constructs after a runtime
    # change: the managed bundle's staged graph gets the same functional
    # probe, and a probe failure must surface.
    import onnx
    from onnx import TensorProto, helper

    from daecore.inference import placement

    staged = tmp_path / 'managed-classifier'
    staged.mkdir()
    # A graph that builds and runs on CPU but answers NaN for any input.
    graph = helper.make_graph(
        [helper.make_node('Add', ['x', 'nan'], ['y'])],
        'nan-classifier',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1])],
        initializer=[helper.make_tensor('nan', TensorProto.FLOAT, [1], [float('nan')])],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8),
              str(staged / 'model.onnx'))
    probed: list[tuple[Path, tuple[str, ...]]] = []
    functional_probe = placement.placement_failure

    def recorded_probe(path, providers, **kwargs):
        probed.append((Path(path), tuple(entry if isinstance(entry, str) else entry[0] for entry in providers)))
        return functional_probe(path, providers, **kwargs)

    monkeypatch.setattr(
        'daecore.inference.roles.classifier_artifacts.stage_classifier_bundle', lambda: staged,
    )
    monkeypatch.setattr(placement, 'placement_failure', recorded_probe)
    with pytest.raises(
        RuntimeError,
        match='classifier functional probe: the graph produced empty',
    ):
        prepare_mod.prepare_classifier()
    # The probe chain is the profile's bulk-classification placement filtered
    # to the artifact's registered providers — the CPU floor in an isolated
    # test home.
    assert probed == [(staged / 'model.onnx', ('CPUExecutionProvider',))]


@pytest.mark.parametrize('posteriors', [
    {'trap': float('nan')}, {'trap': 1.5}, {'trap': None},
], ids=['non-finite', 'out-of-range', 'missing-facet'])
def test_prepare_classifier_refuses_invalid_posteriors_and_releases_the_session(
    model_home, monkeypatch, tmp_path, posteriors,
):
    from daecore.inference.roles import classifier

    released = []
    answer = {**dict.fromkeys(classifier.FACETS, 0.5), **posteriors}

    class _Classifier:
        def classify(self, _text):
            return SimpleNamespace(posteriors={facet: value for facet, value in answer.items() if value is not None})

        def release(self):
            released.append(True)

    monkeypatch.setattr('daecore.inference.roles.classifier_artifacts.stage_classifier_bundle', lambda: tmp_path)
    monkeypatch.setattr('daecore.inference.placement.placement_failure', lambda path, providers=None: None)
    monkeypatch.setattr(classifier, 'load_for_preparation', lambda providers=None: _Classifier())
    with pytest.raises(RuntimeError, match='classifier functional probe returned invalid posteriors'):
        prepare_mod.prepare_classifier()
    assert released == [True]


def test_prepare_classifier_refuses_a_bundle_its_loader_cannot_load(model_home, monkeypatch, tmp_path):
    monkeypatch.setattr('daecore.inference.roles.classifier_artifacts.stage_classifier_bundle', lambda: tmp_path)
    monkeypatch.setattr('daecore.inference.placement.placement_failure', lambda path, providers=None: None)
    monkeypatch.setattr('daecore.inference.roles.classifier.load_for_preparation', lambda providers=None: None)
    with pytest.raises(RuntimeError, match='classifier functional probe: the staged bundle does not load'):
        prepare_mod.prepare_classifier()


def test_prepare_reranker_probes_the_exact_serving_session(model_home, monkeypatch):
    # The probe must construct the session shape the searcher serves from —
    # the resolved provider chain, never the CPU default (which would leave
    # the GPU-first session to pay its cold start on the first live query) —
    # and execute a real full-envelope rerank at the serving batch size.
    from daecore.inference import providers
    from daecore.inference.roles import lora_reranker

    calls: dict[str, object] = {}

    class _Instance:
        batch_size = 4
        realization = 'vulkan-fp32'
        serving_realization_sha256 = 'b' * 64

        def warmup_inputs(self, *, batch_size):
            calls['warmup_batch'] = batch_size
            return 'q', [f'p{i}' for i in range(batch_size)]

        def rerank(self, query, passages, *, batch_size):
            calls['rerank'] = (query, len(passages), batch_size)
            return [0.5] * len(passages)

    def construct(*, model_id, providers):
        calls['constructed'] = (model_id, tuple(providers))
        return _Instance()

    monkeypatch.setattr(
        providers, 'rerank_providers',
        lambda: ['WebGpuExecutionProvider', 'CPUExecutionProvider'],
    )
    monkeypatch.setattr(lora_reranker, 'make_reranker', construct)
    identity = prepare_mod.prepare_reranker('daecore/ettin-150m-memory-reranker-ft-v1')
    # The relevance-mapping check reads the session that was probed.
    assert (identity.realization, identity.serving_realization_sha256) == ('vulkan-fp32', 'b' * 64)
    assert calls['constructed'] == (
        'daecore/ettin-150m-memory-reranker-ft-v1',
        ('WebGpuExecutionProvider', 'CPUExecutionProvider'),
    )
    assert calls['warmup_batch'] == 4
    assert calls['rerank'] == ('q', 4, 4)


def test_prepare_reranker_rejects_non_finite_probe_scores(model_home, monkeypatch):
    from daecore.inference import providers
    from daecore.inference.roles import lora_reranker

    class _Instance:
        batch_size = 2

        def rerank(self, query, passages, *, batch_size):
            return [float('nan')] * len(passages)

    monkeypatch.setattr(providers, 'rerank_providers', lambda: ['CPUExecutionProvider'])
    monkeypatch.setattr(lora_reranker, 'make_reranker', lambda **_kw: _Instance())
    with pytest.raises(RuntimeError, match='invalid scores'):
        prepare_mod.prepare_reranker('daecore/ettin-150m-memory-reranker-ft-v1')


def test_prepare_models_leaves_unrelated_model_home_files_alone(
    model_home, config, monkeypatch, prepared_model_ownership,
):
    unrelated = model_home / 'models' / 'operator-copy'
    unrelated.mkdir(parents=True)
    graph = unrelated / 'model.onnx'
    graph.write_bytes(b'operator bytes')
    marker = model_home / 'warm-state.json'
    marker.write_text('{}', encoding='utf-8')
    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda _model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', lambda _model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: None)

    assert prepare_models(config, collect=CacheCollectionReport, require_mapping=lambda _reranker: None).state == PREPARE_READY
    assert graph.read_bytes() == b'operator bytes'
    assert marker.is_file()



def test_a_new_installation_prepares_two_models_and_records_no_choice(
    model_home, config, monkeypatch, prepared_model_ownership,
):
    from daecore.classifier.installation import ClassifierInstallation, read_installation

    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: pytest.fail('the classifier is opt-in'))
    result = prepare_models(config, collect=CacheCollectionReport, require_mapping=lambda _reranker: None)
    assert result.state == PREPARE_READY and result.servable
    assert [row.role for row in result.roles] == ['embedder', 'reranker']
    assert read_installation() == ClassifierInstallation(False, 0)


def test_removed_classifier_is_not_prepared_or_reenabled_by_model_repair(model_home, config, monkeypatch, prepared_model_ownership):
    from daecore.classifier.installation import publish_installation, read_installation

    state = publish_installation(False)
    monkeypatch.setattr(prepare_mod, 'prepare_embedder', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_reranker', lambda model_id: None)
    monkeypatch.setattr(prepare_mod, 'prepare_classifier', lambda: pytest.fail('an absent classifier must not be staged or probed'))
    result = prepare_models(config, collect=CacheCollectionReport, require_mapping=lambda _reranker: None)
    assert result.state == PREPARE_READY and result.servable
    assert [row.role for row in result.roles] == ['embedder', 'reranker']
    assert read_installation() == state
