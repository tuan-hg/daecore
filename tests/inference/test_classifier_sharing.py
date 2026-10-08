"""Resident classifier reuse preserves role policy and native session lifetime."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import pytest

from daecore.inference import profile, providers
from daecore.inference.roles import classifier as cc
from daecore.inference.roles import classifier_artifacts
from tests._helpers.memory_capacity import capacity
from tests.inference.test_classifier_resolution import _fake_onnx_bundle

CPU, CUDA = 'CPUExecutionProvider', 'CUDAExecutionProvider'
WRITE, BULK = cc.ModelRole.WRITE_CLASSIFICATION, cc.ModelRole.BULK_CLASSIFICATION


def _model_bundle(path):
    from tokenizers import Tokenizer, models

    _fake_onnx_bundle(path)
    Tokenizer(models.WordLevel({'[UNK]': 0, '[PAD]': 1}, unk_token='[UNK]')).save(
        str(path / 'tokenizer.json'),
    )


@pytest.fixture
def resident_models(tmp_path, monkeypatch):
    model = tmp_path / 'model'
    _model_bundle(model)
    built = []
    loaded = []
    circuits = profile.ProviderCircuits(tmp_path / 'circuits')

    class Session:
        def __init__(self, path, **kwargs):
            self.providers = kwargs['providers']
            self.closed = False
            built.append(self)

        def get_providers(self):
            return self.providers

        def device_memory(self):
            assert not self.closed
            return capacity(8 * 1024 ** 3)

        def close(self):
            assert not self.closed, 'one native session was released twice'
            self.closed = True

    load_default = cc.load_default

    def load(**kwargs):
        classifier = load_default(**kwargs)
        if classifier not in loaded:
            loaded.append(classifier)
        return classifier

    monkeypatch.setattr(cc, 'load_default', load)
    monkeypatch.setattr(classifier_artifacts, 'resolve_model_dir', lambda: model)
    monkeypatch.setattr(cc, 'create_resident_session', Session)
    monkeypatch.setattr(providers, 'classifier_providers', lambda role: [CUDA, CPU])
    monkeypatch.setattr(profile, 'default_circuits', lambda: circuits)
    monkeypatch.setattr('daecore.inference.model.cache.record_runtime_bundle', lambda bundle: None)
    yield built, circuits
    for classifier in loaded:
        classifier.release()


def test_resident_roles_build_once_and_build_jobs_keep_their_own_session(resident_models):
    built, _circuits = resident_models
    write = cc.load_default(role=WRITE, resident=True)
    bulk = cc.load_default(role=BULK, resident=True)
    assert write is cc.load_default(role=WRITE, resident=True)
    assert bulk is cc.load_default(role=BULK, resident=True)
    assert write is not bulk and (write._role, bulk._role) == (WRITE, BULK)
    ready = Barrier(2)

    def load(classifier):
        ready.wait(timeout=5)
        classifier._load()

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(load, [write, bulk]))
    assert len(built) == 1
    assert write._session is bulk._session
    assert write._geometry is not bulk._geometry
    build_job = cc.load_default(providers=[CPU])
    build_job._load()
    assert len(built) == 2
    assert build_job._lead_provider == CPU
    build_job.release()
    assert built[1].closed and not built[0].closed
    assert write._session is bulk._session


@pytest.mark.parametrize('transition', ['release', '_rebuild_session'])
def test_replacement_retires_every_shared_view_before_reuse(resident_models, transition):
    built, _circuits = resident_models
    write = cc.load_default(role=WRITE, resident=True)
    bulk = cc.load_default(role=BULK, resident=True)
    write._load()
    bulk._load()
    generation = bulk._session_generation
    with write._tier_lock:
        getattr(write, transition)()
    assert built[0].closed
    assert bulk._session is None
    assert bulk._session_generation > generation
    bulk._load()
    write._load()
    assert len(built) == 2
    assert bulk._session is write._session
    assert not built[1].closed


def test_a_blocked_bulk_provider_does_not_move_the_write_role(resident_models):
    built, circuits = resident_models
    write = cc.load_default(role=WRITE, resident=True)
    bulk = cc.load_default(role=BULK, resident=True)
    write._load()
    bulk._load()
    circuits.note_incident(BULK, CUDA, 'first failure')
    circuits.note_incident(BULK, CUDA, 'second failure')
    with pytest.raises(cc._SessionReplaced):
        bulk._run_direct(lambda batch: pytest.fail('the blocked tier must not run'), ['text'])
    assert bulk._lead_provider == CPU
    assert write._tiers[write._tier_index] == CUDA
    write._load()
    assert write._lead_provider == CUDA
    assert write._session is not bulk._session
    assert circuits.decide(WRITE, CUDA).use != profile.BLOCKED
    assert built[0].closed and len(built) == 3


def test_changed_provider_or_bundle_does_not_reuse_the_previous_view(resident_models, tmp_path, monkeypatch):
    first = cc.load_default(role=BULK, resident=True)
    first._load()
    cpu = cc.load_default(providers=[CPU], role=BULK, resident=True)
    cpu._load()
    assert cpu is not first and cpu._session is not first._session
    changed = tmp_path / 'changed-model'
    _model_bundle(changed)
    monkeypatch.setattr(classifier_artifacts, 'resolve_model_dir', lambda: changed)
    replacement = cc.load_default(providers=[CPU], role=BULK, resident=True)
    replacement._load()
    assert replacement._session is not cpu._session
    assert replacement.model_dir == changed
    first.release()
    cpu.release()
    assert replacement._session is not None


@pytest.mark.parametrize('explicit_first', [False, True])
def test_explicit_and_profile_placement_keep_distinct_fallbacks(resident_models, monkeypatch, explicit_first):
    vulkan = 'WebGpuExecutionProvider'
    fallback = next(item.key for item in classifier_artifacts.CLASSIFIER_BUNDLE.realizations if item.provider == vulkan)
    placement = replace(profile.placement(BULK), fallback_realizations=(fallback,))
    monkeypatch.setattr(profile, 'placement', lambda role: placement)
    monkeypatch.setattr('onnxruntime.get_available_providers', lambda: [CUDA, vulkan, CPU])
    choices = ([CUDA, CPU], None) if explicit_first else (None, [CUDA, CPU])
    first, second = [cc.load_default(providers=choice, role=BULK, resident=True) for choice in choices]
    explicit, unpinned = (first, second) if explicit_first else (second, first)
    assert explicit is not unpinned
    assert explicit._provider_tiers([CUDA, CPU]) == [CUDA, CPU]
    assert unpinned._provider_tiers([CUDA, CPU]) == [CUDA, vulkan, CPU]
    explicit._load()
    unpinned._load()
    assert explicit._session is unpinned._session
    explicit.release()
