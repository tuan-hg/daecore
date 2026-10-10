"""Borrowing a serving encoder preserves each consumer's planning and lifetime."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.inference.model.registry import EMBED_MODEL_SPECS
from daecore.inference.roles import embedding
from tests._helpers.memory_capacity import capacity


@pytest.fixture
def factory(monkeypatch, tmp_path):
    encoders = []

    class Encoder:
        def __init__(self, spec, **kwargs):
            self.model = self
            self.calls = []
            self.closed = self.rebuilds = 0
            self.failure = None
            self.spec = spec
            encoders.append(self)

        def tokenize(self, texts, **kwargs):
            return [SimpleNamespace(attention_mask=[1] * len(text)) for text in texts]

        def device_memory(self):
            return capacity(16 << 30)

        def embed(self, texts, **kwargs):
            self.calls.append((tuple(texts), kwargs))
            if self.failure is not None:
                failure, self.failure = self.failure, None
                raise failure
            return iter(texts)

        def close(self):
            self.closed += 1

        def load_onnx_model(self):
            self.rebuilds += 1

    monkeypatch.setattr(embedding, '_RoleEncoder', Encoder)
    spec = next(iter(EMBED_MODEL_SPECS.values()))

    def make(**kwargs):
        values = dict(spec=spec, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'],
                      threads=1, specific_model_path=str(tmp_path))
        values.update(kwargs)
        return embedding.ManagedTextEmbedding(**values)

    return make, encoders


def test_two_planning_views_share_one_native_encoder(factory):
    make, encoders = factory
    query = make()
    watcher = make(share_with=query)
    assert len(encoders) == 1
    assert query.model is watcher.model
    assert query.execution_identity == watcher.execution_identity
    watcher._geometry.note_overflow(8, 32)
    assert watcher._geometry.rows_for(32) <= 4
    assert query._geometry.snapshot()['learned_ceilings'] == {}
    assert list(query.embed(['first', 'second'], input_role='query')) == ['first', 'second']
    assert list(watcher.embed(['passage'])) == ['passage']
    query.close()
    assert encoders[0].closed == 0
    assert list(watcher.embed(['still live'])) == ['still live']
    watcher.close()
    watcher.close()
    assert encoders[0].closed == 1


def test_retirement_during_a_siblings_memory_probe_retries_the_new_generation(factory, monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    make, encoders = factory
    query = make()
    watcher = make(share_with=query)
    entered, retired = threading.Event(), threading.Event()
    reading = query.model.device_memory
    calls = []

    def paused_reading():
        calls.append('read')
        if len(calls) == 1:
            entered.set()
            assert retired.wait(5)
            raise ValueError('accelerator session is closed')
        return reading()

    monkeypatch.setattr(query.model, 'device_memory', paused_reading)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(lambda: list(query.embed(['query'], input_role='query')))
        try:
            assert entered.wait(5)
            watcher._native.retire(watcher._native.generation)
        finally:
            retired.set()
        assert pending.result(timeout=5) == ['query']
    assert encoders[0].closed == encoders[0].rebuilds == 1
    assert query.execution_identity == watcher.execution_identity
    query.close()
    watcher.close()


def test_failed_tokenizer_preparation_cannot_allocate_a_replacement(monkeypatch):
    from daecore.inference.sessions import accelerator_worker

    encoder = object.__new__(embedding._RoleEncoder)
    encoder.input_spec = next(iter(EMBED_MODEL_SPECS.values()))
    encoder._geometry = None
    monkeypatch.setattr(embedding, 'load_tokenizer', lambda **_kw: (_ for _ in ()).throw(ValueError('bad tokenizer')))
    monkeypatch.setattr(accelerator_worker, 'create_resident_session',
                        lambda *_a, **_kw: pytest.fail('allocated before tokenizer validation'))
    with pytest.raises(ValueError, match='bad tokenizer'):
        encoder._load_onnx_model('unused', 'model.onnx', 1, providers=['CPUExecutionProvider'])


@pytest.mark.parametrize('difference', ['threads', 'provider', 'artifact', 'prefix', 'geometry', 'path'])
def test_only_the_complete_session_contract_can_share(factory, difference):
    make, encoders = factory
    first = make()
    changes = {
        'threads': {'threads': 2},
        'provider': {'providers': ['CPUExecutionProvider']},
        'artifact': {'spec': replace(first.input_spec, revision='another-artifact')},
        'prefix': {'spec': replace(first.input_spec, query_prefix='different ')},
        'geometry': {'batch_limit': 1},
        'path': {'specific_model_path': 'different-model-directory'},
    }
    second = make(share_with=first, **changes[difference])
    assert len(encoders) == 2
    assert first.execution_identity != second.execution_identity
    first.close()
    assert encoders[1].closed == 0
    second.close()


def test_worker_replacement_is_observed_by_both_views(factory):
    make, encoders = factory
    query = make()
    watcher = make(share_with=query)
    previous = query.execution_identity
    query._geometry.note_overflow(8, 32)
    watcher.model.failure = embedding.AcceleratorWorkerCrashed(exit_code=97, operation='run_session')
    assert list(watcher.embed(['changed'])) == ['changed']
    assert query.execution_identity == watcher.execution_identity != previous
    assert encoders[0].rebuilds == encoders[0].closed == 1
    assert list(query.embed(['query'], input_role='query')) == ['query']
    assert query._geometry.snapshot()['learned_ceilings'] == {32: 4}
    assert watcher._geometry.snapshot()['learned_ceilings'] == {}
    query.close()
    watcher.close()
    assert encoders[0].closed == 2


def test_frozen_embedding_cannot_reload_a_failed_encoder(factory):
    from daecore import read_posture

    make, encoders = factory
    query = make()
    query.model.failure = embedding.AcceleratorWorkerCrashed(exit_code=97, operation='run_session')
    with read_posture.bind(object()), pytest.raises(RuntimeError, match='no longer resident'):
        list(query.embed(['query'], input_role='query'))
    assert encoders[0].closed == 1 and encoders[0].rebuilds == 0
    # Closure of the window leaves the ordinary self-healing path available.
    assert list(query.embed(['query'], input_role='query')) == ['query']
    assert encoders[0].rebuilds == 1
    query.close()


def test_closed_borrower_cannot_rejoin_or_close_a_live_sibling(factory):
    make, encoders = factory
    first = make()
    sibling = make(share_with=first)
    first.close()
    with pytest.raises(ValueError, match='closed'):
        list(first.embed(['late']))
    replacement = make(share_with=first)
    assert len(encoders) == 2
    assert replacement.execution_identity != sibling.execution_identity
    sibling.close()
    replacement.close()


def test_changed_provider_options_do_not_share_an_encoder(factory, monkeypatch):
    from daecore.inference import providers

    make, encoders = factory
    first = make()
    monkeypatch.setattr(providers, 'provider_entries', lambda _providers:
                        [('CUDAExecutionProvider', {'device_id': '1', 'use_tf32': '0'}), 'CPUExecutionProvider'])
    second = make(share_with=first)
    assert len(encoders) == 2
    first.close()
    second.close()


def test_failed_retirement_must_complete_before_a_borrower_rebuilds(factory, monkeypatch):
    make, encoders = factory
    first = make()
    second = make(share_with=first)
    close = first.model.close
    attempts = []

    def flaky_close():
        attempts.append('close')
        if len(attempts) == 1:
            raise RuntimeError('release incomplete')
        close()

    monkeypatch.setattr(first.model, 'close', flaky_close)
    first.model.failure = embedding.AcceleratorWorkerCrashed(exit_code=97, operation='run_session')
    with pytest.raises(RuntimeError, match='release incomplete'):
        list(first.embed(['first']))
    assert first.execution_identity is None and second.execution_identity is None
    assert list(second.embed(['second'])) == ['second']
    assert attempts == ['close', 'close']
    assert encoders[0].rebuilds == 1
    first.close()
    second.close()


@pytest.mark.parametrize('code', ['gpu_queue_timeout', 'gpu_request_deadline', 'gpu_availability_timeout'])
def test_caller_expiry_does_not_retire_the_shared_native_session(factory, code):
    make, encoders = factory
    query = make()
    watcher = make(share_with=query)
    before = query.execution_identity
    watcher.model.failure = embedding.AcceleratorError(code)
    with pytest.raises(embedding.AcceleratorError):
        list(watcher.embed(['late']))
    assert query.execution_identity == watcher.execution_identity == before
    assert encoders[0].closed == encoders[0].rebuilds == 0
    assert list(query.embed(['still warm'])) == ['still warm']
    query.close()
    watcher.close()
