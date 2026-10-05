"""Pure leaves of the residency-into-build integration.

These cover the coresident perf-regression predicate, the build-local embedder
lease, and the classifier session release. These tests need no host probe or
GPU. Native release checks use a tiny CPU identity model made by the test.
"""
from __future__ import annotations

import weakref
from types import SimpleNamespace

import pytest

from daecore.retrieval import embedders


class _FakeSession:
    def __init__(self, model_id, providers, cpu_batch_cap=None):
        self.model_id = model_id
        self.providers = providers
        self.cpu_batch_cap = cpu_batch_cap
        self.closed = 0

    def embed(self, texts, batch_size=None, parallel=None):
        return [("vec", t) for t in texts]

    def close(self):
        self.closed += 1


class TestBuildEmbedderLease:
    def _lease(
        self,
        monkeypatch,
        *,
        model_id="daecore/embed",
        providers=("WebGpuExecutionProvider",),
        cpu_batch_cap=None,
    ):
        made: list = []

        def _fake_make(providers=None, model_id=None, cpu_batch_cap=None):
            sess = _FakeSession(model_id, providers, cpu_batch_cap)
            made.append(sess)
            return sess

        monkeypatch.setattr(embedders, "make_embedder", _fake_make)
        lease = embedders._BuildEmbedderLease(
            model_id=model_id,
            providers=providers,
            cpu_batch_cap=cpu_batch_cap,
        )
        return lease, made

    def test_construction_is_lazy_no_session_until_used(self, monkeypatch):
        # Killing mutation: eager construction in __init__ -> a warm build that
        # never embeds would still build a model (the shipped invariant).
        lease, made = self._lease(monkeypatch)
        assert made == []
        assert lease.live is False
        assert lease.constructions == 0

    def test_first_use_builds_exactly_one_shared_session(self, monkeypatch):
        lease, made = self._lease(monkeypatch)
        s1 = lease.session()
        s2 = lease.session()
        list(lease.embed(["a", "b"]))
        assert s1 is s2
        assert len(made) == 1
        assert lease.constructions == 1
        assert lease.live is True

    def test_identity_is_threaded_to_make_embedder(self, monkeypatch):
        lease, made = self._lease(
            monkeypatch, model_id="daecore/x", providers=("WebGpuExecutionProvider",),
        )
        lease.session()
        assert made[0].model_id == "daecore/x"
        assert made[0].providers == ["WebGpuExecutionProvider"]

    def test_constrained_cpu_cap_is_threaded_to_make_embedder(self, monkeypatch):
        lease, made = self._lease(
            monkeypatch,
            providers=("CPUExecutionProvider",),
            cpu_batch_cap=1,
        )

        lease.session()

        assert made[0].cpu_batch_cap == 1

    def test_release_drops_the_session_and_rebuilds_on_next_use(self, monkeypatch):
        # SEQUENTIAL relies on this: after release, at most one live session
        # exists and the next pass constructs a fresh one. Killing mutation:
        # release() that keeps _session -> two sessions coexist.
        lease, made = self._lease(monkeypatch)
        lease.session()
        assert lease.live is True
        lease.release()
        assert lease.live is False
        lease.session()
        assert lease.constructions == 2
        assert len(made) == 2

    def test_release_is_idempotent_without_a_session(self, monkeypatch):
        lease, made = self._lease(monkeypatch)
        lease.release()  # never built -> no-op, no crash
        lease.release()
        assert lease.live is False
        assert made == []


@pytest.mark.parametrize('admission', [False, True])
def test_build_release_frees_native_cpu_session_before_any_later_work(tmp_path, monkeypatch, admission):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    from daecore.inference.admission_teacher import AdmissionTeacherEmbedder
    from daecore.inference.execution import MODEL_SCHEDULER
    from daecore.inference.sessions.accelerator_worker import create_resident_session

    graph = helper.make_graph([helper.make_node('Identity', ['input'], ['output'])], 'build-release',
                              [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1])],
                              [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 9
    path = tmp_path / 'identity.onnx'
    onnx.save(model, path)
    native_refs = []
    constructor = ort.InferenceSession

    def observed(*args, **kwargs):
        native = constructor(*args, **kwargs)
        native_refs.append(weakref.ref(native))
        return native

    def make(**_kwargs):
        session = create_resident_session(path, providers=['CPUExecutionProvider'], intra_op_threads=1)
        return SimpleNamespace(close=session.close)

    monkeypatch.setattr(ort, 'InferenceSession', observed)
    monkeypatch.setattr(embedders, 'make_embedder', make)
    monkeypatch.setattr(embedders, 'make_admission_embedder', lambda **kw: AdmissionTeacherEmbedder(
        make(**kw), tokenizer=None, max_tokens=512))
    lease = embedders._BuildEmbedderLease(model_id='build-release', providers=['CPUExecutionProvider'])
    try:
        if admission:
            lease.admission_session()
        else:
            lease.session()
        assert len(native_refs) == 1 and native_refs[0]() is not None
        if admission:
            lease.release_admission()
        else:
            lease.release()
        assert not lease.live and not lease.admission_live
        assert native_refs[0]() is None, 'Release must not wait for a future native operation'
    finally:
        # A failing regression must not leave its deferred native allocation alive.
        with MODEL_SCHEDULER.hold(provider='CPUExecutionProvider'):
            pass


def test_build_release_keeps_failed_owners_for_retry_and_closes_the_other_session(monkeypatch):
    calls = []
    blocked = [True]

    def close_admission():
        calls.append('admission')
        if blocked[0]:
            raise RuntimeError('release temporarily blocked')

    monkeypatch.setattr(embedders, 'make_admission_embedder', lambda **kw: SimpleNamespace(close=close_admission))
    monkeypatch.setattr(embedders, 'make_embedder', lambda **kw: SimpleNamespace(close=lambda: calls.append('dense')))
    lease = embedders._BuildEmbedderLease(model_id='release-retry')
    lease.admission_session()
    lease.session()
    with pytest.raises(ExceptionGroup, match='embedding sessions'):
        lease.release()
    assert calls == ['admission', 'dense']
    assert lease.admission_live and not lease.live
    blocked[0] = False
    lease.release()
    lease.release()
    assert calls == ['admission', 'dense', 'admission']
    assert not lease.admission_live and not lease.live

# --------------------------------------------------------------------------
# FacetClassifier.release: drop the ONNX session for sequential residency
# --------------------------------------------------------------------------
class TestClassifierRelease:
    def _clf(self, tmp_path):
        from daecore.inference.roles.classifier import FacetClassifier

        return FacetClassifier(tmp_path)

    def test_release_nulls_the_loaded_session(self, tmp_path):
        clf = self._clf(tmp_path)
        clf._session = object()
        clf._tok = object()
        clf.release()
        assert clf._session is None
        assert clf._tok is None

    def test_release_nulls_a_torch_model(self, tmp_path):
        clf = self._clf(tmp_path)
        clf._model = object()
        clf._tokenizer = object()
        clf.release()
        assert clf._model is None
        assert clf._tokenizer is None

    def test_release_is_idempotent(self, tmp_path):
        clf = self._clf(tmp_path)
        clf.release()
        clf.release()  # no session loaded -> no crash
        assert clf._session is None
