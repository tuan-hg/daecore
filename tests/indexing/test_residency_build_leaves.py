"""Pure leaves of the residency-into-build integration.

These are the fiddly, mutation-tested pieces the kernel composes: the
free-derived DirectML embed cap, the coresident perf-regression predicate, the
build-local embedder lease, and the classifier session release. Every test here
is host-independent (no probe, no GPU, no real model) and pins one fault model.
"""
from __future__ import annotations

from daecore.retrieval import indexer

# --------------------------------------------------------------------------
# _auto_dml_embed_cap_free: free-reading shrinks the VRAM-tier cap, never raises
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# _resolve_dml_embed_cap: pin/disable stay probe-free; auto folds in the free read
# --------------------------------------------------------------------------


# --------------------------------------------------------------------------
# _coresident_perf_not_degraded: pure regression predicate for the profile write
# --------------------------------------------------------------------------
class TestCoresidentPerfNotDegraded:
    def test_missing_measurement_cannot_prove_health(self):
        # No measured ms this build -> cannot be called healthy. Killing
        # mutation: returning True on None -> profile written from nothing.
        assert indexer._coresident_perf_not_degraded(None, 10.0) is False

    def test_missing_prior_best_is_not_a_regression(self):
        # First run under a stack has no baseline; a real measurement is proof.
        assert indexer._coresident_perf_not_degraded(120.0, None) is True

    def test_within_factor_is_healthy(self):
        assert indexer._coresident_perf_not_degraded(150.0, 50.0, factor=3.0) is True

    def test_beyond_factor_is_degraded(self):
        # 4x slower than best -> degraded. THE killing mutation for
        # "profile written when degraded": flip to True here.
        assert indexer._coresident_perf_not_degraded(200.0, 50.0, factor=3.0) is False

    def test_factor_boundary_is_inclusive_healthy(self):
        assert indexer._coresident_perf_not_degraded(150.0, 50.0, factor=3.0) is True
        assert indexer._coresident_perf_not_degraded(150.01, 50.0, factor=3.0) is False


# --------------------------------------------------------------------------
# _BuildEmbedderLease: one lazy dense session, releasable and identity-pinned
# --------------------------------------------------------------------------
class _FakeSession:
    def __init__(self, model_id, providers, cpu_batch_cap=None):
        self.model_id = model_id
        self.providers = providers
        self.cpu_batch_cap = cpu_batch_cap

    def embed(self, texts, batch_size=None, parallel=None):
        return [("vec", t) for t in texts]


class TestBuildEmbedderLease:
    def _lease(
        self,
        monkeypatch,
        *,
        model_id="daecore/embed",
        providers=("DmlExecutionProvider",),
        cpu_batch_cap=None,
    ):
        made: list = []

        def _fake_make(providers=None, model_id=None, cpu_batch_cap=None):
            sess = _FakeSession(model_id, providers, cpu_batch_cap)
            made.append(sess)
            return sess

        monkeypatch.setattr(indexer, "make_embedder", _fake_make)
        lease = indexer._BuildEmbedderLease(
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
            monkeypatch, model_id="daecore/x", providers=("DmlExecutionProvider",),
        )
        lease.session()
        assert made[0].model_id == "daecore/x"
        assert made[0].providers == ["DmlExecutionProvider"]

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

# --------------------------------------------------------------------------
# FacetClassifier.release: drop the ONNX session for sequential residency
# --------------------------------------------------------------------------
class TestClassifierRelease:
    def _clf(self, tmp_path):
        from daecore.inference.classifier import FacetClassifier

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
