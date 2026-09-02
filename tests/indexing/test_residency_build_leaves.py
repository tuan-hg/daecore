"""Pure leaves of the residency-into-build integration.

These are the fiddly, mutation-tested pieces the kernel composes: the
free-derived DirectML embed cap, the coresident perf-regression predicate, the
build-local embedder lease, and the classifier session release. Every test here
is host-independent (no probe, no GPU, no real model) and pins one fault model.
"""
from __future__ import annotations

from unittest import mock

from daecore.inference import residency as _res
from daecore.retrieval import indexer


# --------------------------------------------------------------------------
# _auto_dml_embed_cap_free: free-reading shrinks the VRAM-tier cap, never raises
# --------------------------------------------------------------------------
class TestAutoDmlEmbedCapFree:
    def test_idle_8gib_seq512_reproduces_the_anchor_cap_16(self):
        # Behavior: a fully idle 8 GiB card at the seq-512 calibration must
        # reproduce the measured anchor cap 16 exactly. Defect caught: a
        # mis-calibrated k or an off-by-one headroom term. Why missed: the old
        # tier cap had no free-reading input, so nothing pinned the anchor once
        # a free term was introduced. Killing mutation: change the calibration
        # divisor -> anchor != 16.
        cap = indexer._auto_dml_embed_cap_free(
            8.0 * 1024.0, _res.DEFAULT_VRAM_RESERVE_MB, 512,
        )
        assert cap == 16

    def test_free_derived_cap_only_ever_shrinks_the_total_tier(self):
        # Property: for any free <= total the free-derived cap never exceeds the
        # pure total-tier cap. Killing mutation: drop the min() / invert it ->
        # a busy card gets a bigger batch than the tier proves safe (OOM class).
        for total_gb in (8.0, 12.0, 16.0, 24.0, 48.0):
            tier = indexer._auto_dml_embed_cap(total_gb, 512)
            for free_mb in (256.0, 1200.0, 2048.0, 4096.0, total_gb * 1024.0):
                if free_mb > total_gb * 1024.0:
                    continue
                got = indexer._auto_dml_embed_cap_free(
                    free_mb, _res.DEFAULT_VRAM_RESERVE_MB, 512,
                )
                assert got <= tier, (total_gb, free_mb, got, tier)
                assert got >= 1

    def test_cap_is_monotonic_nondecreasing_in_free(self):
        # More free memory never yields a smaller batch. Killing mutation: a
        # sign flip in the headroom division reverses the ordering.
        prev = 0
        for free_mb in (600.0, 1200.0, 2048.0, 4096.0, 8192.0, 16384.0):
            got = indexer._auto_dml_embed_cap_free(
                free_mb, _res.DEFAULT_VRAM_RESERVE_MB, 512,
            )
            assert got >= prev, (free_mb, got, prev)
            prev = got

    def test_longer_sequence_shrinks_the_free_cap(self):
        # Attention memory grows with sequence length, so a longer window must
        # not raise the batch. Killing mutation: forgetting the seq scale.
        at_512 = indexer._auto_dml_embed_cap_free(6000.0, _res.DEFAULT_VRAM_RESERVE_MB, 512)
        at_1024 = indexer._auto_dml_embed_cap_free(6000.0, _res.DEFAULT_VRAM_RESERVE_MB, 1024)
        assert at_1024 <= at_512

    def test_low_free_floors_at_one_never_zero(self):
        # A nearly-exhausted card must still return a runnable batch (>=1), not
        # 0 (which downstream reads as 'no cap'). Killing mutation: drop max(1,...).
        assert indexer._auto_dml_embed_cap_free(200.0, 1024.0, 512) == 1


# --------------------------------------------------------------------------
# _resolve_dml_embed_cap: pin/disable stay probe-free; auto folds in the free read
# --------------------------------------------------------------------------
class TestResolveDmlEmbedCapWiring:
    def test_explicit_pin_wins_without_any_probe(self, monkeypatch):
        monkeypatch.setenv("DAECORE_DML_EMBED_BATCH", "40")
        vram = mock.Mock(side_effect=AssertionError("VRAM total probed under pin"))
        snap = mock.Mock(side_effect=AssertionError("free probed under pin"))
        monkeypatch.setattr(
            "daecore.inference.accelerator.detect_gpu_vram_gb", vram,
        )
        monkeypatch.setattr(indexer, "probe_memory_snapshot", snap)
        assert indexer._resolve_dml_embed_cap() == 40

    def test_disabled_returns_zero_without_any_probe(self, monkeypatch):
        monkeypatch.setenv("DAECORE_DML_EMBED_BATCH", "-1")
        vram = mock.Mock(side_effect=AssertionError("VRAM total probed under disable"))
        snap = mock.Mock(side_effect=AssertionError("free probed under disable"))
        monkeypatch.setattr(
            "daecore.inference.accelerator.detect_gpu_vram_gb", vram,
        )
        monkeypatch.setattr(indexer, "probe_memory_snapshot", snap)
        assert indexer._resolve_dml_embed_cap() == 0

    def test_auto_unknown_free_is_the_pure_total_tier(self, monkeypatch):
        # Free unknown -> no shrink; the tier cap stands (8GB tier floor 16 at
        # seq 512). Killing mutation: applying a free-cap when free is None.
        monkeypatch.setenv("DAECORE_DML_EMBED_BATCH", "0")
        monkeypatch.setattr(
            "daecore.inference.accelerator.detect_gpu_vram_gb", lambda: 8.0,
        )
        monkeypatch.setattr(
            indexer, "probe_memory_snapshot",
            lambda **_k: _res.MemorySnapshot(8192.0, None, "registry-total-only", None, None, "none"),
        )
        assert indexer._resolve_dml_embed_cap(512) == 16

    def test_auto_known_free_shrinks_below_the_total_tier(self, monkeypatch):
        # A 24 GB card (tier 48) with only ~2 GiB free must shrink well below 48.
        # Killing mutation: ignoring the free reading in auto mode -> stays 48.
        monkeypatch.setenv("DAECORE_DML_EMBED_BATCH", "0")
        monkeypatch.setattr(
            "daecore.inference.accelerator.detect_gpu_vram_gb", lambda: 24.0,
        )
        monkeypatch.setattr(
            indexer, "probe_memory_snapshot",
            lambda **_k: _res.MemorySnapshot(24576.0, 2048.0, "pynvml", 32000.0, 20000.0, "psutil"),
        )
        got = indexer._resolve_dml_embed_cap(512)
        assert got < 48
        assert got >= 1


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
