"""Reranker repair probes use the same status authority as model serving."""
from __future__ import annotations

from types import SimpleNamespace

from daecore.assurance.repair.probes.inference import _check_reranker_cache
from daecore.inference import accelerator


class RerankerNoFalseWarnTests:
    """A correctly staged registered reranker reports OK instead of a spurious
    warning, and the probed directory is the realization the active provider
    chain would actually serve."""

    _NAME = 'daecore/gte-reranker-modernbert'

    @staticmethod
    def _hardware(monkeypatch, *providers):
        monkeypatch.setattr(
            accelerator,
            'detect_accelerator_status',
            lambda: SimpleNamespace(providers=tuple(providers), import_error=None),
        )

    @staticmethod
    def _chain(monkeypatch, *providers):
        monkeypatch.setattr(
            'daecore.inference.providers.rerank_providers',
            lambda: list(providers),
        )

    def test_ok_when_staged_realization_present(self, monkeypatch):
        from daecore.inference import lora_reranker as lr

        self._chain(monkeypatch, 'CUDAExecutionProvider', 'CPUExecutionProvider')
        monkeypatch.setattr(lr, 'rerank_bundle_ready', lambda _spec: True)

        finding = _check_reranker_cache(SimpleNamespace(reranker_model=self._NAME))
        assert finding.status == 'OK'
        spec = lr.RERANK_BUNDLE_SPECS[self._NAME]
        assert str(spec.managed_bundle().dir()) in finding.message

    def test_warn_names_prepare_when_bundle_not_staged(self, monkeypatch):
        from daecore.inference import lora_reranker as lr

        self._chain(monkeypatch, 'CUDAExecutionProvider', 'CPUExecutionProvider')
        monkeypatch.setattr(lr, 'rerank_bundle_ready', lambda _spec: False)

        finding = _check_reranker_cache(SimpleNamespace(reranker_model=self._NAME))
        assert finding.status == 'WARN'
        assert 'daecore models prepare' in finding.message

    def test_probed_directory_is_the_selected_realization(self, monkeypatch):
        # A DirectML machine serves the fp32 realization from ITS bundle dir —
        # probing the CUDA realization's dir would warn about the wrong bytes.
        from daecore.inference import lora_reranker as lr

        self._chain(monkeypatch, 'DmlExecutionProvider', 'CPUExecutionProvider')
        seen = []
        monkeypatch.setattr(
            lr, 'rerank_bundle_ready', lambda spec: seen.append(spec) or True,
        )

        finding = _check_reranker_cache(SimpleNamespace(reranker_model=self._NAME))
        assert finding.status == 'OK'
        assert [spec.realization for spec in seen] == ['dml-fp32']
        assert str(seen[0].managed_bundle().dir()) in finding.message

    def test_skip_when_the_chain_serves_no_realization(self, monkeypatch):
        # No realization's provider exists in the active serving chain (CPU-only
        # hardware, or an operator DAECORE_USE_GPU override), so the bundle can
        # never stage or serve: `models prepare` reports the same degradation,
        # so a prepare hint would loop forever. The check steps aside and
        # defers to the gpu check.
        self._chain(monkeypatch, 'CPUExecutionProvider')

        finding = _check_reranker_cache(SimpleNamespace(reranker_model=self._NAME))
        assert finding.status == 'SKIP'
        assert 'fusion-only' in finding.message
        assert 'daecore models prepare' not in finding.message

    def test_the_serving_chain_outranks_the_raw_hardware_detector(self, monkeypatch):
        # Applicability follows rerank_providers (the chain the searcher
        # serves from), not the raw accelerator detector — a stale or broken
        # detector must not flip a servable box to fusion-only.
        from daecore.inference import lora_reranker as lr

        self._hardware(monkeypatch, 'CPUExecutionProvider')
        self._chain(monkeypatch, 'CUDAExecutionProvider', 'CPUExecutionProvider')
        monkeypatch.setattr(lr, 'rerank_bundle_ready', lambda _spec: False)

        finding = _check_reranker_cache(SimpleNamespace(reranker_model=self._NAME))
        assert finding.status == 'WARN'
        assert 'daecore models prepare' in finding.message

    def test_unknown_model_id_fails_the_release_contract(self, monkeypatch):
        cfg = SimpleNamespace(reranker_model='daecore/not-a-known-bundle')
        finding = _check_reranker_cache(cfg)
        assert finding.status == 'FAIL'
        assert 'release-registered' in finding.message
