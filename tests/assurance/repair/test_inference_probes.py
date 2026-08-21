"""Reranker repair probes use the same status authority as model serving."""
from __future__ import annotations

from types import SimpleNamespace

from daecore.assurance.repair.probes.inference import _check_reranker_cache
from daecore.inference import accelerator


class RerankerNoFalseWarnTests:
    """A correctly staged registered reranker reports OK instead of a spurious
    'set [reranker].lora_dir' warning, and the probed directory is the
    realization the active provider chain would actually serve."""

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

    @staticmethod
    def _no_byo(monkeypatch):
        monkeypatch.setattr(
            'daecore.config.loader.installation_lora_dir', lambda _kind: None,
        )

    def test_ok_when_staged_realization_present(self, monkeypatch):
        from daecore.inference import lora_reranker as lr

        self._no_byo(monkeypatch)
        self._chain(monkeypatch, 'CUDAExecutionProvider', 'CPUExecutionProvider')
        monkeypatch.setattr(lr, 'rerank_bundle_ready', lambda _spec: True)

        finding = _check_reranker_cache(SimpleNamespace(reranker_model=self._NAME))
        assert finding.status == 'OK'
        spec = lr.RERANK_BUNDLE_SPECS[self._NAME]
        assert str(spec.managed_bundle().dir()) in finding.message

    def test_warn_names_prepare_when_bundle_not_staged(self, monkeypatch):
        from daecore.inference import lora_reranker as lr

        self._no_byo(monkeypatch)
        self._chain(monkeypatch, 'CUDAExecutionProvider', 'CPUExecutionProvider')
        monkeypatch.setattr(lr, 'rerank_bundle_ready', lambda _spec: False)

        finding = _check_reranker_cache(SimpleNamespace(reranker_model=self._NAME))
        assert finding.status == 'WARN'
        assert 'daecore models prepare' in finding.message

    def test_probed_directory_is_the_selected_realization(self, monkeypatch):
        # A DirectML machine serves the fp32 realization from ITS bundle dir —
        # probing the CUDA realization's dir would warn about the wrong bytes.
        from daecore.inference import lora_reranker as lr

        self._no_byo(monkeypatch)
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
        self._no_byo(monkeypatch)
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

        self._no_byo(monkeypatch)
        self._hardware(monkeypatch, 'CPUExecutionProvider')
        self._chain(monkeypatch, 'CUDAExecutionProvider', 'CPUExecutionProvider')
        monkeypatch.setattr(lr, 'rerank_bundle_ready', lambda _spec: False)

        finding = _check_reranker_cache(SimpleNamespace(reranker_model=self._NAME))
        assert finding.status == 'WARN'
        assert 'daecore models prepare' in finding.message

    def test_explicit_authority_dir_is_honored(self, monkeypatch, tmp_path):
        # Resolved through the configuration authority (the same source the
        # status layer reads), never a config-object attribute — and judged
        # by the same anchor-file predicate status uses, so the two surfaces
        # can never disagree about the same directory.
        bundle = tmp_path / 'byo-bundle'
        bundle.mkdir()
        (bundle / 'tokenizer.json').write_text('{}', encoding='utf-8')
        (bundle / 'model.onnx').write_bytes(b'graph')
        monkeypatch.setattr(
            'daecore.config.loader.installation_lora_dir',
            lambda kind: str(bundle) if kind == 'reranker' else None,
        )
        finding = _check_reranker_cache(SimpleNamespace(reranker_model=self._NAME))
        assert finding.status == 'OK'
        assert str(bundle) in finding.message

    def test_unknown_daecore_id_without_configured_dir_warns(self, monkeypatch):
        self._no_byo(monkeypatch)
        cfg = SimpleNamespace(reranker_model='daecore/not-a-known-bundle')
        finding = _check_reranker_cache(cfg)
        assert finding.status == 'WARN'
        assert 'unknown bundle id' in finding.message
