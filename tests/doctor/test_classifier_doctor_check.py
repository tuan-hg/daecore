"""Doctor coverage for the classifier check + the reranker no-false-warn fix."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor import checks  # noqa: E402
from daecore.doctor.checks import (  # noqa: E402
    _check_classifier_cache,
    _check_reranker_cache,
)
from daecore.inference import comprehension_classifier as cc  # noqa: E402


class ClassifierCacheCheckTests:
    def test_activation_when_unstaged_and_index_exists(self, monkeypatch, tmp_path):
        # Applicable (an index exists, so facet stamping is meaningful) but the
        # bundle is not staged -> loud ACTIVATION, the inactive-applicable signal.
        monkeypatch.delenv('DAECORE_COMPREHENSION_CLASSIFIER_DIR', raising=False)
        monkeypatch.setattr(cc, '_classifier_bundle_dir', lambda: tmp_path / 'missing')
        index_path = tmp_path / 'index.db'
        index_path.write_text('x', encoding='utf-8')
        finding = _check_classifier_cache(SimpleNamespace(index_path=str(index_path)))
        assert finding.name == 'classifier'
        assert finding.status == 'ACTIVATION'
        assert 'not staged' in finding.message
        assert 'daecore runtime warm' in finding.message
        assert 'degraded' in finding.message

    def test_skip_when_unstaged_and_no_index(self, monkeypatch, tmp_path):
        # Not-yet-applicable: no index built, so stamping has nothing to stamp.
        # Staying loud here would be false noise -> SKIP.
        monkeypatch.delenv('DAECORE_COMPREHENSION_CLASSIFIER_DIR', raising=False)
        monkeypatch.setattr(cc, '_classifier_bundle_dir', lambda: tmp_path / 'missing')
        finding = _check_classifier_cache(SimpleNamespace(index_path=str(tmp_path / 'no-index.db')))
        assert finding.name == 'classifier'
        assert finding.status == 'SKIP'
        assert 'not applicable' in finding.message

    def test_ok_when_staged_bundle_present(self, monkeypatch, tmp_path):
        monkeypatch.delenv('DAECORE_COMPREHENSION_CLASSIFIER_DIR', raising=False)
        staged = tmp_path / 'comprehension-classifier'
        monkeypatch.setattr(cc, '_classifier_bundle_dir', lambda: staged)
        monkeypatch.setattr(cc, '_classifier_staged_ok', lambda d, spec: True)
        finding = _check_classifier_cache(SimpleNamespace())
        assert finding.status == 'OK'
        assert str(staged) in finding.message

    def test_ok_when_env_override_dir_exists(self, monkeypatch, tmp_path):
        env_dir = tmp_path / 'my-classifier'
        env_dir.mkdir()
        monkeypatch.setenv('DAECORE_COMPREHENSION_CLASSIFIER_DIR', str(env_dir))
        finding = _check_classifier_cache(SimpleNamespace())
        assert finding.status == 'OK'
        assert str(env_dir) in finding.message
        assert 'env override' in finding.message

    def test_warn_when_env_override_is_not_a_dir(self, monkeypatch, tmp_path):
        monkeypatch.setenv(
            'DAECORE_COMPREHENSION_CLASSIFIER_DIR', str(tmp_path / 'nope'),
        )
        finding = _check_classifier_cache(SimpleNamespace())
        assert finding.status == 'WARN'
        assert 'not a directory' in finding.message

    def test_registered_in_check_registry(self):
        names = [n for n, _fn, _arg in checks.CHECK_REGISTRY]
        assert 'classifier' in names
        assert checks.find_check('classifier') is _check_classifier_cache


class RerankerNoFalseWarnTests:
    """The fix: a correctly auto-staged default reranker reports OK instead of
    a spurious 'set DAECORE_LORA_RERANKER_DIR' WARN."""

    @staticmethod
    def _providers(monkeypatch, *providers):
        monkeypatch.setattr(
            checks,
            'detect_accelerator_status',
            lambda: SimpleNamespace(providers=tuple(providers)),
        )

    def test_ok_when_auto_staged_bundle_present(self, monkeypatch, tmp_path):
        monkeypatch.delenv('DAECORE_LORA_RERANKER_DIR', raising=False)
        from daecore.inference import lora_reranker as lr

        name = 'daecore/gte-reranker-modernbert'
        staged_dir = tmp_path / 'gte-reranker-modernbert'
        monkeypatch.setattr(lr, '_bundle_dir_for_model_id', lambda m: staged_dir)
        monkeypatch.setattr(lr, '_bundle_staged_ok', lambda d, spec: True)
        self._providers(monkeypatch, 'CUDAExecutionProvider', 'CPUExecutionProvider')

        cfg = SimpleNamespace(reranker_model=name)
        finding = _check_reranker_cache(cfg)
        assert finding.status == 'OK'
        assert str(staged_dir) in finding.message

    def test_warn_when_auto_bundle_not_staged(self, monkeypatch, tmp_path):
        monkeypatch.delenv('DAECORE_LORA_RERANKER_DIR', raising=False)
        from daecore.inference import lora_reranker as lr

        name = 'daecore/gte-reranker-modernbert'
        staged_dir = tmp_path / 'gte-reranker-modernbert'
        monkeypatch.setattr(lr, '_bundle_dir_for_model_id', lambda m: staged_dir)
        monkeypatch.setattr(lr, '_bundle_staged_ok', lambda d, spec: False)
        self._providers(monkeypatch, 'CUDAExecutionProvider', 'CPUExecutionProvider')

        cfg = SimpleNamespace(reranker_model=name)
        finding = _check_reranker_cache(cfg)
        assert finding.status == 'WARN'
        assert 'daecore runtime warm' in finding.message

    def test_skip_when_required_provider_unavailable(self, monkeypatch, tmp_path):
        # A CUDA-gated bundle on a DirectML/CPU machine can never stage or
        # serve: warm refuses before download, so a `runtime warm` hint would
        # loop forever. The check steps aside and defers to the gpu check.
        monkeypatch.delenv('DAECORE_LORA_RERANKER_DIR', raising=False)
        from daecore.inference import lora_reranker as lr

        name = 'daecore/gte-reranker-modernbert'
        staged_dir = tmp_path / 'gte-reranker-modernbert'
        monkeypatch.setattr(lr, '_bundle_dir_for_model_id', lambda m: staged_dir)
        monkeypatch.setattr(lr, '_bundle_staged_ok', lambda d, spec: False)
        self._providers(monkeypatch, 'DmlExecutionProvider', 'CPUExecutionProvider')

        cfg = SimpleNamespace(reranker_model=name)
        finding = _check_reranker_cache(cfg)
        assert finding.status == 'SKIP'
        assert 'fusion-only' in finding.message
        assert 'daecore runtime warm' not in finding.message

    def test_probe_failure_keeps_the_staging_report(self, monkeypatch, tmp_path):
        monkeypatch.delenv('DAECORE_LORA_RERANKER_DIR', raising=False)
        from daecore.inference import lora_reranker as lr

        name = 'daecore/gte-reranker-modernbert'
        staged_dir = tmp_path / 'gte-reranker-modernbert'
        monkeypatch.setattr(lr, '_bundle_dir_for_model_id', lambda m: staged_dir)
        monkeypatch.setattr(lr, '_bundle_staged_ok', lambda d, spec: False)

        def _boom():
            raise RuntimeError('probe unavailable')

        monkeypatch.setattr(checks, 'detect_accelerator_status', _boom)

        cfg = SimpleNamespace(reranker_model=name)
        finding = _check_reranker_cache(cfg)
        assert finding.status == 'WARN'
        assert 'daecore runtime warm' in finding.message

    def test_explicit_env_dir_still_honored(self, monkeypatch, tmp_path):
        bundle = tmp_path / 'byo-bundle'
        bundle.mkdir()
        monkeypatch.setenv('DAECORE_LORA_RERANKER_DIR', str(bundle))
        cfg = SimpleNamespace(reranker_model='daecore/gte-reranker-modernbert')
        finding = _check_reranker_cache(cfg)
        assert finding.status == 'OK'
        assert str(bundle) in finding.message

    def test_unknown_daecore_id_without_env_warns(self, monkeypatch):
        monkeypatch.delenv('DAECORE_LORA_RERANKER_DIR', raising=False)
        cfg = SimpleNamespace(reranker_model='daecore/not-a-known-bundle')
        finding = _check_reranker_cache(cfg)
        assert finding.status == 'WARN'
        assert 'unknown bundle id' in finding.message
