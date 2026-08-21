"""Embedder and classifier repair-probe coverage.

The probes consume the shared model-status authority and the managed-bundle
readiness checks; every remediation hint they print must name
``daecore models prepare`` — the one operation that stages and verifies
managed bundles.
"""
from __future__ import annotations

from types import SimpleNamespace

from daecore.assurance.repair.probes.inference import (
    _check_classifier_cache,
    _check_embedder_cache,
    _check_reranker_cache,
)
from daecore.inference import classifier as cc
from daecore.inference.model.status import RoleStatus


class EmbedderCacheCheckTests:
    @staticmethod
    def _status(monkeypatch, record):
        monkeypatch.setattr(
            'daecore.inference.model.status.embedder_status',
            lambda _config: record,
        )

    def test_ok_when_managed_bundle_verified(self, monkeypatch):
        self._status(monkeypatch, RoleStatus(
            role='embedder', model_id='Alibaba-NLP/gte-modernbert-base',
            posture='managed', ready=True, state='verified',
            location='C:/models/managed/embed',
        ))
        finding = _check_embedder_cache(SimpleNamespace())
        assert finding.name == 'embedder'
        assert finding.status == 'OK'
        assert 'C:/models/managed/embed' in finding.message

    def test_warn_names_prepare_when_managed_bundle_missing(self, monkeypatch):
        self._status(monkeypatch, RoleStatus(
            role='embedder', model_id='Alibaba-NLP/gte-modernbert-base',
            posture='managed', ready=False, state='missing',
        ))
        finding = _check_embedder_cache(SimpleNamespace())
        assert finding.status == 'WARN'
        assert 'daecore models prepare' in finding.message

    def test_warn_when_custom_bundle_absent(self, monkeypatch):
        self._status(monkeypatch, RoleStatus(
            role='embedder', model_id='daecore/bge-base-lora',
            posture='custom', ready=False, state='missing',
        ))
        finding = _check_embedder_cache(SimpleNamespace())
        assert finding.status == 'WARN'
        assert 'not found locally' in finding.message


class RerankerCacheEdgeTests:
    """Failure-shape edges of the reranker probe; the mainline cases live in
    ``test_inference_probes.py``."""

    _NAME = 'daecore/gte-reranker-modernbert'

    def test_incomplete_authority_dir_fails_like_status_reports_missing(
        self, monkeypatch, tmp_path,
    ):
        # A bare directory without the loader's anchor file cannot serve;
        # `models status` calls it missing, so the probe must not call it OK.
        bundle = tmp_path / 'byo-bundle'
        bundle.mkdir()
        monkeypatch.setattr(
            'daecore.config.loader.installation_lora_dir',
            lambda kind: str(bundle) if kind == 'reranker' else None,
        )
        finding = _check_reranker_cache(SimpleNamespace(reranker_model=self._NAME))
        assert finding.status == 'FAIL'
        assert 'incomplete' in finding.message

    def test_uninspectable_provider_chain_warns_still_required(self, monkeypatch):
        # rerank_providers raising fails applicability closed (True) while no
        # realization can be selected: the probe must report the role as
        # still required with unknown provider state — never crash, never
        # excuse it as the fusion-only degradation.
        monkeypatch.setattr(
            'daecore.config.loader.installation_lora_dir', lambda _kind: None,
        )
        monkeypatch.setattr(
            'daecore.inference.providers.rerank_providers',
            lambda: (_ for _ in ()).throw(RuntimeError('probe broke')),
        )
        finding = _check_reranker_cache(SimpleNamespace(reranker_model=self._NAME))
        assert finding.status == 'WARN'
        assert 'still required' in finding.message


class ClassifierCacheCheckTests:
    def test_activation_when_unstaged_and_index_exists(self, monkeypatch, tmp_path):
        # Applicable (an index exists, so facet stamping is meaningful) but the
        # bundle is not staged -> loud ACTIVATION, the inactive-applicable signal.
        monkeypatch.delenv('DAECORE_CLASSIFIER_DIR', raising=False)
        monkeypatch.setattr(cc, 'classifier_bundle_ready', lambda: False)
        index_path = tmp_path / 'index.db'
        index_path.write_text('x', encoding='utf-8')
        finding = _check_classifier_cache(SimpleNamespace(index_path=str(index_path)))
        assert finding.name == 'classifier'
        assert finding.status == 'ACTIVATION'
        assert 'not staged' in finding.message
        assert 'daecore models prepare' in finding.message
        assert 'degraded' in finding.message

    def test_skip_when_unstaged_and_no_index(self, monkeypatch, tmp_path):
        # Not-yet-applicable: no index built, so stamping has nothing to stamp.
        # Staying loud here would be false noise -> SKIP.
        monkeypatch.delenv('DAECORE_CLASSIFIER_DIR', raising=False)
        monkeypatch.setattr(cc, 'classifier_bundle_ready', lambda: False)
        finding = _check_classifier_cache(SimpleNamespace(index_path=str(tmp_path / 'no-index.db')))
        assert finding.name == 'classifier'
        assert finding.status == 'SKIP'
        assert 'not applicable' in finding.message

    def test_ok_when_staged_bundle_verified(self, monkeypatch, tmp_path):
        # The probe reports through the SAME readiness check the loader trusts
        # (exact registered manifest + sentinel), not a bare directory listing.
        monkeypatch.delenv('DAECORE_CLASSIFIER_DIR', raising=False)
        staged = tmp_path / 'classifier'
        monkeypatch.setattr(cc, 'classifier_bundle_ready', lambda: True)
        monkeypatch.setattr(cc, '_classifier_bundle_dir', lambda: staged)
        finding = _check_classifier_cache(SimpleNamespace())
        assert finding.status == 'OK'
        assert str(staged) in finding.message

    def test_ok_when_env_override_dir_is_servable(self, monkeypatch, tmp_path):
        env_dir = tmp_path / 'my-classifier'
        env_dir.mkdir()
        monkeypatch.setenv('DAECORE_CLASSIFIER_DIR', str(env_dir))
        monkeypatch.setattr(cc, 'available', lambda: True)
        finding = _check_classifier_cache(SimpleNamespace())
        assert finding.status == 'OK'
        assert str(env_dir) in finding.message
        assert 'env override' in finding.message

    def test_warn_when_env_override_dir_is_not_servable(self, monkeypatch, tmp_path):
        # An empty or incomplete override dir silently degrades every stamp
        # to deterministic mode; bare existence must not read as OK.
        env_dir = tmp_path / 'my-classifier'
        env_dir.mkdir()
        monkeypatch.setenv('DAECORE_CLASSIFIER_DIR', str(env_dir))
        monkeypatch.setattr(cc, 'available', lambda: False)
        finding = _check_classifier_cache(SimpleNamespace())
        assert finding.status == 'WARN'
        assert 'servable' in finding.message

    def test_warn_when_env_override_is_not_a_dir(self, monkeypatch, tmp_path):
        monkeypatch.setenv(
            'DAECORE_CLASSIFIER_DIR', str(tmp_path / 'nope'),
        )
        finding = _check_classifier_cache(SimpleNamespace())
        assert finding.status == 'WARN'
        assert 'not a directory' in finding.message
