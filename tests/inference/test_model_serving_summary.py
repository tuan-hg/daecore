"""The bounded ready/degraded/unavailable serving summary.

Posture semantics over quick per-role states, and the boundedness contract:
the summary must never hash an artifact, download, or load a session — its
evidence is the publication sentinel, the persisted verification stamp, and
the staging lock, so every state below is driven through the quick probes.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from daecore.inference import model_status, profile
from daecore.inference.model_status import RoleServingState, serving_summary
from daecore.model_ids import CLASSIFIER_MODEL_ID, EMBEDDER_MODEL_ID, RERANKER_MODEL_ID


@pytest.fixture(autouse=True)
def installed_classifier(configuration_authority):
    """Setup installs the optional classifier by default."""
    from daecore.classifier.installation import publish_installation

    publish_installation(True)


class _Bundle:
    """A stand-in whose quick state is scripted per test."""

    def __init__(self, name: str):
        self.name = name


def _summary(embedder_state, reranker_state, classifier_state):
    """Drive `serving_summary` with scripted quick states."""
    states = {
        'embed': embedder_state,
        'classifier': classifier_state,
        'rerank': reranker_state,
    }

    def fake_quick_state(bundle):
        return states[bundle.name] if isinstance(bundle, _Bundle) else states["rerank"]

    with (
        patch(
            'daecore.inference.model.registry.embed_bundle',
            return_value=_Bundle('embed'),
        ),
        patch.object(
            model_status, 'bundle_quick_state', side_effect=fake_quick_state,
        ),
        patch.object(
            profile, 'active_profile',
            return_value=SimpleNamespace(profile=profile.profile_for_mode(
                'cpu' if reranker_state == 'not-applicable' else 'cuda',
            )),
        ),
        patch(
            'daecore.inference.roles.classifier_artifacts.CLASSIFIER_BUNDLE',
        ) as classifier_bundle,
    ):
        classifier_bundle.managed_bundle.return_value = _Bundle('classifier')
        return serving_summary()


def test_all_roles_stamp_trusted_is_ready():
    summary = _summary('ready', 'ready', 'ready')
    assert summary.posture == 'ready'
    assert summary.detail == ''
    assert [role.model_id for role in summary.roles] == [EMBEDDER_MODEL_ID, RERANKER_MODEL_ID, CLASSIFIER_MODEL_ID]


def test_the_classifier_is_named_like_the_other_release_models():
    from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

    # Status and health name it by the repository its pinned files come from.
    assert CLASSIFIER_MODEL_ID == CLASSIFIER_BUNDLE.hf_repo.casefold()
    assert all(name.startswith('daecore/') for name in (EMBEDDER_MODEL_ID, RERANKER_MODEL_ID, CLASSIFIER_MODEL_ID))


def test_missing_embedder_is_unavailable():
    summary = _summary('missing', 'ready', 'ready')
    assert summary.posture == 'unavailable'
    assert 'embedder missing' in summary.detail


def test_staging_embedder_is_unavailable():
    summary = _summary('staging', 'ready', 'ready')
    assert summary.posture == 'unavailable'


def test_unverified_embedder_stays_ready_but_named_in_detail():
    # A current sentinel means the bundle verified at publication; status
    # never re-hashes by design, so a stamp that cannot be written (read-only
    # model home) or predates this runtime must not read as degraded forever.
    # The state stays visible in the detail line without demoting the posture.
    summary = _summary('unverified', 'ready', 'ready')
    assert summary.posture == 'ready'
    assert 'embedder unverified' in summary.detail


def test_missing_classifier_is_a_documented_degradation():
    summary = _summary('ready', 'ready', 'missing')
    assert summary.posture == 'degraded'
    assert 'classifier missing' in summary.detail


def test_an_uninstalled_classifier_is_neither_listed_nor_a_degradation():
    from daecore.classifier.installation import publish_installation

    publish_installation(False)
    summary = _summary('ready', 'ready', 'missing')
    assert summary.posture == 'ready'
    assert [role.role for role in summary.roles] == ['embedder', 'reranker']


def test_inapplicable_reranker_does_not_degrade_the_posture():
    summary = _summary('ready', 'not-applicable', 'ready')
    assert summary.posture == 'ready'
    assert RoleServingState('reranker', 'not-applicable', RERANKER_MODEL_ID) in summary.roles


def test_uninspectable_role_reads_unknown_and_degrades():
    summary = _summary('ready', 'unknown', 'ready')
    assert summary.posture == 'degraded'
    assert 'reranker unknown' in summary.detail


def test_summary_survives_a_raising_probe():
    with (
        patch(
            'daecore.inference.model.registry.embed_bundle',
            side_effect=RuntimeError('registry unreadable'),
        ),
        patch.object(
            profile, 'active_profile',
            return_value=SimpleNamespace(profile=profile.profile_for_mode('cpu')),
        ),
        patch(
            'daecore.inference.roles.classifier_artifacts.CLASSIFIER_BUNDLE',
        ) as classifier_bundle,
    ):
        classifier_bundle.managed_bundle.side_effect = RuntimeError('boom')
        with patch.object(
            model_status, 'bundle_quick_state', return_value='ready',
        ):
            summary = serving_summary()
    assert summary.posture == 'unavailable'
    assert RoleServingState('embedder', 'unknown', EMBEDDER_MODEL_ID) in summary.roles
    assert RoleServingState('classifier', 'unknown', CLASSIFIER_MODEL_ID) in summary.roles


def test_quick_reranker_state_uses_the_persisted_profile_without_provider_probe():
    from daecore.inference.profile import profile_for_mode

    CUDA_PROFILE = profile_for_mode('cuda')

    with (
        patch(
            'daecore.inference.profile.active_profile',
            return_value=SimpleNamespace(profile=CUDA_PROFILE),
        ),
        patch(
            'daecore.inference.providers.rerank_providers',
        ) as provider_probe,
        patch.object(
            model_status, 'bundle_quick_state', return_value='ready',
        ),
    ):
        summary = model_status.serving_summary()

    assert RoleServingState('reranker', 'ready', RERANKER_MODEL_ID) in summary.roles
    provider_probe.assert_not_called()
