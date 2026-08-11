"""Corpus indexed before the classifier: route to the facet-restamp owner."""
from __future__ import annotations

from unittest import mock

import pytest

from daecore.cli import drift_commands as rc
from daecore.cli.drift_planner import corpus_restamp_advised


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    # The probe honors the bring-your-own-bundle override first; a developer
    # machine with one set must not leak into these tests.
    monkeypatch.delenv('DAECORE_COMPREHENSION_CLASSIFIER_DIR', raising=False)


# --- the pure predicate ----------------------------------------------------

def test_fires_only_on_indexed_corpus_with_a_staged_bundle_and_no_anchor():
    assert corpus_restamp_advised(
        has_index=True, index_classifier_version=None, bundle_staged=True,
    )


@pytest.mark.parametrize(
    ('has_index', 'anchor', 'staged'),
    [
        # Already stamped: nothing to re-stamp.
        (True, 'mb5-v0-interim', True),
        # No staged bundle: deterministic stamps are the correct state here.
        (True, None, False),
        # No index: nothing to stamp.
        (False, None, True),
        (False, None, False),
        # An empty-string anchor is as absent as None, but only matters when a
        # bundle exists to stamp with.
        (True, '', False),
    ],
)
def test_silent_on_every_other_shape(has_index, anchor, staged):
    assert not corpus_restamp_advised(
        has_index=has_index,
        index_classifier_version=anchor,
        bundle_staged=staged,
    )


# --- the resolver ----------------------------------------------------------

def _advisory(*, anchor, has_index, staged):
    with mock.patch.object(
        rc, '_index_fingerprints', return_value=({}, anchor, has_index),
    ), mock.patch.object(
        rc, '_classifier_bundle_staged', return_value=staged,
    ):
        return rc.corpus_restamp_advisory(object())


def test_advisory_names_reclassify_all_without_suggesting_a_rebuild():
    message = _advisory(anchor=None, has_index=True, staged=True)
    assert message is not None
    assert 'memory reclassify --all' in message
    assert 'refresh --all' not in message
    assert 'Advisory only' in message


def test_advisory_is_none_when_the_index_is_already_stamped():
    assert _advisory(anchor='mb5-v0-interim', has_index=True, staged=True) is None


def test_advisory_is_none_without_a_staged_bundle():
    assert _advisory(anchor=None, has_index=True, staged=False) is None


def test_bundle_probe_reads_the_loader_sentinel(tmp_path, monkeypatch):
    """The probe must trust the same sentinel + file-set check the loader
    trusts, so a partial bundle never reads as staged — and it must never
    download to answer. The architecture/backend resolution is stubbed: this
    test pins the STAGING gate, not artifact parsing."""
    from daecore.inference import comprehension_classifier as cc

    dest = tmp_path / 'comprehension-classifier'
    monkeypatch.setattr(cc, '_classifier_bundle_dir', lambda: dest)
    monkeypatch.setattr(cc, '_resolve_artifact_architecture', lambda _d: object())
    monkeypatch.setattr(cc, '_detect_backend', lambda _d: 'onnx')
    with mock.patch('huggingface_hub.hf_hub_download') as download:
        assert rc._classifier_bundle_staged() is False
        dest.mkdir(parents=True)
        for name, _sha in cc.CLASSIFIER_BUNDLE.files:
            (dest / name).write_bytes(b'x')
        assert rc._classifier_bundle_staged() is False  # no sentinel yet
        (dest / cc._CLASSIFIER_STAGE_SENTINEL).write_text(
            cc.CLASSIFIER_BUNDLE.revision, encoding='utf-8',
        )
        assert rc._classifier_bundle_staged() is True
    download.assert_not_called()


def test_bundle_probe_honors_the_env_override_dir(tmp_path, monkeypatch):
    """Bring-your-own-bundle installs are the classifier opt-in.

    `DAECORE_COMPREHENSION_CLASSIFIER_DIR` is what the write path stamps
    with (`_resolve_model_dir` honors it FIRST), so the probe must see the
    same classifier — a staged-dir-only probe left the restamp advisory and
    the `corpus-classifier-stamps` doctor check permanently silent on the
    one install shape where they matter."""
    from daecore.inference import comprehension_classifier as cc

    override = tmp_path / 'my-clf'
    override.mkdir()
    monkeypatch.setenv('DAECORE_COMPREHENSION_CLASSIFIER_DIR', str(override))
    # No staged bundle anywhere on disk.
    monkeypatch.setattr(cc, '_classifier_bundle_dir', lambda: tmp_path / 'absent')
    monkeypatch.setattr(cc, '_resolve_artifact_architecture', lambda _d: object())
    monkeypatch.setattr(cc, '_detect_backend', lambda _d: 'onnx')

    with mock.patch('huggingface_hub.hf_hub_download') as download:
        assert rc._classifier_bundle_staged() is True
    download.assert_not_called()


# --- the reconcile surface -------------------------------------------------

def test_doctor_warns_only_when_the_advisory_applies():
    from daecore.doctor.checks import _check_corpus_classifier_stamps

    with mock.patch(
        'daecore.cli.drift_commands.corpus_restamp_state',
        return_value=('advised', 'RESTAMP-ADVICE'),
    ):
        finding = _check_corpus_classifier_stamps(object())
    assert finding.status == 'WARN'
    assert finding.message == 'RESTAMP-ADVICE'

    with mock.patch(
        'daecore.cli.drift_commands.corpus_restamp_state',
        return_value=('not-applicable', None),
    ):
        finding = _check_corpus_classifier_stamps(object())
    assert finding.status == 'SKIP'


def test_doctor_never_offers_to_fix_it():
    """The offline restamp stays operator-owned; doctor --fix must not run it."""
    from daecore.doctor.remediation import REMEDIATION_REGISTRY, SafetyTier

    entry = REMEDIATION_REGISTRY['corpus-classifier-stamps']
    assert entry.tier is SafetyTier.UNFIXABLE
    assert 'memory reclassify --all' in entry.description
    assert 'refresh --all' not in entry.description
