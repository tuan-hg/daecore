"""Corpus indexed before the classifier: route to the facet-restamp owner."""
from __future__ import annotations

import dataclasses
import hashlib
from unittest import mock

import pytest

from daecore.cli import drift_commands as rc
from daecore.cli.drift_planner import corpus_restamp_advised
from daecore.inference import classifier as cc
from daecore.inference.model import assets as ma


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))
    # The probe honors the bring-your-own-bundle override first; a developer
    # machine with one set must not leak into these tests.
    monkeypatch.delenv('DAECORE_CLASSIFIER_DIR', raising=False)


# --- the pure predicate ----------------------------------------------------

def test_fires_only_on_indexed_corpus_with_a_staged_bundle_and_no_anchor():
    assert corpus_restamp_advised(
        has_index=True, index_classifier_version=None, bundle_staged=True,
    )


@pytest.mark.parametrize(
    ('has_index', 'anchor', 'staged'),
    [
        (True, 'mb5-v0-interim', True),   # already stamped: nothing to do
        (True, None, False),              # no bundle: deterministic is correct
        (False, None, True),              # no index: nothing to stamp
        (False, None, False),
        (True, '', False),                # empty anchor is as absent as None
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


def test_bundle_probe_reads_the_shared_verification(tmp_path, monkeypatch):
    """The probe must trust the same exact-manifest verification the loader
    trusts (partial or unverified bundles never read as staged) and must
    never download to answer. Architecture/backend resolution is stubbed:
    this pins the STAGING gate, not artifact parsing."""
    contents = {'model.onnx': b'onnx-bytes', 'tokenizer.json': b'{"tok": 1}'}
    spec = dataclasses.replace(
        cc.CLASSIFIER_BUNDLE,
        artifacts=tuple(
            ma.ArtifactFile(
                name, name, hashlib.sha256(data).hexdigest(), len(data),
            )
            for name, data in contents.items()
        ),
    )
    monkeypatch.setattr(cc, 'CLASSIFIER_BUNDLE', spec)
    dest = spec.managed_bundle().dir()
    monkeypatch.setattr(cc, '_resolve_artifact_architecture', lambda _d: object())
    monkeypatch.setattr(cc, '_detect_backend', lambda _d: 'onnx')
    with mock.patch('huggingface_hub.hf_hub_download') as download:
        assert rc._classifier_bundle_staged() is False
        dest.mkdir(parents=True)
        for name, data in contents.items():
            (dest / name).write_bytes(data)
        assert rc._classifier_bundle_staged() is False  # no sentinel yet
        ma.write_bundle_sentinel(spec.managed_bundle())
        assert rc._classifier_bundle_staged() is True
    download.assert_not_called()


def test_bundle_probe_honors_the_env_override_dir(tmp_path, monkeypatch):
    """`DAECORE_CLASSIFIER_DIR` is what the write path stamps with
    (`_resolve_model_dir` honors it FIRST), so the probe must see the same
    classifier — a staged-dir-only probe left the restamp advisory silent on
    the one install shape where it matters."""
    override = tmp_path / 'my-clf'
    override.mkdir()
    monkeypatch.setenv('DAECORE_CLASSIFIER_DIR', str(override))
    # No staged bundle anywhere on disk.
    monkeypatch.setattr(cc, '_classifier_bundle_dir', lambda: tmp_path / 'absent')
    monkeypatch.setattr(cc, '_resolve_artifact_architecture', lambda _d: object())
    monkeypatch.setattr(cc, '_detect_backend', lambda _d: 'onnx')

    with mock.patch('huggingface_hub.hf_hub_download') as download:
        assert rc._classifier_bundle_staged() is True
    download.assert_not_called()
