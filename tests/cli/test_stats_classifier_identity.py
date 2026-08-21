"""`reports stats` — the classifier's model identity.

Split from `test_stats_capability.py`. The classifier used to report only a
yes/no while the embedder and reranker named themselves. Its identity is
owned by `classifier` (override-vs-staged precedence); the reporting layer
must ask, not re-derive."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from daecore.cli.retrieval_commands import reports
from daecore.inference import classifier as cc
from daecore.inference.model import assets as ma


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


def test_classifier_reports_a_model_identity_like_its_two_siblings(monkeypatch, tmp_path):
    """A bring-your-own bundle has no published id, so its path is the
    identity; the managed bundle names its id plus the stamped version."""
    weights = b'onnx-weights-fixture'
    spec = cc.ClassifierBundleSpec(
        bundle_id='daecore/classifier', hf_repo='org/clf', revision='d' * 40,
        onnx_file='model.onnx',
        artifacts=(ma.ArtifactFile(
            'model.onnx', 'model.onnx',
            hashlib.sha256(weights).hexdigest(), len(weights),
        ),),
    )
    staged = tmp_path / 'bundle'
    staged.mkdir()
    (staged / 'model.onnx').write_bytes(weights)
    monkeypatch.setattr(cc, 'CLASSIFIER_BUNDLE', spec)
    monkeypatch.setattr(cc, 'available', lambda: True)
    monkeypatch.setattr(cc, '_classifier_bundle_dir', lambda: staged)
    monkeypatch.setattr(cc, '_resolve_model_dir', lambda: staged)
    identity = reports._classifier_identity()
    assert spec.bundle_id in identity
    # The version shown must be the one records actually carry: without the
    # staged metadata file the classifier stamps `<tag>@<weights-hash>` under
    # the stable bundle tag — so the report and the stamp agree.
    stamped = cc.FacetClassifier(
        model_dir=staged, version_tag=cc._CLASSIFIER_BUNDLE_TAG,
    ).version
    assert stamped in identity

    monkeypatch.setattr(cc, '_resolve_model_dir', lambda: Path('/byo/bundle'))
    assert 'byo' in reports._classifier_identity()
    assert 'custom bundle' in reports._classifier_identity()

    # Unavailable is None, not a fabricated id — the panels render their own
    # "not staged" wording so an absent classifier never reads as installed.
    monkeypatch.setattr(cc, 'available', lambda: False)
    assert reports._classifier_identity() is None


def test_classifier_identity_defers_to_the_module_that_owns_resolution(monkeypatch):
    # `classifier` owns override-vs-staged precedence. Asserted behaviourally:
    # the owner's answer is substituted for one no environment could produce;
    # a surface that re-derived the rule would answer from the environment.
    monkeypatch.setattr(cc, 'resolved_model_identity', lambda: 'owner-decided')
    assert reports._classifier_identity() == 'owner-decided'
