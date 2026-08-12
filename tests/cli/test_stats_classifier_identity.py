"""`reports stats` — the classifier's model identity.

Split from `test_stats_capability.py`. The classifier is the third model in
the stack and reported only a yes/no while the embedder and reranker named
themselves. Its identity is owned by `comprehension_classifier`, which holds
the override-vs-staged precedence; the reporting layer must ask rather than
re-derive.
"""
from __future__ import annotations

import pytest

from daecore.cli.retrieval_commands import reports


@pytest.fixture(autouse=True)
def _isolate_home(tmp_path, monkeypatch):
    monkeypatch.setenv('DAECORE_HOME', str(tmp_path / 'home'))


def test_classifier_reports_a_model_identity_like_its_two_siblings(monkeypatch):
    """The classifier is the third model in the stack, so it names itself.

    It used to report only `classifier_available: bool` while the embedder and
    reranker carried model ids, so an operator reading the install panel saw
    two of three models. A bring-your-own bundle has no published id, so its
    path is the identity.
    """
    from pathlib import Path

    from daecore.inference import comprehension_classifier as cc

    monkeypatch.setattr(cc, 'available', lambda: True)
    monkeypatch.setattr(cc, '_resolve_model_dir', cc._classifier_bundle_dir)
    identity = reports._classifier_identity()
    assert cc.CLASSIFIER_BUNDLE.bundle_id in identity
    # The version shown must be the one records actually carry. The spec's
    # declared `classifier_version` only reaches a record when the metadata
    # file is staged; it is not, so the classifier stamps its
    # `<dir>@<weights-hash>` form and the report has to say the same thing.
    stamped = cc.ComprehensionClassifier(
        model_dir=cc._classifier_bundle_dir(),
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
    """The reporting layer must not re-derive override-vs-staged precedence.

    `comprehension_classifier` owns that rule. Asserted behaviourally: the
    owner's answer is substituted for one no environment could produce, and
    the report must still return exactly it. A surface that reimplemented the
    precedence would ignore the substitution and answer from the environment.
    """
    from daecore.inference import comprehension_classifier as cc

    monkeypatch.setattr(cc, 'resolved_model_identity', lambda: 'owner-decided')

    assert reports._classifier_identity() == 'owner-decided'
