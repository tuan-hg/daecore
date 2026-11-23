"""Doctor covers an optional feature's checks only on an installation that has the feature."""
from __future__ import annotations

from types import SimpleNamespace

from daecore.assurance_runtime.builtin import NOTHING_ABSENT, AbsentFeatures, absent_features
from daecore.classifier.installation import installation_path

LABELING_HEALTH_ID = 'background.labeling.health'
CLASSIFIER_ABSENT = AbsentFeatures(frozenset({LABELING_HEALTH_ID}), frozenset({'classifier_model_unavailable'}))


def test_without_a_classifier_record_its_checks_and_reasons_are_left_out(tmp_path):
    assert absent_features(tmp_path) == CLASSIFIER_ABSENT


def test_an_installed_classifier_leaves_nothing_out(tmp_path, monkeypatch):
    monkeypatch.setattr('daecore.classifier.installation.visible', lambda home_dir=None: True)
    assert absent_features(tmp_path) is NOTHING_ABSENT


def test_a_damaged_record_leaves_nothing_out_so_its_checks_report(tmp_path):
    path = installation_path(tmp_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{not json', encoding='utf-8')
    assert absent_features(tmp_path) is NOTHING_ABSENT


def test_diagnostics_drop_an_absent_features_findings_before_the_limit(monkeypatch):
    from daecore.doctor.store import ReceiptStore

    def finding(index, health_id, reason='r'):
        return {'issue_key': f'k{index}', 'health_id': health_id, 'name': 'n', 'area': 'a',
                'scope': 's', 'state': 'open', 'reason_code': reason, 'updated_at': 't'}

    findings = ([finding(i, LABELING_HEALTH_ID) for i in range(4)]
                + [finding(9, 'models.inference.health', 'classifier_model_unavailable')]
                + [finding(i, 'other.health') for i in range(18)])
    monkeypatch.setattr('daecore.assurance.diagnostics.build_diagnostics', lambda *_a, **_k: {
        'integrity': {}, 'findings': findings, 'repairs': [], 'breaches': []})
    store = ReceiptStore.__new__(ReceiptStore)
    store._ledger = SimpleNamespace()

    shown = store.diagnostics(None, None, absent=CLASSIFIER_ABSENT)

    # The absent check's findings and the classifier's reason on a check that stays are gone;
    # the rest fit under the limit, so nothing reads as truncated.
    assert [row['health_id'] for row in shown['findings']] == ['other.health'] * 18
    assert shown['truncated'] is False
