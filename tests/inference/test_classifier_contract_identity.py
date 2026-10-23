"""Label identities bind all serving inputs without rehashing weights on every read."""
import hashlib
import json
import sys
from types import SimpleNamespace

import pytest

from daecore.inference.roles import classifier, classifier_artifacts
from tests._helpers.classifier_artifacts import write_gliclass_artifact


@pytest.fixture(autouse=True)
def installed_classifier(configuration_authority):
    from daecore.classifier_installation import publish_installation

    publish_installation(True)


@pytest.mark.parametrize('changed', ['tokenizer.json', 'model.onnx', 'strict_threshold'])
def test_a_valid_changed_serving_contract_cannot_reuse_labels(tmp_path, monkeypatch, changed):
    metadata = write_gliclass_artifact(tmp_path)
    monkeypatch.setattr(classifier_artifacts, 'resolve_model_dir', lambda: tmp_path)
    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'tokenizers', SimpleNamespace())
    before = classifier.current_contract()
    assert before == classifier.FacetClassifier(tmp_path).contract_digest
    if changed == 'strict_threshold':
        metadata['threshold_tables']['contract']['values']['decision'] = 0.8
        metadata['threshold_tables']['contract']['version'] = 'changed-strict-table'
    else:
        path = tmp_path / changed
        path.write_bytes(b'changed serving bytes')
        metadata['files'][changed] = {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                     'size': path.stat().st_size}
    (tmp_path / classifier_artifacts.ARTIFACT_METADATA_FILENAME).write_text(json.dumps(metadata), encoding='utf-8')
    after = classifier.current_contract()
    assert after and before != after
    assert after == classifier.FacetClassifier(tmp_path).contract_digest


def test_current_contract_reuses_validated_identity_but_checks_managed_availability(tmp_path, monkeypatch):
    write_gliclass_artifact(tmp_path)
    monkeypatch.setattr(classifier_artifacts, 'resolve_model_dir', lambda: tmp_path)
    monkeypatch.setitem(sys.modules, 'onnxruntime', SimpleNamespace())
    monkeypatch.setitem(sys.modules, 'tokenizers', SimpleNamespace())
    hashed = []
    original = classifier_artifacts.sha256_file

    def hash_file(path):
        hashed.append(path.name)
        return original(path)

    monkeypatch.setattr(classifier_artifacts, 'sha256_file', hash_file)
    first = classifier.current_contract()
    assert first and len(hashed) == 4
    for _ in range(3):
        assert classifier.current_contract() == first
    assert len(hashed) == 4
    # This memo never overrides the artifact owner's removal/corruption verdict.
    monkeypatch.setattr(classifier_artifacts, 'resolve_model_dir', lambda: None)
    assert classifier.current_contract() is None
