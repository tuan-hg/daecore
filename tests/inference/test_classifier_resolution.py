"""The default classifier resolves only its managed release bundle.

No network runs on the load path. A verified managed directory resolves;
an installed capability with missing bytes cannot label text.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import pytest

from daecore.inference.roles import classifier as C
from daecore.inference.roles import classifier_artifacts
from tests._helpers.classifier_artifacts import write_artifact_metadata


def _fake_onnx_bundle(d: Path) -> None:
    """Provide the files needed by ONNX availability checks."""
    d.mkdir(parents=True, exist_ok=True)
    (d / 'model.onnx').write_bytes(b'x')
    (d / 'tokenizer.json').write_text('{}', encoding='utf-8')
    write_artifact_metadata(d, architecture='direct-multilabel')


class ResolutionPrecedenceTests:
    @pytest.fixture(autouse=True)
    def _tmp(self, tmp_path, configuration_authority):
        from daecore.classifier_installation import publish_installation

        publish_installation(True)
        self.tmp = tmp_path

    def test_load_default_returns_none_fail_soft_when_nothing_staged(self):
        # The headline fail-soft guarantee: no staged bundle -> None,
        # NEVER an exception. Text stays unlabeled.
        with mock.patch.object(classifier_artifacts, 'resolve_model_dir', return_value=None):
            assert C.load_default() is None
            assert not C.available()

    def test_load_default_constructs_classifier_from_staged_dir(self):
        staged_dir = self.tmp / 'staged-bundle'
        _fake_onnx_bundle(staged_dir)
        with mock.patch.object(classifier_artifacts, 'resolve_model_dir', return_value=staged_dir), \
                mock.patch('daecore.inference.model.cache.record_runtime_bundle') as own:
            clf = C.load_default()
        assert isinstance(clf, C.FacetClassifier)
        assert clf.model_dir == staged_dir
        # The stable tag does not inherit the revision-addressed directory name.
        assert clf.version == 'classifier@2d711642'
        own.assert_called_once_with(classifier_artifacts.CLASSIFIER_BUNDLE.managed_bundle())

    def test_unresolved_architecture_is_unavailable_and_loads_fail_soft(self):
        incomplete = self.tmp / 'incomplete'
        incomplete.mkdir()
        (incomplete / 'model.onnx').write_bytes(b'x')
        (incomplete / 'tokenizer.json').write_text('{}', encoding='utf-8')
        with mock.patch.object(classifier_artifacts, 'resolve_model_dir', return_value=incomplete):
            assert not C.available()
            assert C.load_default() is None

    def test_direct_config_conflict_is_unavailable_before_model_load(self):
        direct = self.tmp / 'direct'
        direct.mkdir()
        (direct / 'model.onnx').write_bytes(b'x')
        (direct / 'tokenizer.json').write_text('{}', encoding='utf-8')
        (direct / 'config.json').write_text(
            json.dumps({
                'id2label': {
                    str(index): facet
                    for index, facet in enumerate(reversed(C.FACETS))
                },
                'num_labels': len(C.FACETS),
            }),
            encoding='utf-8',
        )
        (direct / 'classifier-metadata.json').write_text(
            json.dumps({
                'architecture': classifier_artifacts.ARCHITECTURE_DIRECT_MULTILABEL,
                'facet_order': list(C.FACETS),
                'schema_version': classifier_artifacts.ARTIFACT_METADATA_SCHEMA_VERSION,
                'tau': {facet: 0.5 for facet in C.FACETS},
                'tau_version': 'direct-calibration-v1',
            }),
            encoding='utf-8',
        )
        with mock.patch.object(classifier_artifacts, 'resolve_model_dir', return_value=direct):
            assert not C.available()
            assert C.load_default() is None
