"""Classifier disk and graph contracts, tested without opening an inference engine."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from daecore.classifier.facets import CLASSIFIER_FACETS as FACETS
from daecore.inference.roles.classifier_artifacts import (
    resolve_artifact_contract,
    validate_onnx_session_geometry,
)
from tests._helpers.classifier_artifacts import write_artifact_metadata, write_gliclass_artifact


class ArtifactMetadataContractTests:
    def test_direct_artifact_requires_exact_metadata_contract(self, subtests):
        malformed = (
            '{',
            json.dumps({
                'schema_version': 1,
                'facet_order': list(FACETS),
            }),
            json.dumps({
                'schema_version': 2,
                'architecture': 'direct-multilabel',
                'facet_order': list(FACETS),
            }),
            json.dumps({
                'schema_version': 1,
                'architecture': 'direct-multilabel',
                'facet_order': list(reversed(FACETS)),
            }),
            json.dumps({
                'schema_version': 1,
                'architecture': 'gliclass',
                'facet_order': list(FACETS),
            }),
        )
        for raw in malformed:
            with subtests.test(raw=raw), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                (d / 'classifier-metadata.json').write_text(
                    raw, encoding='utf-8',
                )
                with pytest.raises(ValueError, match='classifier metadata'):
                    resolve_artifact_contract(d)

    def test_a_bundle_without_metadata_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'config.json').write_text(
                json.dumps({
                    'label2id': {
                        facet: index for index, facet in enumerate(FACETS)
                    },
                }),
                encoding='utf-8',
            )
            with pytest.raises(ValueError, match='classifier metadata'):
                resolve_artifact_contract(d)

    def test_direct_artifact_rejects_missing_calibration(self, subtests):
        bad_calibrations = ({},)
        for calibration in bad_calibrations:
            with (
                subtests.test(calibration=calibration),
                tempfile.TemporaryDirectory() as tmp,
            ):
                d = Path(tmp)
                (d / 'config.json').write_text('{}', encoding='utf-8')
                metadata = {
                    'schema_version': 1,
                    'architecture': 'direct-multilabel',
                    'facet_order': list(FACETS),
                    **calibration,
                }
                (d / 'classifier-metadata.json').write_text(
                    json.dumps(metadata),
                    encoding='utf-8',
                )
                with pytest.raises(ValueError, match='metadata'):
                    resolve_artifact_contract(d)

    def test_direct_artifact_rejects_each_conflicting_config_declaration(self, subtests):
        conflicts = (
            {'id2label': {
                str(index): facet
                for index, facet in enumerate(reversed(FACETS))
            }},
            {'num_labels': len(FACETS) - 1},
            {'problem_type': 'single_label_classification'},
            {'label2id': {}},
        )
        for conflict in conflicts:
            with (
                subtests.test(conflict=conflict),
                tempfile.TemporaryDirectory() as tmp,
            ):
                d = Path(tmp)
                write_artifact_metadata(
                    d,
                    architecture='direct-multilabel',
                )
                config = json.loads(
                    (d / 'config.json').read_text(encoding='utf-8')
                )
                config.update(conflict)
                (d / 'config.json').write_text(
                    json.dumps(config),
                    encoding='utf-8',
                )
                with pytest.raises(ValueError, match='config'):
                    resolve_artifact_contract(d)

    def test_gliclass_requires_distinct_threshold_table_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            metadata = write_gliclass_artifact(d)
            tables = metadata['threshold_tables']
            tables['recall_leaning']['version'] = tables['contract']['version']
            (d / 'classifier-metadata.json').write_text(
                json.dumps(metadata),
                encoding='utf-8',
            )
            with pytest.raises(ValueError, match='GLiClass threshold tables require distinct version'):
                resolve_artifact_contract(d)

    @pytest.mark.parametrize("replacement,diagnostic", [(b"changed-gliclass-onnx", "size"),
                                                        (b"x" * len(b"gliclass-onnx"), "checksum")])
    def test_gliclass_rejects_a_changed_hash_bound_file(self, replacement, diagnostic):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_gliclass_artifact(d)
            resolve_artifact_contract(d)
            (d / 'model.onnx').write_bytes(replacement)
            with pytest.raises(ValueError, match=diagnostic):
                resolve_artifact_contract(d)


class OnnxGeometryTests:
    class _Node:
        def __init__(self, name, shape, type_name):
            self.name = name
            self.shape = shape
            self.type = type_name

    class _GeometrySession:
        def __init__(self, *, sequence_dim='sequence', classes=5):
            self._inputs = [
                OnnxGeometryTests._Node(
                    'input_ids',
                    ['batch', sequence_dim],
                    'tensor(int64)',
                ),
                OnnxGeometryTests._Node(
                    'attention_mask',
                    ['batch', sequence_dim],
                    'tensor(int64)',
                ),
            ]
            self._outputs = [
                OnnxGeometryTests._Node(
                    'logits',
                    ['batch', classes],
                    'tensor(float)',
                ),
            ]

        def get_inputs(self):
            return self._inputs

        def get_outputs(self):
            return self._outputs

    def test_dynamic_onnx_geometry_is_required(self):
        validate_onnx_session_geometry(self._GeometrySession())

        with pytest.raises(ValueError, match='dynamic'):
            validate_onnx_session_geometry(
                self._GeometrySession(sequence_dim=768),
            )
        with pytest.raises(ValueError, match='five'):
            validate_onnx_session_geometry(
                self._GeometrySession(classes=25),
            )
