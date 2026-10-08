"""Classifier disk and graph contracts, tested without opening an inference engine."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from daecore.classifier_facets import CLASSIFIER_FACETS as FACETS
from daecore.inference.roles.classifier_artifacts import (
    TAU_CONTRACT,
    TAU_RECALL_LEANING,
    TAU_VERSION_CONTRACT,
    TAU_VERSION_RECALL_LEANING,
    detect_backend,
    resolve_artifact_contract,
    resolve_entailment_index,
    validate_onnx_session_geometry,
)
from tests._helpers.classifier_artifacts import write_artifact_metadata, write_gliclass_artifact


class EntailmentIndexResolutionTests:
    def test_lowercase_label_resolves(self):
        assert resolve_entailment_index({'entailment': 0, 'not_entailment': 1}) == 0

    def test_uppercase_label_resolves_case_insensitively(self):
        assert resolve_entailment_index({'CONTRADICTION': 0, 'ENTAILMENT': 2, 'NEUTRAL': 1}) == 2

    def test_swapped_label_order_resolves_by_name_not_position(self):
        # index 0 is commonly the contradiction class on NLI heads — a
        # positional default would invert every posterior.
        assert resolve_entailment_index({'not_entailment': 0, 'entailment': 1}) == 1

    def test_missing_entailment_label_fails_closed(self):
        with pytest.raises(ValueError):
            resolve_entailment_index({'positive': 0, 'negative': 1})

    def test_empty_or_none_label_map_fails_closed(self):
        with pytest.raises(ValueError):
            resolve_entailment_index({})
        with pytest.raises(ValueError):
            resolve_entailment_index(None)


class BackendSelectionTests:
    def test_onnx_bundle_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'model.onnx').write_bytes(b'x')
            (d / 'tokenizer.json').write_text('{}', encoding='utf-8')
            assert detect_backend(d) == 'onnx'

    def test_onnx_without_tokenizer_falls_back_to_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'model.onnx').write_bytes(b'x')
            assert detect_backend(d) == 'torch'

    def test_plain_checkpoint_uses_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            assert detect_backend(Path(tmp)) == 'torch'


class ThresholdContractTests:
    def test_tau_tables_match_the_calibration(self):
        assert TAU_RECALL_LEANING == {'trap': 0.6419, 'decision': 0.4152, 'constraint': 0.7226, 'mechanism': 0.7077, 'procedure': 0.0602}
        assert TAU_CONTRACT == {'trap': 0.8315, 'decision': 0.5773, 'constraint': 0.8878, 'mechanism': 0.7077, 'procedure': 0.287}
        assert TAU_VERSION_RECALL_LEANING == 'mb5-v0-interim-recall'
        assert TAU_VERSION_CONTRACT == 'mb5-v0-interim-contract'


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

    def test_metadata_free_direct_head_is_not_mistaken_for_legacy_nli(self):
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

    def test_direct_artifact_rejects_legacy_or_missing_calibration(self, subtests):
        bad_calibrations = (
            {},
            {
                'tau': {facet: 0.5 for facet in FACETS},
                'tau_version': TAU_VERSION_RECALL_LEANING,
            },
        )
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

    def test_gliclass_requires_its_own_two_threshold_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            metadata = write_gliclass_artifact(d)
            metadata['threshold_tables']['recall_leaning']['version'] = (
                TAU_VERSION_RECALL_LEANING
            )
            (d / 'classifier-metadata.json').write_text(
                json.dumps(metadata),
                encoding='utf-8',
            )
            with pytest.raises(ValueError, match='GLiClass.*threshold'):
                resolve_artifact_contract(d)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_gliclass_artifact(
                d,
                recall_tau=TAU_RECALL_LEANING,
                contract_tau=TAU_CONTRACT,
            )
            with pytest.raises(ValueError, match='interim NLI'):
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
