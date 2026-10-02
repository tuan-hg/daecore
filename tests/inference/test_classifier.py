"""Serving-contract guards for the classifier (no model load)."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import daecore.inference.roles.classifier as cc
from daecore.inference.roles.classifier import (
    FACET_HYPOTHESES,
    FACETS,
    GLICLASS_LABEL_PROMPTS,
    TAU_CONTRACT,
    TAU_RECALL_LEANING,
    TAU_VERSION_CONTRACT,
    TAU_VERSION_RECALL_LEANING,
    FacetClassifier,
    _detect_backend,
    _resolve_entailment_index,
    _validate_onnx_session_geometry,
    stamps_from_posteriors,
)


def _write_artifact_metadata(
    directory: Path,
    *,
    architecture: str,
    facet_order: tuple[str, ...] = FACETS,
) -> None:
    metadata = {
        'schema_version': 1,
        'architecture': architecture,
        'facet_order': list(facet_order),
    }
    if architecture == 'direct-multilabel':
        metadata.update({
            'tau': {facet: 0.5 for facet in FACETS},
            'tau_version': 'test-direct-calibration-v1',
        })
        (directory / 'config.json').write_text(
            json.dumps({
                'id2label': {
                    str(index): facet
                    for index, facet in enumerate(FACETS)
                },
                'label2id': {
                    facet: index
                    for index, facet in enumerate(FACETS)
                },
                'num_labels': len(FACETS),
                'problem_type': 'multi_label_classification',
            }),
            encoding='utf-8',
        )
    (directory / 'classifier-metadata.json').write_text(
        json.dumps(metadata),
        encoding='utf-8',
    )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_gliclass_artifact(
    directory: Path,
    *,
    recall_tau: dict[str, float] | None = None,
    contract_tau: dict[str, float] | None = None,
    temperatures: dict[str, float] | None = None,
) -> dict:
    (directory / 'model.onnx').write_bytes(b'gliclass-onnx')
    (directory / 'tokenizer.json').write_text('{}', encoding='utf-8')
    (directory / 'tokenizer_config.json').write_text(
        json.dumps({'pad_token': '[PAD]'}),
        encoding='utf-8',
    )
    (directory / 'config.json').write_text(
        json.dumps({
            'architecture_type': 'uni-encoder',
            'architectures': ['GLiClassModel'],
            'max_num_classes': 25,
            'model_type': 'GLiClass',
            'pad_token_id': 0,
            'problem_type': 'multi_label_classification',
            'prompt_first': True,
        }),
        encoding='utf-8',
    )
    files = {
        name: {
            'sha256': _sha256(directory / name),
            'size': (directory / name).stat().st_size,
        }
        for name in (
            'model.onnx',
            'tokenizer.json',
            'tokenizer_config.json',
            'config.json',
        )
    }
    metadata = {
        'schema_version': 3,
        'architecture': 'gliclass-single-pass',
        'classifier_version': 'gliclass-768-test-v1',
        'facet_order': list(FACETS),
        'preprocessing': {
            'schema': 'daecore.gliclass-preprocessing.v1',
            'max_length': 768,
            'prompt_first': True,
            'label_token': '<<LABEL>>',
            'separator_token': '<<SEP>>',
            'label_prompts': GLICLASS_LABEL_PROMPTS,
        },
        'threshold_tables': {
            'recall_leaning': {
                'version': 'gliclass-768-test-recall-v1',
                'values': recall_tau or {
                    facet: 0.4 for facet in FACETS
                },
            },
            'contract': {
                'version': 'gliclass-768-test-contract-v1',
                'values': contract_tau or {
                    facet: 0.6 for facet in FACETS
                },
            },
        },
        'probability_calibration': {
            'method': 'per-facet-temperature-scaling',
            'probability_clip': 0.000001,
            'temperatures': temperatures or {
                facet: 1.0 for facet in FACETS
            },
        },
        'files': files,
        'source_candidate_sha256': 'a' * 64,
    }
    (directory / 'classifier-metadata.json').write_text(
        json.dumps(metadata),
        encoding='utf-8',
    )
    return metadata


class InstrumentContractTests(unittest.TestCase):
    """Pin the training-instrument constants byte-for-byte. The τ tables were
    calibrated against EXACTLY these hypothesis strings; a drifted word
    silently invalidates every threshold, so the contract is asserted here."""

    def test_facet_set_and_order(self):
        self.assertEqual(
            FACETS, ('trap', 'decision', 'constraint', 'mechanism', 'procedure'),
        )

    def test_hypotheses_are_byte_identical_to_the_calibrated_instrument(self):
        self.assertEqual(FACET_HYPOTHESES, {
            'trap': 'This text warns about a specific bug, mistake, or pitfall.',
            'decision': 'This text records a decision that chooses one option over alternatives, with a reason.',
            'constraint': 'This text states a rule, constraint, policy, convention, or invariant that must be followed.',
            'mechanism': 'This text explains how a system, component, schema, API, or mechanism is structured, connected, or works.',
            'procedure': 'This text gives sequenced actions, commands, or checklist steps for carrying out a task, runbook, operation, or migration.',
        })

    def test_tau_tables_match_the_calibration(self):
        self.assertEqual(TAU_RECALL_LEANING, {
            'trap': 0.6419, 'decision': 0.4152, 'constraint': 0.7226,
            'mechanism': 0.7077, 'procedure': 0.0602,
        })
        self.assertEqual(TAU_CONTRACT, {
            'trap': 0.8315, 'decision': 0.5773, 'constraint': 0.8878,
            'mechanism': 0.7077, 'procedure': 0.2870,
        })
        self.assertEqual(TAU_VERSION_RECALL_LEANING, 'mb5-v0-interim-recall')
        self.assertEqual(TAU_VERSION_CONTRACT, 'mb5-v0-interim-contract')

    def test_every_facet_has_a_hypothesis_and_both_taus(self):
        for facet in FACETS:
            self.assertIn(facet, FACET_HYPOTHESES)
            self.assertIn(facet, TAU_RECALL_LEANING)
            self.assertIn(facet, TAU_CONTRACT)


class EntailmentIndexResolutionTests(unittest.TestCase):
    def test_lowercase_label_resolves(self):
        self.assertEqual(
            _resolve_entailment_index({'entailment': 0, 'not_entailment': 1}), 0,
        )

    def test_uppercase_label_resolves_case_insensitively(self):
        self.assertEqual(
            _resolve_entailment_index({'CONTRADICTION': 0, 'ENTAILMENT': 2, 'NEUTRAL': 1}), 2,
        )

    def test_swapped_label_order_resolves_by_name_not_position(self):
        # index 0 is commonly the contradiction class on NLI heads — a
        # positional default would invert every posterior.
        self.assertEqual(
            _resolve_entailment_index({'not_entailment': 0, 'entailment': 1}), 1,
        )

    def test_missing_entailment_label_fails_closed(self):
        with self.assertRaises(ValueError):
            _resolve_entailment_index({'positive': 0, 'negative': 1})

    def test_empty_or_none_label_map_fails_closed(self):
        with self.assertRaises(ValueError):
            _resolve_entailment_index({})
        with self.assertRaises(ValueError):
            _resolve_entailment_index(None)


class StampThresholdingTests(unittest.TestCase):
    def test_facets_clearing_tau_become_the_stamp_set(self):
        s = stamps_from_posteriors(
            {'trap': 0.9, 'decision': 0.3, 'constraint': 0.1,
             'mechanism': 0.99, 'procedure': 0.01},
            tau=TAU_RECALL_LEANING, classifier_version='v', tau_version='t',
        )
        self.assertEqual(s.content_types, ('mechanism', 'trap'))
        self.assertEqual(set(s.posteriors), set(FACETS))

    def test_nothing_clearing_tau_yields_observation_residual(self):
        s = stamps_from_posteriors(
            {f: 0.0 for f in FACETS},
            tau=TAU_CONTRACT, classifier_version='v', tau_version='t',
        )
        self.assertEqual(s.content_types, ('observation',))


class BackendSelectionTests(unittest.TestCase):
    """ONNX is the preferred engine; torch is the fallback for unexported
    checkpoints. Detection is file-shape only."""

    def test_onnx_bundle_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'model.onnx').write_bytes(b'x')
            (d / 'tokenizer.json').write_text('{}', encoding='utf-8')
            self.assertEqual(_detect_backend(d), 'onnx')

    def test_onnx_without_tokenizer_falls_back_to_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'model.onnx').write_bytes(b'x')
            self.assertEqual(_detect_backend(d), 'torch')

    def test_plain_checkpoint_uses_torch(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(_detect_backend(Path(tmp)), 'torch')

    def test_explicit_backend_pins_engine(self):
        clf = FacetClassifier('C:/nonexistent', backend='torch')
        self.assertEqual(clf._backend, 'torch')

    def test_unknown_backend_rejected(self):
        with self.assertRaises(ValueError):
            FacetClassifier('C:/nonexistent', backend='tensorflow')


class OnnxConstructionBoundaryTests(unittest.TestCase):
    def test_vulkan_classifier_uses_the_isolated_session_constructor(self):
        captured = {}

        class _Tokenizer:
            @classmethod
            def from_file(cls, _path):
                return cls()

            def enable_truncation(self, *_args, **_kwargs):
                pass

            def enable_padding(self, **_kwargs):
                pass

            def no_padding(self):
                pass

        class _Session:
            @staticmethod
            def get_providers():
                return ['WebGpuExecutionProvider', 'CPUExecutionProvider']

            def device_memory(self):
                return None

        def create(path, **kwargs):
            captured['path'] = path
            captured.update(kwargs)
            return _Session()

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp)
            (model_dir / 'config.json').write_text(
                json.dumps({'label2id': {'entailment': 0}}),
                encoding='utf-8',
            )
            (model_dir / 'tokenizer.json').write_text('{}', encoding='utf-8')
            (model_dir / 'model.onnx').write_bytes(b'graph')
            classifier = object.__new__(FacetClassifier)
            classifier.model_dir = model_dir
            classifier._architecture = cc.ARCHITECTURE_NLI_PAIR
            classifier._max_length = cc.MAX_LEN
            classifier._providers = [
                'WebGpuExecutionProvider',
                'CPUExecutionProvider',
            ]
            classifier._session = None
            classifier._tok = None
            classifier._entail_idx = None
            classifier._role = cc.ModelRole.BULK_CLASSIFICATION
            classifier._tiers = None
            classifier._tier_index = 0
            classifier._campaign_provider = None
            classifier._geometry = None
            classifier._length_tok = None
            classifier._lead_provider = None
            classifier._tier_lock = threading.RLock()
            classifier._session_generation = 0
            classifier._primary_hold_until = 0.0
            classifier._realizations = cc.CLASSIFIER_BUNDLE.realizations
            classifier._fixed_rows = None
            with (
                mock.patch.dict(sys.modules, {
                    'tokenizers': mock.Mock(Tokenizer=_Tokenizer),
                }),
                mock.patch.object(
                    cc,
                    'create_resident_session',
                    side_effect=create,
                ),
            ):
                classifier._load_onnx()

        self.assertEqual(captured['path'], model_dir / 'model.onnx')
        self.assertEqual(captured['providers'], [
            'WebGpuExecutionProvider',
            'CPUExecutionProvider',
        ])
        self.assertEqual(captured['log_severity_level'], 3)
        # The pinned Vulkan realization plans its batches against the
        # worker's device budget and owns its own retry. The same qualified
        # geometry must reach final worker-side admission.
        self.assertEqual(captured['geometry'], classifier._geometry.geometry)
        self.assertFalse(captured['retry_on_crash'])
        self.assertIsNotNone(classifier._geometry)
        self.assertEqual(classifier._geometry.geometry.max_rows, 8)


class ArtifactMetadataContractTests(unittest.TestCase):
    def test_direct_artifact_requires_exact_metadata_contract(self):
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
            with self.subTest(raw=raw), tempfile.TemporaryDirectory() as tmp:
                d = Path(tmp)
                (d / 'classifier-metadata.json').write_text(
                    raw, encoding='utf-8',
                )
                with self.assertRaisesRegex(ValueError, 'classifier metadata'):
                    FacetClassifier(d, backend='onnx')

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
            with self.assertRaisesRegex(ValueError, 'classifier metadata'):
                FacetClassifier(d, backend='onnx')

    def test_direct_artifact_rejects_legacy_or_missing_calibration(self):
        bad_calibrations = (
            {},
            {
                'tau': {facet: 0.5 for facet in FACETS},
                'tau_version': TAU_VERSION_RECALL_LEANING,
            },
        )
        for calibration in bad_calibrations:
            with (
                self.subTest(calibration=calibration),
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
                with self.assertRaisesRegex(ValueError, 'metadata'):
                    FacetClassifier(d, backend='onnx')

    def test_direct_artifact_rejects_each_conflicting_config_declaration(self):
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
                self.subTest(conflict=conflict),
                tempfile.TemporaryDirectory() as tmp,
            ):
                d = Path(tmp)
                _write_artifact_metadata(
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
                with self.assertRaisesRegex(ValueError, 'config'):
                    FacetClassifier(d, backend='onnx')

    def test_the_pinned_identity_must_carry_the_pinned_contract_table(self):
        """The composer reads the contract table from the pin; a staged
        metadata file that declares the pinned identity with another table
        would stamp atoms the composer misreads, so it is refused."""
        from daecore.inference.roles.classifier import CLASSIFIER_BUNDLE

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            metadata = _write_gliclass_artifact(d)
            metadata['classifier_version'] = CLASSIFIER_BUNDLE.classifier_version
            metadata['threshold_tables']['contract']['version'] = (
                CLASSIFIER_BUNDLE.contract_tau_version
            )
            (d / 'classifier-metadata.json').write_text(
                json.dumps(metadata), encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'contract threshold table differs'):
                FacetClassifier(d, backend='onnx')
            metadata['threshold_tables']['contract']['values'] = (
                CLASSIFIER_BUNDLE.contract_tau
            )
            (d / 'classifier-metadata.json').write_text(
                json.dumps(metadata), encoding='utf-8',
            )
            classifier = FacetClassifier(d, backend='onnx')
            self.assertEqual(classifier.contract_tau, CLASSIFIER_BUNDLE.contract_tau)
            self.assertEqual(
                classifier.contract_tau_version, CLASSIFIER_BUNDLE.contract_tau_version,
            )

    def test_gliclass_requires_its_own_two_threshold_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            metadata = _write_gliclass_artifact(d)
            metadata['threshold_tables']['recall_leaning']['version'] = (
                TAU_VERSION_RECALL_LEANING
            )
            (d / 'classifier-metadata.json').write_text(
                json.dumps(metadata),
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'GLiClass.*threshold'):
                FacetClassifier(d, backend='onnx')

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_gliclass_artifact(
                d,
                recall_tau=TAU_RECALL_LEANING,
                contract_tau=TAU_CONTRACT,
            )
            with self.assertRaisesRegex(ValueError, 'interim NLI'):
                FacetClassifier(d, backend='onnx')

    def test_gliclass_rejects_a_changed_hash_bound_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_gliclass_artifact(d)
            FacetClassifier(d, backend='onnx')
            (d / 'model.onnx').write_bytes(b'changed-gliclass-onnx')
            with self.assertRaisesRegex(ValueError, 'checksum|size'):
                FacetClassifier(d, backend='onnx')

    def test_gliclass_uses_the_bound_classifier_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_gliclass_artifact(d)
            classifier = FacetClassifier(d, backend='onnx')
            self.assertEqual(classifier.version, 'gliclass-768-test-v1')


class VersionIdentityTests(unittest.TestCase):
    def test_version_prefers_safetensors_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'model.safetensors').write_bytes(b'weights')
            (d / 'model.onnx').write_bytes(b'engine')
            v1 = FacetClassifier(d).version
            (d / 'model.onnx').write_bytes(b'engine-reexported')
            v2 = FacetClassifier(d).version
        # Re-exporting the engine must not change the instrument identity.
        self.assertEqual(v1, v2)
        self.assertIn('@', v1)

    def test_version_falls_back_to_onnx_hash_without_safetensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'model.onnx').write_bytes(b'engine')
            v = FacetClassifier(d).version
        self.assertIn('@', v)


class ClassifyBatchOrderTests(unittest.TestCase):
    """classify_batch iterates premises length-sorted (padding efficiency);
    the posteriors MUST scatter back to input positions — a shifted index
    would stamp one chunk with another chunk's facets."""

    def _classifier(self, tmp):
        d = Path(tmp)
        (d / 'model.onnx').write_bytes(b'engine')
        (d / 'tokenizer.json').write_text('{}', encoding='utf-8')
        _write_artifact_metadata(d, architecture='nli-pair')
        # backend pinned: _load (stubbed below) is what normally resolves it.
        clf = FacetClassifier(d, backend='onnx')
        clf._load = lambda: None  # no model: probs are faked per test
        return clf

    def test_posteriors_scatter_back_to_input_positions(self):
        with tempfile.TemporaryDirectory() as tmp:
            clf = self._classifier(tmp)
            seen_batches = []

            def fake_probs(premises, hypothesis):
                seen_batches.append([len(p) for p in premises])
                # Each premise's posterior encodes its own length — any
                # scatter mistake lands the wrong value on a text.
                return [len(p) / 10000.0 for p in premises]

            clf._entail_probs_onnx = fake_probs
            texts = ['a' * n for n in (5, 900, 30, 1200, 1, 400, 77, 640)]
            with mock.patch.object(cc, 'BATCH_SIZE', 3):
                stamps = clf.classify_batch(texts)

        for t, s in zip(texts, stamps, strict=False):
            expected = min(len(t), cc.PREMISE_CHARS) / 10000.0
            for facet in FACETS:
                self.assertAlmostEqual(s.posteriors[facet], expected)
        # And the pass really ran length-descending within each facet.
        per_facet = len(seen_batches) // len(FACETS)
        flat = [n for batch in seen_batches[:per_facet] for n in batch]
        self.assertEqual(flat, sorted(flat, reverse=True))

    def test_progress_units_unchanged_by_sorting(self):
        with tempfile.TemporaryDirectory() as tmp:
            clf = self._classifier(tmp)
            clf._entail_probs_onnx = lambda premises, hypothesis: [0.0] * len(premises)
            calls = []
            with mock.patch.object(cc, 'BATCH_SIZE', 3):
                clf.classify_batch(
                    ['x' * n for n in (5, 900, 30, 1200)],
                    on_progress=lambda done, total: calls.append((done, total)),
                )
        # ceil(4/3)=2 batches x 5 facets = 10 units, monotonically advanced.
        self.assertEqual(calls[-1], (10, 10))
        self.assertEqual([d for d, _ in calls], list(range(1, 11)))


class DirectMultilabelServingTests(unittest.TestCase):
    class _Encoding:
        def __init__(self, marker: int):
            self.ids = [marker, 1]
            self.attention_mask = [1, 1]

    class _Tokenizer:
        def __init__(self):
            self.batches = []

        def encode_batch(self, values):
            batch = list(values)
            self.batches.append(batch)
            return [
                DirectMultilabelServingTests._Encoding(len(value))
                for value in batch
            ]

    class _Session:
        def __init__(self, output):
            self.output = output
            self.calls = []

        def run(self, outputs, feeds):
            self.calls.append((outputs, feeds))
            batch_size = int(feeds['input_ids'].shape[0])
            logits = (
                self.output(batch_size)
                if callable(self.output)
                else self.output
            )
            return [np.asarray(logits, dtype=np.float32)]

    def _classifier(self, tmp, output):
        d = Path(tmp)
        (d / 'model.onnx').write_bytes(b'engine')
        (d / 'tokenizer.json').write_text('{}', encoding='utf-8')
        _write_artifact_metadata(d, architecture='direct-multilabel')
        clf = FacetClassifier(d, backend='onnx')
        clf._load = lambda: None
        clf._tok = self._Tokenizer()
        clf._session = self._Session(output)
        # Keeps the pre-change NLI path executable so the intended RED is the
        # five-pass behavior, not an unrelated missing-fixture error.
        clf._entail_idx = 0
        return clf

    def test_direct_mode_runs_once_per_text_batch_and_preserves_facet_order(self):
        logits = np.asarray([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)

        def repeated(batch_size):
            return np.repeat(logits[None, :], batch_size, axis=0)

        with tempfile.TemporaryDirectory() as tmp:
            clf = self._classifier(tmp, repeated)
            progress = []
            with mock.patch.object(cc, 'BATCH_SIZE', 2):
                stamps = clf.classify_batch(
                    ['a', 'bbb', 'cc'],
                    on_progress=lambda done, total: progress.append((done, total)),
                )

        self.assertEqual(len(clf._session.calls), 2)
        self.assertEqual(progress, [(1, 2), (2, 2)])
        self.assertTrue(all(
            isinstance(value, str)
            for batch in clf._tok.batches
            for value in batch
        ))
        expected = {
            facet: round(float(1.0 / (1.0 + np.exp(-logit))), 6)
            for facet, logit in zip(FACETS, logits, strict=True)
        }
        self.assertEqual(
            [stamp.posteriors for stamp in stamps],
            [expected, expected, expected],
        )
        self.assertEqual(
            {stamp.tau_version for stamp in stamps},
            {'test-direct-calibration-v1'},
        )

    def test_direct_mode_rejects_wrong_logit_shape(self):
        bad_outputs = (
            np.zeros((2, len(FACETS) - 1), dtype=np.float32),
            np.zeros((1, len(FACETS)), dtype=np.float32),
            np.zeros((2, len(FACETS), 1), dtype=np.float32),
            np.full((2, len(FACETS)), np.nan, dtype=np.float32),
        )
        for output in bad_outputs:
            with self.subTest(shape=output.shape), tempfile.TemporaryDirectory() as tmp:
                clf = self._classifier(tmp, output)
                with self.assertRaisesRegex(
                    ValueError,
                    'logits (?:shape|contain non-finite)',
                ):
                    clf.classify_batch(['aa', 'b'])


class GLiClassServingTests(unittest.TestCase):
    class _Encoding:
        def __init__(self, marker: int):
            self.ids = [marker, 1]
            self.attention_mask = [1, 1]

    class _Tokenizer:
        def __init__(self):
            self.batches = []

        def encode_batch(self, values):
            batch = list(values)
            self.batches.append(batch)
            return [
                GLiClassServingTests._Encoding(len(value))
                for value in batch
            ]

    class _Session:
        def __init__(self):
            self.calls = []

        def run(self, outputs, feeds):
            self.calls.append((outputs, feeds))
            return [
                np.zeros(
                    (int(feeds['input_ids'].shape[0]), len(FACETS)),
                    dtype=np.float32,
                ),
            ]

    class _Node:
        def __init__(self, name, shape, type_name):
            self.name = name
            self.shape = shape
            self.type = type_name

    class _GeometrySession:
        def __init__(self, *, sequence_dim='sequence', classes=5):
            self._inputs = [
                GLiClassServingTests._Node(
                    'input_ids',
                    ['batch', sequence_dim],
                    'tensor(int64)',
                ),
                GLiClassServingTests._Node(
                    'attention_mask',
                    ['batch', sequence_dim],
                    'tensor(int64)',
                ),
            ]
            self._outputs = [
                GLiClassServingTests._Node(
                    'logits',
                    ['batch', classes],
                    'tensor(float)',
                ),
            ]

        def get_inputs(self):
            return self._inputs

        def get_outputs(self):
            return self._outputs

    def test_single_pass_uses_exact_training_prompt_and_facet_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_gliclass_artifact(d)
            classifier = FacetClassifier(d, backend='onnx')
            classifier._load = lambda: None
            classifier._tok = self._Tokenizer()
            classifier._session = self._Session()

            stamps = classifier.classify_batch(['body'])

        expected_prompt = ''.join(
            f'<<LABEL>>{GLICLASS_LABEL_PROMPTS[facet]}'
            for facet in FACETS
        )
        self.assertEqual(
            classifier._tok.batches,
            [[f'{expected_prompt}<<SEP>>body']],
        )
        self.assertEqual(len(classifier._session.calls), 1)
        self.assertEqual(
            stamps[0].posteriors,
            {facet: 0.5 for facet in FACETS},
        )
        self.assertEqual(stamps[0].tau_version, 'gliclass-768-test-recall-v1')

    def test_single_pass_applies_bound_probability_calibration(self):
        temperatures = {
            facet: 2.0 for facet in FACETS
        }
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            _write_gliclass_artifact(d, temperatures=temperatures)
            classifier = FacetClassifier(d, backend='onnx')
            classifier._load = lambda: None
            classifier._tok = self._Tokenizer()
            classifier._session = self._Session()
            classifier._session.run = lambda outputs, feeds: [
                np.full(
                    (int(feeds['input_ids'].shape[0]), len(FACETS)),
                    2.0,
                    dtype=np.float32,
                ),
            ]

            stamp = classifier.classify('body')

        expected = round(float(1.0 / (1.0 + np.exp(-1.0))), 6)
        self.assertEqual(
            stamp.posteriors,
            {facet: expected for facet in FACETS},
        )

    def test_dynamic_onnx_geometry_is_required(self):
        _validate_onnx_session_geometry(self._GeometrySession())

        with self.assertRaisesRegex(ValueError, 'dynamic'):
            _validate_onnx_session_geometry(
                self._GeometrySession(sequence_dim=768),
            )
        with self.assertRaisesRegex(ValueError, 'five'):
            _validate_onnx_session_geometry(
                self._GeometrySession(classes=25),
            )


class LegacyNliPreservationTests(unittest.TestCase):
    def test_metadata_free_entailment_head_keeps_five_hypothesis_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'model.onnx').write_bytes(b'engine')
            (d / 'tokenizer.json').write_text('{}', encoding='utf-8')
            (d / 'config.json').write_text(
                json.dumps({
                    'label2id': {'entailment': 0, 'not_entailment': 1},
                }),
                encoding='utf-8',
            )
            clf = FacetClassifier(d, backend='onnx')
            clf._load = lambda: None
            calls = []

            def fake_probs(premises, hypothesis):
                calls.append((list(premises), hypothesis))
                return [
                    (list(FACET_HYPOTHESES.values()).index(hypothesis) + 1) / 10
                    for _ in premises
                ]

            clf._entail_probs_onnx = fake_probs
            text = 'x' * (cc.PREMISE_CHARS + 50)
            stamp = clf.classify(text)

        self.assertEqual(
            [hypothesis for _, hypothesis in calls],
            list(FACET_HYPOTHESES.values()),
        )
        self.assertTrue(all(
            premises == ['x' * cc.PREMISE_CHARS]
            for premises, _ in calls
        ))
        self.assertEqual(
            stamp.posteriors,
            {facet: (index + 1) / 10 for index, facet in enumerate(FACETS)},
        )


if __name__ == '__main__':
    unittest.main()
