"""Serving-contract guards for the classifier (no model load)."""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import weakref
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

import daecore.inference.roles.classifier as cc
from daecore.inference.roles import classifier_artifacts
from daecore.inference.roles.classifier import (
    FACET_HYPOTHESES,
    FACETS,
    FacetClassifier,
    stamps_from_posteriors,
)
from daecore.inference.roles.classifier_artifacts import (
    GLICLASS_LABEL_PROMPTS,
    TAU_CONTRACT,
    TAU_RECALL_LEANING,
)
from tests._helpers.classifier_artifacts import write_artifact_metadata, write_gliclass_artifact


class InstrumentContractTests:
    """Pin the training-instrument constants byte-for-byte. The τ tables were
    calibrated against EXACTLY these hypothesis strings; a drifted word
    silently invalidates every threshold, so the contract is asserted here."""

    def test_facet_set_and_order(self):
        assert FACETS == ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

    def test_hypotheses_are_byte_identical_to_the_calibrated_instrument(self):
        assert FACET_HYPOTHESES == {'trap': 'This text warns about a specific bug, mistake, or pitfall.', 'decision': 'This text records a decision that chooses one option over alternatives, with a reason.', 'constraint': 'This text states a rule, constraint, policy, convention, or invariant that must be followed.', 'mechanism': 'This text explains how a system, component, schema, API, or mechanism is structured, connected, or works.', 'procedure': 'This text gives sequenced actions, commands, or checklist steps for carrying out a task, runbook, operation, or migration.'}

class StampThresholdingTests:
    def test_facets_clearing_tau_become_the_stamp_set(self):
        s = stamps_from_posteriors(
            {'trap': 0.9, 'decision': 0.3, 'constraint': 0.1,
             'mechanism': 0.99, 'procedure': 0.01},
            tau=TAU_RECALL_LEANING, classifier_version='v', tau_version='t',
        )
        assert s.content_types == ('mechanism', 'trap')
        assert set(s.posteriors) == set(FACETS)

    def test_nothing_clearing_tau_yields_observation_residual(self):
        s = stamps_from_posteriors(
            {f: 0.0 for f in FACETS},
            tau=TAU_CONTRACT, classifier_version='v', tau_version='t',
        )
        assert s.content_types == ('observation',)


class BackendSelectionTests:
    """ONNX is the preferred engine; torch is the fallback for unexported
    checkpoints. Detection is file-shape only."""

    def test_explicit_backend_pins_engine(self):
        clf = FacetClassifier('C:/nonexistent', backend='torch')
        assert clf._backend == 'torch'

    def test_unknown_backend_rejected(self):
        with pytest.raises(ValueError):
            FacetClassifier('C:/nonexistent', backend='tensorflow')


class OnnxConstructionBoundaryTests:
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
            classifier._session_peers = weakref.WeakSet((classifier,))
            classifier._session_key = None
            classifier.model_dir = model_dir
            classifier._architecture = classifier_artifacts.ARCHITECTURE_NLI_PAIR
            classifier._max_length = classifier_artifacts.MAX_LEN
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
            classifier._realizations = classifier_artifacts.CLASSIFIER_BUNDLE.realizations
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

        assert captured['path'] == model_dir / 'model.onnx'
        assert captured['providers'] == ['WebGpuExecutionProvider', 'CPUExecutionProvider']
        assert captured['log_severity_level'] == 3
        # The pinned Vulkan realization plans its batches against the
        # worker's device budget and owns its own retry. The same qualified
        # geometry must reach final worker-side admission.
        assert captured['geometry'] == classifier._geometry.geometry
        assert not captured['retry_on_crash']
        assert classifier._geometry is not None
        assert classifier._geometry.geometry.max_rows == 8


class ConstructorArtifactContractTests:
    def test_the_pinned_identity_must_carry_the_pinned_contract_table(self):
        """The composer reads the contract table from the pin; a staged
        metadata file that declares the pinned identity with another table
        would stamp atoms the composer misreads, so it is refused."""
        from daecore.inference.roles.classifier_artifacts import CLASSIFIER_BUNDLE

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            metadata = write_gliclass_artifact(d)
            metadata['classifier_version'] = CLASSIFIER_BUNDLE.classifier_version
            metadata['threshold_tables']['contract']['version'] = (
                CLASSIFIER_BUNDLE.contract_tau_version
            )
            (d / 'classifier-metadata.json').write_text(
                json.dumps(metadata), encoding='utf-8',
            )
            with pytest.raises(ValueError, match='contract threshold table differs'):
                FacetClassifier(d, backend='onnx')
            metadata['threshold_tables']['contract']['values'] = (
                CLASSIFIER_BUNDLE.contract_tau
            )
            (d / 'classifier-metadata.json').write_text(
                json.dumps(metadata), encoding='utf-8',
            )
            classifier = FacetClassifier(d, backend='onnx')
            assert classifier.contract_tau == CLASSIFIER_BUNDLE.contract_tau
            assert classifier.contract_tau_version == CLASSIFIER_BUNDLE.contract_tau_version

    def test_gliclass_uses_the_bound_classifier_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_gliclass_artifact(d)
            classifier = FacetClassifier(d, backend='onnx')
            assert classifier.version == 'gliclass-768-test-v1'


class VersionIdentityTests:
    def test_version_prefers_safetensors_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'model.safetensors').write_bytes(b'weights')
            (d / 'model.onnx').write_bytes(b'engine')
            v1 = FacetClassifier(d).version
            (d / 'model.onnx').write_bytes(b'engine-reexported')
            v2 = FacetClassifier(d).version
        # Re-exporting the engine must not change the instrument identity.
        assert v1 == v2
        assert '@' in v1

    def test_version_falls_back_to_onnx_hash_without_safetensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / 'model.onnx').write_bytes(b'engine')
            v = FacetClassifier(d).version
        assert '@' in v


class ClassifyBatchOrderTests:
    """classify_batch iterates premises length-sorted (padding efficiency);
    the posteriors MUST scatter back to input positions — a shifted index
    would stamp one chunk with another chunk's facets."""

    def _classifier(self, tmp):
        d = Path(tmp)
        (d / 'model.onnx').write_bytes(b'engine')
        (d / 'tokenizer.json').write_text('{}', encoding='utf-8')
        write_artifact_metadata(d, architecture='nli-pair')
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
                assert s.posteriors[facet] == pytest.approx(expected, abs=5e-8)
        # And the pass really ran length-descending within each facet.
        per_facet = len(seen_batches) // len(FACETS)
        flat = [n for batch in seen_batches[:per_facet] for n in batch]
        assert flat == sorted(flat, reverse=True)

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
        assert calls[-1] == (10, 10)
        assert [d for d, _ in calls] == list(range(1, 11))


class DirectMultilabelServingTests:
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
        write_artifact_metadata(d, architecture='direct-multilabel')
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

        assert len(clf._session.calls) == 2
        assert progress == [(1, 2), (2, 2)]
        assert all(isinstance(value, str) for batch in clf._tok.batches for value in batch)
        expected = {
            facet: round(float(1.0 / (1.0 + np.exp(-logit))), 6)
            for facet, logit in zip(FACETS, logits, strict=True)
        }
        assert [stamp.posteriors for stamp in stamps] == [expected, expected, expected]
        assert {stamp.tau_version for stamp in stamps} == {'test-direct-calibration-v1'}

    def test_direct_mode_rejects_wrong_logit_shape(self, subtests):
        bad_outputs = (
            np.zeros((2, len(FACETS) - 1), dtype=np.float32),
            np.zeros((1, len(FACETS)), dtype=np.float32),
            np.zeros((2, len(FACETS), 1), dtype=np.float32),
            np.full((2, len(FACETS)), np.nan, dtype=np.float32),
        )
        for output in bad_outputs:
            with subtests.test(shape=output.shape), tempfile.TemporaryDirectory() as tmp:
                clf = self._classifier(tmp, output)
                with pytest.raises(ValueError, match='logits (?:shape|contain non-finite)'):
                    clf.classify_batch(['aa', 'b'])


class GLiClassServingTests:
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

    def test_single_pass_uses_exact_training_prompt_and_facet_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_gliclass_artifact(d)
            classifier = FacetClassifier(d, backend='onnx')
            classifier._load = lambda: None
            classifier._tok = self._Tokenizer()
            classifier._session = self._Session()

            stamps = classifier.classify_batch(['body'])

        expected_prompt = ''.join(
            f'<<LABEL>>{GLICLASS_LABEL_PROMPTS[facet]}'
            for facet in FACETS
        )
        assert classifier._tok.batches == [[f'{expected_prompt}<<SEP>>body']]
        assert len(classifier._session.calls) == 1
        assert stamps[0].posteriors == {facet: 0.5 for facet in FACETS}
        assert stamps[0].tau_version == 'gliclass-768-test-recall-v1'

    def test_single_pass_applies_bound_probability_calibration(self):
        temperatures = {
            facet: 2.0 for facet in FACETS
        }
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            write_gliclass_artifact(d, temperatures=temperatures)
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
        assert stamp.posteriors == {facet: expected for facet in FACETS}

class LegacyNliPreservationTests:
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

        assert [hypothesis for _, hypothesis in calls] == list(FACET_HYPOTHESES.values())
        assert all(premises == ['x' * cc.PREMISE_CHARS] for premises, _ in calls)
        assert stamp.posteriors == {facet: (index + 1) / 10 for index, facet in enumerate(FACETS)}
