"""Serving interface for the classifier.

The classifier reads a span of prose and emits the content-type facet SET it
asserts — {trap, decision, constraint, mechanism, procedure} — plus the full
per-facet posterior map. It is the meaning-level replacement for path-based
routing: stamps come from what the text SAYS, never from where it lives. Provenance (authority,
epistemic class) stays deterministic-bridge-only; the classifier writes WHAT,
never WHERE-FROM.

Serving supports three explicitly identified artifact architectures:
  - ``nli-pair`` preserves the promoted pairwise NLI contract exactly:
    premise = first PREMISE_CHARS characters, one per-facet hypothesis pass,
    and posterior = softmax(logits)[entailment];
  - ``direct-multilabel`` tokenizes each text once, runs one forward pass per
    text batch, and maps sigmoid(logits) to the frozen FACETS order.
  - ``gliclass-single-pass`` reproduces GLiClass's prompt-first uni-encoder
    input exactly, runs one forward pass, and maps its five logits to the
    metadata-bound facet order.

New artifacts bind their architecture and output order in
``classifier-metadata.json``. Metadata-free bundles are treated as legacy NLI
only when their config names an entailment class, so a direct or otherwise
unsupported head cannot be silently served through the pairwise path.

Two engines serve these contracts. The PREFERRED engine is ONNX: a model
directory containing `model.onnx` + `tokenizer.json` (produced by the
classifier candidate qualification workflow) runs on onnxruntime +
tokenizers — both
already installed with the base package — so users need no extra
dependencies and inherit GPU acceleration through the same provider
selection as the embedder. The torch/transformers engine remains for
unexported checkpoints and for export-parity verification; it is a
development path, never a user requirement.

Every stamp stores ALL facet posteriors plus the classifier/τ versions, so
re-thresholding is a metadata operation — never a re-classify. The write path
uses the recall-leaning τ table; sub-threshold facets stay on the shelf
(present in posteriors, absent from the stamped set) and are admitted only by
expansion or explicit ask.

The release classifier ships from a public Hugging Face
repo and is delivered through the shared managed-artifact layer
(`model.assets.stage_managed_bundle`) — the same pinned-revision, exact-manifest
staging the embedder and reranker use. `load_default()` resolves — never
downloads — only that managed bundle directory. When it is absent, or the engine's
dependencies fail to import, `load_default()` returns None and callers degrade
to deterministic stamping — fail-soft, never fail-broken. So a fresh install
with the bundle staged serves a working classifier with no env var set, and a
machine whose models were never prepared simply stays in the pre-classifier
deterministic mode.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import threading
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path

from daecore.classifier_facets import CLASSIFIER_FACETS
from daecore.inference.batch_geometry import (
    RealizationGeometry,
    SessionGeometry,
    is_capacity_refusal,
    padded_length,
    plan_batches,
)
from daecore.inference.execution import (
    MODEL_SCHEDULER,
    AcceleratorError,
    inference_batch,
    record_failure,
    request_lock,
)
from daecore.inference.hardware import CPU_PROVIDER
from daecore.inference.model.assets import (
    ArtifactFile,
    ManagedBundle,
    bundle_ready,
    stage_managed_bundle,
)
from daecore.inference.profile import ModelRole
from daecore.inference.sessions._locked_session import LockedSession
from daecore.inference.sessions.accelerator_worker import create_resident_session
from daecore.inference.sessions.provider_faults import (
    CAPACITY,
    INPUT,
    RETRYABLE,
    classify_fault,
)

# The asserted facets (single taxonomy source: daecore/classifier_facets.py), in
# instrument order. `observation` is the residual stamp when nothing clears
# its threshold — general pool, never routed.
FACETS: tuple[str, ...] = CLASSIFIER_FACETS

# Per-facet NLI hypotheses — load-bearing instrument constants. The pinned τ
# tables below were calibrated against EXACTLY these strings; changing a word
# invalidates every threshold.
FACET_HYPOTHESES: dict[str, str] = {
    'trap': 'This text warns about a specific bug, mistake, or pitfall.',
    'decision': 'This text records a decision that chooses one option over alternatives, with a reason.',
    'constraint': 'This text states a rule, constraint, policy, convention, or invariant that must be followed.',
    'mechanism': 'This text explains how a system, component, schema, API, or mechanism is structured, connected, or works.',
    'procedure': 'This text gives sequenced actions, commands, or checklist steps for carrying out a task, runbook, operation, or migration.',
}

PREMISE_CHARS = 1100
MAX_LEN = 320
# Rows per forward pass of the legacy pairwise NLI path and of a lead with no
# registered realization. The pinned GLiClass realizations carry their own
# row policy: an accelerated
# one plans against the live device budget, the CPU one serves single rows.
BATCH_SIZE = 48
# How long a capacity refusal keeps an accelerated primary off before it is
# tried again: long enough that the write path does not rebuild a session
# per call while another application holds the device, short enough that a
# freed device is back in use within a minute.
_CAPACITY_HOLD_SECONDS = 60.0

# Serving-bundle metadata. This is intentionally smaller than a training
# manifest: it binds only the two facts runtime cannot safely infer from an
# ONNX graph — preprocessing/head architecture and output-coordinate order.
ARTIFACT_METADATA_FILENAME = 'classifier-metadata.json'
ARTIFACT_METADATA_SCHEMA_VERSION = 1
GLICLASS_METADATA_SCHEMA_VERSION = 3
ARCHITECTURE_NLI_PAIR = 'nli-pair'
ARCHITECTURE_DIRECT_MULTILABEL = 'direct-multilabel'
ARCHITECTURE_GLICLASS_SINGLE_PASS = 'gliclass-single-pass'
_SUPPORTED_ARCHITECTURES = frozenset({
    ARCHITECTURE_NLI_PAIR,
    ARCHITECTURE_DIRECT_MULTILABEL,
    ARCHITECTURE_GLICLASS_SINGLE_PASS,
})

# Exact training prompts for the GLiClass candidate. Unlike the NLI hypotheses,
# these are concatenated into one prompt-first uni-encoder input.
GLICLASS_LABEL_PROMPTS: dict[str, str] = {
    'trap': (
        'This text warns about a specific mistake, hazard, pitfall, '
        'or failure mode.'
    ),
    'decision': (
        'This text records a decision or commitment that chooses one option '
        'over alternatives.'
    ),
    'constraint': (
        'This text states a rule, policy, convention, invariant, or factual '
        'condition that materially restricts action.'
    ),
    'mechanism': (
        'This text explains how a system, process, component, or structure '
        'is organized, connected, or works.'
    ),
    'procedure': (
        'This text gives sequenced actions or steps for carrying out a task '
        'or operation.'
    ),
}
GLICLASS_MAX_LEN = 768
GLICLASS_LABEL_TOKEN = '<<LABEL>>'
GLICLASS_SEPARATOR_TOKEN = '<<SEP>>'
GLICLASS_PREPROCESSING_SCHEMA = 'daecore.gliclass-preprocessing.v1'
_GLICLASS_REQUIRED_FILES = frozenset({
    'config.json',
    'model.onnx',
    'tokenizer.json',
    'tokenizer_config.json',
})


@dataclass(frozen=True)
class _ArtifactContract:
    architecture: str
    tau: dict[str, float] | None = None
    tau_version: str | None = None
    contract_tau: dict[str, float] | None = None
    contract_tau_version: str | None = None
    classifier_version: str | None = None
    max_length: int = MAX_LEN
    prompt_prefix: str | None = None
    probability_calibration: dict[str, object] | None = None

# Default thresholds of the metadata-free NLI-pair architecture, frozen with
# the retained interim artifact `mb5-v0-interim` (its recall-leaning table
# stamped the write path; its contract table defined the precision tiers).
# The pinned GLiClass bundle carries its own two tables and their identities
# in `classifier-metadata.json`; these constants serve only legacy NLI
# bundles and the parity harnesses that compare against them.
TAU_RECALL_LEANING: dict[str, float] = {
    'trap': 0.6419, 'decision': 0.4152, 'constraint': 0.7226,
    'mechanism': 0.7077, 'procedure': 0.0602,
}
TAU_CONTRACT: dict[str, float] = {
    'trap': 0.8315, 'decision': 0.5773, 'constraint': 0.8878,
    'mechanism': 0.7077, 'procedure': 0.2870,
}
TAU_VERSION_RECALL_LEANING = 'mb5-v0-interim-recall'
TAU_VERSION_CONTRACT = 'mb5-v0-interim-contract'


@dataclass(frozen=True)
class FacetStamps:
    """One classification: the thresholded facet set + the full evidence.

    `content_types` holds the facets whose posterior cleared τ (sorted), or
    `('observation',)` when none did — there is no abstain/empty stamp from
    the classifier; low-margin content is an observation by definition.
    `posteriors` always carries every facet, thresholded or not.
    """
    content_types: tuple[str, ...]
    posteriors: dict[str, float]
    classifier_version: str
    tau_version: str


def _resolve_entailment_index(label2id: dict) -> int:
    """The entailment class index, resolved case-insensitively. Fails CLOSED:
    a model whose labels don't identify an entailment class must never serve
    stamps — for NLI heads, index 0 is commonly the contradiction class, so a
    silent default would INVERT every posterior and mis-route recall."""
    for label, idx in (label2id or {}).items():
        if str(label).strip().lower() == 'entailment':
            return int(idx)
    raise ValueError(
        f'model config has no entailment label (label2id={label2id!r}); '
        f'refusing to serve facet stamps from an unidentifiable head'
    )


def _legacy_architecture_from_config(config: dict) -> str:
    """Resolve a metadata-free artifact only when it proves the legacy shape."""
    try:
        _resolve_entailment_index(config.get('label2id'))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            'classifier metadata is required when config.json does not '
            'unambiguously identify a legacy NLI entailment head'
        ) from exc
    return ARCHITECTURE_NLI_PAIR


def _validate_direct_tau(
    tau: object,
    tau_version: object,
) -> tuple[dict[str, float], str]:
    if (
        not isinstance(tau, dict)
        or set(tau) != set(FACETS)
        or not isinstance(tau_version, str)
        or not tau_version.strip()
        or tau_version in {
            TAU_VERSION_RECALL_LEANING,
            TAU_VERSION_CONTRACT,
        }
    ):
        raise ValueError(
            'direct-multilabel metadata requires its own calibrated '
            'facet thresholds and tau_version'
        )
    normalized: dict[str, float] = {}
    for facet in FACETS:
        value = tau[facet]
        if (
            isinstance(value, bool)
            or not isinstance(value, int | float)
            or not math.isfinite(float(value))
            or not 0.0 <= float(value) <= 1.0
        ):
            raise ValueError(
                'direct-multilabel metadata contains an invalid threshold'
            )
        normalized[facet] = float(value)
    return normalized, tau_version.strip()


def _is_sha256(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        int(value, 16)
    except ValueError:
        return False
    return True


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _validate_gliclass_config(config: dict) -> None:
    if (
        config.get('architecture_type') != 'uni-encoder'
        or config.get('prompt_first') is not True
        or str(config.get('model_type', '')).lower() != 'gliclass'
        or config.get('problem_type') != 'multi_label_classification'
    ):
        raise ValueError(
            'GLiClass config does not declare the frozen prompt-first '
            'uni-encoder multi-label contract'
        )
    architectures = config.get('architectures')
    if (
        not isinstance(architectures, list)
        or 'GLiClassModel' not in architectures
    ):
        raise ValueError(
            'GLiClass config does not identify GLiClassModel'
        )
    max_num_classes = config.get('max_num_classes')
    if (
        isinstance(max_num_classes, bool)
        or not isinstance(max_num_classes, int)
        or max_num_classes < len(FACETS)
    ):
        raise ValueError(
            'GLiClass config cannot represent all classifier facets'
        )


def _validate_gliclass_threshold_tables(
    payload: object,
) -> tuple[dict[str, float], str, dict[str, float], str]:
    if not isinstance(payload, dict) or set(payload) != {
        'recall_leaning',
        'contract',
    }:
        raise ValueError(
            'GLiClass metadata requires recall_leaning and contract '
            'threshold tables'
        )

    normalized: dict[str, tuple[dict[str, float], str]] = {}
    for table_name in ('recall_leaning', 'contract'):
        table = payload[table_name]
        if not isinstance(table, dict) or set(table) != {'version', 'values'}:
            raise ValueError(
                f'GLiClass {table_name} threshold table is malformed'
            )
        try:
            values, version = _validate_direct_tau(
                table['values'],
                table['version'],
            )
        except ValueError as exc:
            raise ValueError(
                f'GLiClass {table_name} threshold table is invalid'
            ) from exc
        normalized[table_name] = values, version

    recall, recall_version = normalized['recall_leaning']
    contract, contract_version = normalized['contract']
    if recall_version == contract_version:
        raise ValueError(
            'GLiClass threshold tables require distinct version identities'
        )
    if (
        recall in (TAU_RECALL_LEANING, TAU_CONTRACT)
        or contract in (TAU_RECALL_LEANING, TAU_CONTRACT)
    ):
        raise ValueError(
            'GLiClass threshold tables must not inherit interim NLI values'
        )
    if any(recall[facet] > contract[facet] for facet in FACETS):
        raise ValueError(
            'GLiClass recall-leaning thresholds must not exceed contract '
            'thresholds'
        )
    return recall, recall_version, contract, contract_version


def _validate_gliclass_probability_calibration(
    payload: object,
) -> dict[str, object]:
    if not isinstance(payload, dict) or set(payload) != {
        'method',
        'probability_clip',
        'temperatures',
    }:
        raise ValueError(
            'GLiClass metadata requires bound probability calibration'
        )
    clip = payload.get('probability_clip')
    temperatures = payload.get('temperatures')
    if (
        payload.get('method') != 'per-facet-temperature-scaling'
        or isinstance(clip, bool)
        or not isinstance(clip, int | float)
        or not math.isfinite(float(clip))
        or not 0.0 < float(clip) < 0.5
        or not isinstance(temperatures, dict)
        or set(temperatures) != set(FACETS)
        or any(
            isinstance(temperatures[facet], bool)
            or not isinstance(temperatures[facet], int | float)
            or not math.isfinite(float(temperatures[facet]))
            or float(temperatures[facet]) <= 0.0
            for facet in FACETS
        )
    ):
        raise ValueError(
            'GLiClass probability calibration parameters are invalid'
        )
    return {
        'method': 'per-facet-temperature-scaling',
        'probability_clip': float(clip),
        'temperatures': {
            facet: float(temperatures[facet]) for facet in FACETS
        },
    }


def _validate_bound_files(model_dir: Path, payload: object) -> None:
    if not isinstance(payload, dict) or set(payload) != _GLICLASS_REQUIRED_FILES:
        raise ValueError(
            'GLiClass metadata must bind exactly the required serving files'
        )
    for name in sorted(_GLICLASS_REQUIRED_FILES):
        binding = payload[name]
        if (
            not isinstance(binding, dict)
            or set(binding) != {'sha256', 'size'}
            or not _is_sha256(binding.get('sha256'))
            or isinstance(binding.get('size'), bool)
            or not isinstance(binding.get('size'), int)
            or binding['size'] < 0
        ):
            raise ValueError(
                f'GLiClass file binding for {name!r} is malformed'
            )
        path = model_dir / name
        if not path.is_file():
            raise ValueError(
                f'GLiClass hash-bound serving file is missing: {name}'
            )
        if path.stat().st_size != binding['size']:
            raise ValueError(
                f'GLiClass serving file size mismatch: {name}'
            )
        if _sha256_file(path) != binding['sha256']:
            raise ValueError(
                f'GLiClass serving file checksum mismatch: {name}'
            )


def _validate_gliclass_preprocessing(payload: object) -> str:
    expected = {
        'schema': GLICLASS_PREPROCESSING_SCHEMA,
        'max_length': GLICLASS_MAX_LEN,
        'prompt_first': True,
        'label_token': GLICLASS_LABEL_TOKEN,
        'separator_token': GLICLASS_SEPARATOR_TOKEN,
        'label_prompts': GLICLASS_LABEL_PROMPTS,
    }
    if payload != expected:
        raise ValueError(
            'GLiClass preprocessing metadata does not match the frozen '
            '768-token training contract'
        )
    return ''.join(
        f'{GLICLASS_LABEL_TOKEN}{GLICLASS_LABEL_PROMPTS[facet]}'
        for facet in FACETS
    ) + GLICLASS_SEPARATOR_TOKEN


def _read_config(model_dir: Path, *, required: bool) -> dict | None:
    config_path = model_dir / 'config.json'
    if not config_path.is_file():
        if required:
            raise ValueError(
                'direct-multilabel artifact requires config.json'
            )
        return None
    try:
        config = json.loads(config_path.read_text(encoding='utf-8'))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f'{config_path} is not valid JSON') from exc
    if not isinstance(config, dict):
        raise ValueError(f'{config_path} is not a JSON object')
    return config


def _resolve_artifact_architecture(
    model_dir: Path,
) -> _ArtifactContract | None:
    """Read and validate the small serving contract.

    ``None`` means the directory does not yet contain enough files to decide;
    model loading will fail normally if it is later used. A present config with
    no metadata is accepted only when it proves the historical NLI contract.
    """
    metadata_path = model_dir / ARTIFACT_METADATA_FILENAME
    if metadata_path.is_file():
        try:
            payload = json.loads(metadata_path.read_text(encoding='utf-8'))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f'classifier metadata {metadata_path} is not valid JSON'
            ) from exc
        architecture = payload.get('architecture') if isinstance(payload, dict) else None
        if architecture == ARCHITECTURE_GLICLASS_SINGLE_PASS:
            required = {
                'schema_version',
                'architecture',
                'classifier_version',
                'facet_order',
                'preprocessing',
                'probability_calibration',
                'threshold_tables',
                'files',
                'source_candidate_sha256',
            }
            if not isinstance(payload, dict) or set(payload) != required:
                raise ValueError(
                    'GLiClass classifier metadata must contain exactly '
                    f'{sorted(required)!r}'
                )
            if payload.get('schema_version') != GLICLASS_METADATA_SCHEMA_VERSION:
                raise ValueError(
                    'GLiClass classifier metadata has unsupported '
                    f'schema_version {payload.get("schema_version")!r}'
                )
            if payload.get('facet_order') != list(FACETS):
                raise ValueError(
                    f'GLiClass metadata facet_order must equal {list(FACETS)!r}'
                )
            classifier_version = payload.get('classifier_version')
            if (
                not isinstance(classifier_version, str)
                or not classifier_version.strip()
                or len(classifier_version) > 128
            ):
                raise ValueError(
                    'GLiClass metadata requires a bounded classifier_version'
                )
            if not _is_sha256(payload.get('source_candidate_sha256')):
                raise ValueError(
                    'GLiClass metadata requires source_candidate_sha256'
                )
            prompt_prefix = _validate_gliclass_preprocessing(
                payload['preprocessing']
            )
            recall, recall_version, contract, contract_version = (
                _validate_gliclass_threshold_tables(
                    payload['threshold_tables']
                )
            )
            probability_calibration = (
                _validate_gliclass_probability_calibration(
                    payload['probability_calibration']
                )
            )
            config = _read_config(model_dir, required=True)
            assert config is not None
            _validate_gliclass_config(config)
            _validate_bound_files(model_dir, payload['files'])
            return _ArtifactContract(
                architecture=ARCHITECTURE_GLICLASS_SINGLE_PASS,
                tau=recall,
                tau_version=recall_version,
                contract_tau=contract,
                contract_tau_version=contract_version,
                classifier_version=classifier_version.strip(),
                max_length=GLICLASS_MAX_LEN,
                prompt_prefix=prompt_prefix,
                probability_calibration=probability_calibration,
            )
        required = {'schema_version', 'architecture', 'facet_order'}
        if architecture == ARCHITECTURE_DIRECT_MULTILABEL:
            required |= {'tau', 'tau_version'}
        if not isinstance(payload, dict) or set(payload) != required:
            raise ValueError(
                f'classifier metadata must contain exactly {sorted(required)!r}'
            )
        schema_version = payload.get('schema_version')
        if (
            not isinstance(schema_version, int)
            or isinstance(schema_version, bool)
            or schema_version != ARTIFACT_METADATA_SCHEMA_VERSION
        ):
            raise ValueError(
                f'classifier metadata has unsupported schema_version '
                f'{schema_version!r}'
            )
        if architecture not in _SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f'classifier metadata names unsupported architecture '
                f'{architecture!r}'
            )
        if payload.get('facet_order') != list(FACETS):
            raise ValueError(
                f'classifier metadata facet_order must equal {list(FACETS)!r}'
            )
        if architecture == ARCHITECTURE_DIRECT_MULTILABEL:
            tau, tau_version = _validate_direct_tau(
                payload['tau'],
                payload['tau_version'],
            )
            config = _read_config(model_dir, required=True)
            assert config is not None
            _validate_direct_label_mapping(config)
            return _ArtifactContract(
                architecture=str(architecture),
                tau=tau,
                tau_version=tau_version,
            )
        return _ArtifactContract(architecture=str(architecture))

    config = _read_config(model_dir, required=False)
    if config is None:
        return None
    return _ArtifactContract(
        architecture=_legacy_architecture_from_config(config),
    )


def _validate_direct_label_mapping(config: dict) -> None:
    """Reject config metadata that contradicts the declared output order."""
    expected_label2id = {
        facet: index for index, facet in enumerate(FACETS)
    }
    expected_id2label = {
        index: facet for index, facet in enumerate(FACETS)
    }
    label2id = config.get('label2id')
    if label2id is not None:
        if not isinstance(label2id, dict) or not label2id:
            raise ValueError(
                'classifier metadata conflicts with malformed config label2id'
            )
        try:
            actual_label2id = {
                str(label): int(index)
                for label, index in label2id.items()
            }
        except (TypeError, ValueError) as exc:
            raise ValueError(
                'classifier metadata conflicts with malformed config label2id'
            ) from exc
        if actual_label2id != expected_label2id:
            raise ValueError(
                'classifier metadata facet_order conflicts with config '
                f'label2id {label2id!r}'
            )
    id2label = config.get('id2label')
    if id2label is not None:
        if not isinstance(id2label, dict) or not id2label:
            raise ValueError(
                'classifier metadata conflicts with malformed config id2label'
            )
        try:
            actual_id2label = {
                int(index): str(label)
                for index, label in id2label.items()
            }
        except (TypeError, ValueError) as exc:
            raise ValueError(
                'classifier metadata conflicts with malformed config id2label'
            ) from exc
        if actual_id2label != expected_id2label:
            raise ValueError(
                'classifier metadata facet_order conflicts with config '
                f'id2label {id2label!r}'
            )
    num_labels = config.get('num_labels')
    if num_labels is not None and (
        isinstance(num_labels, bool)
        or not isinstance(num_labels, int)
        or num_labels != len(FACETS)
    ):
        raise ValueError(
            'classifier metadata conflicts with config num_labels'
        )
    problem_type = config.get('problem_type')
    if problem_type is not None and problem_type != 'multi_label_classification':
        raise ValueError(
            'classifier metadata conflicts with config problem_type'
        )


def _direct_posteriors_from_logits(
    logits,
    *,
    batch_size: int,
) -> list[list[float]]:
    """Validate ``[batch, facet]`` geometry, then apply independent sigmoid."""
    import numpy as np

    try:
        values = np.asarray(logits, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            'direct-multilabel logits must be a numeric array'
        ) from exc
    expected_shape = (batch_size, len(FACETS))
    if values.shape != expected_shape:
        raise ValueError(
            f'direct-multilabel logits shape {values.shape!r} does not match '
            f'{expected_shape!r}'
        )
    if not np.isfinite(values).all():
        raise ValueError('direct-multilabel logits contain non-finite values')
    # Clipping avoids overflow while preserving float32 sigmoid to far beyond
    # the point where FacetStamps' six-decimal storage rounds to 0 or 1.
    probabilities = 1.0 / (
        1.0 + np.exp(-np.clip(values, -80.0, 80.0))
    )
    return [
        [float(probability) for probability in row]
        for row in probabilities
    ]


def _temperature_scale_probability(
    probability: float,
    *,
    temperature: float,
    clip: float,
) -> float:
    bounded = min(max(float(probability), clip), 1.0 - clip)
    scaled_logit = math.log(bounded / (1.0 - bounded)) / temperature
    if scaled_logit >= 0.0:
        exp_negative = math.exp(-scaled_logit)
        return 1.0 / (1.0 + exp_negative)
    exp_positive = math.exp(scaled_logit)
    return exp_positive / (1.0 + exp_positive)


def _validate_onnx_session_geometry(session) -> None:
    """Require the exported single-pass graph's dynamic five-logit contract."""
    inputs = {node.name: node for node in session.get_inputs()}
    outputs = {node.name: node for node in session.get_outputs()}
    if set(inputs) != {'input_ids', 'attention_mask'}:
        raise ValueError(
            'single-pass ONNX graph must expose only input_ids and '
            'attention_mask'
        )
    if set(outputs) != {'logits'}:
        raise ValueError(
            'single-pass ONNX graph must expose exactly logits'
        )
    for name, node in inputs.items():
        shape = node.shape
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or any(isinstance(dimension, int) for dimension in shape)
        ):
            raise ValueError(
                f'single-pass ONNX input {name!r} must have dynamic '
                'batch and sequence dimensions'
            )
        if node.type != 'tensor(int64)':
            raise ValueError(
                f'single-pass ONNX input {name!r} must be int64'
            )
    logits = outputs['logits']
    if (
        not isinstance(logits.shape, list)
        or len(logits.shape) != 2
        or isinstance(logits.shape[0], int)
    ):
        raise ValueError(
            'single-pass ONNX logits must have a dynamic batch dimension'
        )
    if logits.shape[1] != len(FACETS):
        raise ValueError(
            'single-pass ONNX logits must expose exactly five facets'
        )
    if logits.type not in {'tensor(float)', 'tensor(float16)'}:
        raise ValueError(
            'single-pass ONNX logits must be floating point'
        )


def _detect_backend(model_dir: Path) -> str:
    """'onnx' when the exported bundle is present (the preferred engine),
    else 'torch'. Detection is file-shape only — cheap enough for
    availability checks that must not import an ML stack."""
    if (model_dir / 'model.onnx').exists() and (model_dir / 'tokenizer.json').exists():
        return 'onnx'
    return 'torch'


# === Bundle delivery (shared managed-artifact layer) ===
#
# The fine-tuned classifier ships from a public Hugging Face repo and is
# delivered through `model.assets.stage_managed_bundle` exactly like the
# embedder and reranker bundles: pinned immutable revision, complete artifact
# manifest with exact byte counts and digests, cross-process locking,
# resumable staging, sentinel-last publication. The wheel stays small; the
# binary is pulled on demand and byte-verified before the directory is
# trusted. `load_default()` only RESOLVES an already-staged bundle — it never
# downloads — so the cheap/offline guarantee holds.


@dataclass(frozen=True)
class ClassifierRealization:
    """One provider-bound execution of the pinned classifier graph.

    ``key`` is the realization identity the execution-profile registry binds
    a placement to, so a profile can name exactly which qualified execution
    it selects. ``geometry`` is the qualified batch envelope and memory model
    of an accelerated realization, from which a session plans its batches
    against the live device budget; a realization without one serves
    ``fixed_rows`` per forward pass. The CPU realization serves one row at a
    time: its threads already saturate the cores on a single row, every
    further row only pads to the batch's longest row and grows the attention
    scratch, and at real section lengths (median 472 tokens, a fifth at the
    768 cap) 48 rows ran 1.9 times slower per section than single rows while
    peaking at 8.5 GiB of process memory against 0.9.
    """

    provider: str
    key: str
    geometry: RealizationGeometry | None = None
    fixed_rows: int = 1


@dataclass(frozen=True)
class ClassifierBundleSpec:
    """What to download to stand up the classifier bundle on
    first use. The ONNX engine hardcodes `model.onnx`; the bundle's
    `tokenizer.json` is self-contained (no `special_tokens_map.json`)."""

    bundle_id: str
    hf_repo: str
    revision: str          # immutable HF commit pin — never stage from a mutable `main`
    onnx_file: str         # name within the HF repo; copied flat to model.onnx
    # Execution providers registered as serving realizations for THIS exact
    # artifact, always stated: provider qualification is per-graph evidence,
    # not a property of ONNX files in general, so an unlisted provider is
    # filtered before session construction rather than trusted to execute
    # the graph.
    realizations: tuple[ClassifierRealization, ...]
    artifacts: tuple[ArtifactFile, ...] = field(default_factory=tuple)
    classifier_version: str = ''
    # The contract threshold table of the pinned metadata file, carried in
    # source so the Composer's strict-role cues and the loader read ONE
    # table: a staged metadata file that declares this bundle's identity but
    # carries a different contract table is refused at load.
    contract_thresholds: tuple[tuple[str, float], ...] = ()

    @property
    def qualified_providers(self) -> tuple[str, ...]:
        return tuple(entry.provider for entry in self.realizations)

    @property
    def contract_tau(self) -> dict[str, float]:
        return dict(self.contract_thresholds)

    @property
    def contract_tau_version(self) -> str:
        return f'{self.classifier_version}-contract'

    def realization_for(self, provider: str) -> ClassifierRealization | None:
        for entry in self.realizations:
            if entry.provider == provider:
                return entry
        return None

    def managed_bundle(self) -> ManagedBundle:
        return ManagedBundle(
            bundle=self.bundle_id.removeprefix('daecore/'),
            hf_repo=self.hf_repo,
            revision=self.revision,
            artifacts=self.artifacts,
        )


# The single bundle daecore stages for the classifier: the five-facet GLiClass
# single-pass bundle with unchanged learned weights and a CUDA/Vulkan graph.
# Pins are immutable: the revision is a
# commit SHA (not `main`), and every artifact carries its exact byte count and
# sha256 so a corrupt copy is never trusted. The fifth file binds the
# architecture, prompts, calibration, and both threshold tables; the nominee
# receipt binds it by canonical JSON hash.
#
# The realizations are the provider qualification evidence of that exact
# graph on the reference card: the marginal
# device cost per row per padded token at the 768-token ceiling, and the warm
# per-row time at that ceiling. Both accelerators cap batches at eight rows;
# fresh GPU admission permits only one row when capacity is unknown.
# The CPU realization serves one row per pass (see
# ``ClassifierRealization``).
CLASSIFIER_BUNDLE = ClassifierBundleSpec(
    bundle_id='daecore/classifier',
    hf_repo='Daecore/gliclass-knowledge-classifier-v2',
    revision='53b5e08867ff92abd5515a267184fdfbe83a9708',
    onnx_file='model.onnx',
    artifacts=(
        ArtifactFile(
            'model.onnx', 'model.onnx',
            '7e9b7e37afc06a23a89ba064e1255363cdc3140ff4b2823f5dae5865945621dc', 452831012,
        ),
        ArtifactFile(
            'tokenizer.json', 'tokenizer.json',
            '519648948c4c59da1af88f2cf2c8b4f84417b5c673981bc9809abf84cda1b7cc', 8649234,
        ),
        ArtifactFile(
            'config.json', 'config.json',
            '9bad60c87ac3e047bc838ca7e6897a6fe265180eeffce4e62aabc1e9c828d606', 2118,
        ),
        ArtifactFile(
            'tokenizer_config.json', 'tokenizer_config.json',
            '9d5220b355d2cb9a7df69deccca45509ce1c9a857990fb1047c48403b0f6ddfb', 1692,
        ),
        ArtifactFile(
            'classifier-metadata.json', 'classifier-metadata.json',
            '736d8b615fb8c4bd7cc36d1c2e0e86bbe096d63dc373d047ca75af9cc6119a11', 2674,
        ),
        ArtifactFile(
            'vulkan-derivation.json', 'vulkan-derivation.json',
            '472be46b2c127c4bf38dcf1db3d5dfe65672a6ea66164677d91a2cbb2d05ee70', 5782,
        ),
    ),
    classifier_version='gliclass-std-base-v3-daecore-5facet-qint8-v2',
    contract_thresholds=(
        ('trap', 0.9759885),
        ('decision', 0.48485),
        ('constraint', 0.9928175),
        ('mechanism', 0.8998575),
        ('procedure', 0.5776285),
    ),
    realizations=(
        ClassifierRealization('CPUExecutionProvider', 'gliclass-fp32-cpu'),
        ClassifierRealization(
            'CUDAExecutionProvider', 'gliclass-fp32-cuda',
            RealizationGeometry(
                max_tokens=GLICLASS_MAX_LEN, floor_rows=4, max_rows=8,
                bytes_per_row_token=284_000,
                reference_ms_per_row=45.0,
            ),
        ),
        ClassifierRealization(
            'WebGpuExecutionProvider', 'gliclass-fp32-vulkan',
            RealizationGeometry(
                max_tokens=GLICLASS_MAX_LEN, floor_rows=1, max_rows=8,
                bytes_per_row_token=512 << 10,
                reference_ms_per_row=150.0,
            ),
        ),
    ),
)


def filter_classifier_providers(
    providers, realizations: tuple[ClassifierRealization, ...] | None = None,
) -> list[str]:
    """Restrict a provider chain to the providers a bundle's realizations qualify.

    Pure data policy mirroring the embedder's ``filter_embed_providers``:
    unqualified providers are dropped, and the result can never be empty —
    CPU is every graph's floor realization. ``realizations`` defaults to the
    pinned release bundle's.
    """
    registered = CLASSIFIER_BUNDLE.realizations if realizations is None else realizations
    qualified = {entry.provider for entry in registered}
    filtered = [p for p in providers if p in qualified]
    return filtered or ['CPUExecutionProvider']

# Stable display/version tag for the managed classifier bundle. The bundle
# DIRECTORY name now carries revision + manifest identity, so the stamped
# classifier version must not derive from it — stamps written before the
# layout change would otherwise read as a different classifier.
_CLASSIFIER_BUNDLE_TAG = 'classifier'


def _classifier_bundle_dir() -> Path:
    """The managed bundle directory the registered classifier serves from."""
    return CLASSIFIER_BUNDLE.managed_bundle().dir()


def classifier_bundle_ready() -> bool:
    """True when the registered classifier bundle verifies on disk.

    Exact evidence through the shared managed layer: sentinel plus every
    registered artifact's byte count and digest (memoized per process)."""
    try:
        return bundle_ready(CLASSIFIER_BUNDLE.managed_bundle())
    except ValueError:
        return False


def _ensure_classifier_staged() -> Path:
    """Deliver the classifier bundle on first use; return the verified dir.

    On a staging failure (network / checksum) the sentinel is NOT written, so
    a later call re-stages — and `classifier_bundle_ready` keeps reporting
    unstaged in the meantime. Interrupted transfers resume from the shared
    staging directory in any process."""
    return stage_managed_bundle(
        CLASSIFIER_BUNDLE.managed_bundle(),
        quiet=True,
        label=f'classifier {CLASSIFIER_BUNDLE.bundle_id}',
    )


def stamps_from_posteriors(
    posteriors: dict[str, float],
    *,
    tau: dict[str, float],
    classifier_version: str,
    tau_version: str,
) -> FacetStamps:
    """Threshold a posterior map into a FacetStamps. Pure — re-thresholding a
    stored posterior map goes through here, identical to a fresh classify."""
    core = tuple(sorted(f for f in FACETS if posteriors.get(f, 0.0) >= tau[f]))
    if not core:
        core = ('observation',)
    return FacetStamps(
        content_types=core,
        posteriors={f: round(float(posteriors.get(f, 0.0)), 6) for f in FACETS},
        classifier_version=classifier_version,
        tau_version=tau_version,
    )


class _SessionReplaced(Exception):
    """The session serving a batch was replaced by another tier, or by another
    thread's transition, before the batch answered. The planner re-plans its
    pending rows, the faulted batch's included, against the session now
    serving, so a batch sized for an accelerator is never run whole on the
    floor."""


class FacetClassifier:
    """Architecture-aware classifier over a local model directory.

    Lazy: engine imports and model load happen on first classify, never at
    construction, so config/doctor paths can hold an instance without paying
    the load. Thread-safety follows the underlying engine's eval-mode
    inference (no gradient state); callers serialize writes anyway (single
    drainer / single indexer pass).
    """

    def __init__(
        self,
        model_dir: str | Path,
        *,
        tau: dict[str, float] | None = None,
        tau_version: str | None = None,
        backend: str | None = None,
        providers: list[str] | None = None,
        version_tag: str | None = None,
        role: ModelRole = ModelRole.BULK_CLASSIFICATION,
        realizations: tuple[ClassifierRealization, ...] = (),
    ) -> None:
        if backend not in (None, 'onnx', 'torch'):
            raise ValueError(f'unknown backend {backend!r}')
        self.model_dir = Path(model_dir)
        # Stable stamp prefix for explicit evaluation artifacts whose
        # directory name is not their model identity. Production always
        # supplies the release bundle tag below.
        self._version_tag = version_tag
        contract = _resolve_artifact_architecture(self.model_dir)
        self._architecture = (
            contract.architecture if contract is not None else None
        )
        self._max_length = (
            contract.max_length if contract is not None else MAX_LEN
        )
        self._prompt_prefix = (
            contract.prompt_prefix if contract is not None else None
        )
        self._probability_calibration = (
            contract.probability_calibration
            if contract is not None
            else None
        )
        if self._architecture in {
            ARCHITECTURE_DIRECT_MULTILABEL,
            ARCHITECTURE_GLICLASS_SINGLE_PASS,
        }:
            assert contract is not None
            assert contract.tau is not None
            assert contract.tau_version is not None
            if tau is not None and dict(tau) != contract.tau:
                raise ValueError(
                    'single-pass thresholds do not match artifact metadata'
                )
            if (
                tau_version is not None
                and tau_version != contract.tau_version
            ):
                raise ValueError(
                    'single-pass tau_version does not match artifact metadata'
                )
            self.tau = dict(contract.tau)
            self.tau_version = contract.tau_version
            self.contract_tau = dict(
                contract.contract_tau or contract.tau
            )
            self.contract_tau_version = (
                contract.contract_tau_version or contract.tau_version
            )
            if contract.classifier_version == CLASSIFIER_BUNDLE.classifier_version and (
                self.contract_tau != CLASSIFIER_BUNDLE.contract_tau
                or self.contract_tau_version != CLASSIFIER_BUNDLE.contract_tau_version
            ):
                raise ValueError(
                    'classifier metadata declares the pinned bundle identity '
                    'but its contract threshold table differs from the pin'
                )
        else:
            self.tau = (
                dict(tau)
                if tau is not None
                else dict(TAU_RECALL_LEANING)
            )
            self.tau_version = (
                tau_version
                if tau_version is not None
                else TAU_VERSION_RECALL_LEANING
            )
            self.contract_tau = dict(TAU_CONTRACT)
            self.contract_tau_version = TAU_VERSION_CONTRACT
        if (
            self._architecture == ARCHITECTURE_GLICLASS_SINGLE_PASS
            and backend == 'torch'
        ):
            raise ValueError(
                'GLiClass production serving requires the hash-bound ONNX '
                'artifact'
            )
        # An explicit backend pins the engine (parity harnesses compare both
        # over one bundle); None auto-detects at first load.
        self._backend: str | None = backend
        # Explicit ONNX execution providers, or None for the active profile's
        # placement of `role` (the write role follows its own placement: CUDA
        # under the CUDA profile, CPU under Vulkan whose worker serialises
        # every caller).
        self._providers = providers
        # The placement role this instance serves: it selects the provider
        # tiers, and its incident circuits decide whether an accelerated
        # tier may be used or is being re-proved by a half-open campaign.
        self._role = role
        # The qualified realizations of the bundle this instance serves: the
        # providers it may build on, each one's batch policy (a device-budget
        # geometry or fixed rows), and the tiers a placement's fallbacks name.
        # An evaluation instance over another directory passes none and is
        # served on its explicit providers with the legacy fixed batch.
        self._realizations = tuple(realizations)
        self._model = None
        self._tokenizer = None
        self._session = None
        self._tok = None
        # Unpadded twin of `_tok` for measuring token lengths ahead of batch
        # planning; the live batch plan of an accelerated session; the lead
        # provider whose device budget that plan follows; the ordered
        # provider tiers this instance may fall through and the one it is
        # on. The shared incident ledger owns half-open campaigns.
        self._length_tok = None
        self._geometry: SessionGeometry | None = None
        self._fixed_rows: int | None = None
        self._lead_provider: str | None = None
        self._tiers: list[str] | None = None
        self._tier_index = 0
        # Session transitions (first build, rebuild, fallthrough, restore)
        # and each planned native batch share one re-entrant lock. Planning,
        # tokenization, execution and recovery cannot cross a transition.
        # Release it between batches so callers can interleave. After a
        # capacity refusal the primary is held off
        # for a while so the write path does not rebuild an accelerated
        # session on every call while another application holds the device.
        self._tier_lock = threading.RLock()
        self._session_peers = weakref.WeakSet((self,))
        self._session_key = None
        self._session_generation = 0
        self._primary_hold_until = 0.0
        self._entail_idx: int | None = None
        self._version: str | None = (
            contract.classifier_version
            if contract is not None
            else None
        )

    @property
    def version(self) -> str:
        """Artifact identity: directory name + weights-hash prefix. Computed
        from the weights file so a silently swapped model cannot keep stamping
        under the old version string. `model.safetensors` is the identity
        anchor even when serving via ONNX — the export is an engine change,
        not a new instrument — with `model.onnx` as the hash source only for
        bundles that ship without the original weights."""
        if self._version is None:
            tag = self._version_tag or self.model_dir.name
            weights = self.model_dir / 'model.safetensors'
            if not weights.exists():
                weights = self.model_dir / 'model.onnx'
            if weights.exists():
                h = hashlib.sha256()
                with open(weights, 'rb') as f:
                    for block in iter(lambda: f.read(1 << 20), b''):
                        h.update(block)
                tag = f'{tag}@{h.hexdigest()[:8]}'
            self._version = tag
        return self._version

    def _load(self) -> None:
        # Under the transition lock: two threads on a lockless path could
        # otherwise each build an inference session on the same instance.
        with self._tier_lock:
            if self._model is not None or self._session is not None:
                return
            if self._backend is None:
                self._backend = _detect_backend(self.model_dir)
            if (
                self._architecture == ARCHITECTURE_GLICLASS_SINGLE_PASS
                and self._backend != 'onnx'
            ):
                raise ValueError(
                    'GLiClass production serving requires model.onnx and '
                    'tokenizer.json'
                )
            if self._backend == 'onnx':
                self._load_onnx()
            else:
                self._load_torch()

    def release(self) -> None:
        """Drop any loaded inference session/model so its accelerator memory is
        freed before another model loads. Used by sequential build residency,
        where the embedder and this classifier must not be resident at once.
        Idempotent — a later classify lazily reloads (`_load`)."""
        with self._tier_lock:
            memory = getattr(self, '_torch_memory', None)
            if memory is not None:
                with MODEL_SCHEDULER.hold(provider=memory.provider, operation='evaluation model release'):
                    self._model = None
                    memory.released()
                self._torch_memory = None
            else:
                self._model = None
            self._tokenizer = None
            self._tok = None
            self._length_tok = None
            self._lead_provider = None
            self._drop_session()

    def _load_onnx(self) -> None:
        """Bind the tokenizers once, then build on the first usable tier.

        The first build is governed by the same fault policy as a rebuild: a
        provider fault at construction falls through the tiers instead of
        escaping, so a card that cannot host the session serves the floor
        rather than disabling the classifier for the life of the process.
        """
        from daecore.inference.providers import classifier_providers

        if self._tok is None:
            self._bind_tokenizers()
        if self._tiers is None:
            # Explicit `providers` wins; otherwise the active profile's
            # placement for this role, resolved through the named helper so
            # a caller that pins one (the admission benchmark pins bulk
            # classification to CPU) is honoured. Either way the chain is
            # filtered to the providers this instance's realizations qualify,
            # so an unqualified provider never reaches session construction;
            # an instance without realizations serves its explicit chain.
            chain = self._providers or classifier_providers(self._role)
            if self._realizations:
                chain = filter_classifier_providers(chain, self._realizations)
            self._tiers = self._provider_tiers(chain)
            self._tier_index = self._first_usable_tier()
        self._build_on_current_tier()

    def _bind_tokenizers(self) -> None:
        from tokenizers import Tokenizer

        config = json.loads(
            (self.model_dir / 'config.json').read_text(encoding='utf-8'),
        )
        if self._architecture is None:
            self._architecture = _legacy_architecture_from_config(config)
        if self._architecture == ARCHITECTURE_NLI_PAIR:
            self._entail_idx = _resolve_entailment_index(config.get('label2id'))
        elif self._architecture == ARCHITECTURE_DIRECT_MULTILABEL:
            _validate_direct_label_mapping(config)
        elif self._architecture == ARCHITECTURE_GLICLASS_SINGLE_PASS:
            _validate_gliclass_config(config)
        else:  # pragma: no cover - constructor/metadata validation owns this
            raise ValueError(
                f'unsupported classifier architecture {self._architecture!r}'
            )
        tok = Tokenizer.from_file(str(self.model_dir / 'tokenizer.json'))
        tok.enable_truncation(
            self._max_length,
            strategy=(
                'only_first'
                if self._architecture == ARCHITECTURE_NLI_PAIR
                else 'longest_first'
            ),
        )
        pad_token = '[PAD]'
        tok_config_path = self.model_dir / 'tokenizer_config.json'
        if tok_config_path.exists():
            try:
                tok_config = json.loads(tok_config_path.read_text(encoding='utf-8'))
                pad_token = str(tok_config.get('pad_token') or pad_token)
            except ValueError:
                pass
        # Longest-in-batch padding, snapped to multiples of 32 tokens: batches
        # arrive length-sorted (see classify_batch), so free-running pad
        # lengths would present ~one new (batch, seq) input shape per batch
        # and Vulkan JIT-compiles kernels per shape. Snapping bounds the
        # shape count at MAX_LEN/32 while short batches stay cheap. Padding is
        # attention-masked, so logits — and the pinned tau tables — are
        # unchanged.
        tok.enable_padding(
            pad_id=int(config.get('pad_token_id') or 0), pad_token=pad_token,
            pad_to_multiple_of=32,
        )
        self._tok = tok
        # Batch planning needs each row's true length before padding; the
        # padded tokenizer answers only the batch maximum, so a second,
        # unpadded instance with the same truncation measures lengths.
        length_tok = Tokenizer.from_file(str(self.model_dir / 'tokenizer.json'))
        length_tok.enable_truncation(
            self._max_length,
            strategy=(
                'only_first'
                if self._architecture == ARCHITECTURE_NLI_PAIR
                else 'longest_first'
            ),
        )
        length_tok.no_padding()
        self._length_tok = length_tok

    def _realization_for(self, provider: str) -> ClassifierRealization | None:
        return next(
            (entry for entry in self._realizations if entry.provider == provider), None,
        )

    def _build_session(self) -> None:
        """Construct the inference session on the current tier.

        An accelerated realization plans its batches against the device
        budget read now, and a CUDA session is capped at that plan so an
        over-plan is refused rather than paged; a realization without a
        budget serves its fixed rows. A
        qualified accelerated realization owns its own retry (one whole-batch
        retry on a rebuilt session, then fallthrough), so the Vulkan
        worker's crash retry is disabled for it: one retry, one owner.
        Vulkan construction and execution live in the crash-contained
        worker; LockedSession still serializes any local unknown provider.
        The log floor stays at ERROR, scoped to this session: the previous
        DeBERTa-v3 bundle emitted ~70 benign constant-folding WARNINGs per
        build, and quieting is harmless for any bundle. The session lives for
        the daemon's whole life (write-classifier singleton, ingest
        classifier): capped thread pools, spinning disabled, or an idle
        daemon's native pool can hold whole cores (see
        providers.resident_session_options).
        """
        assert self._tiers is not None
        lead = self._tiers[self._tier_index]
        provider_chain = [lead] if lead == CPU_PROVIDER else [lead, CPU_PROVIDER]
        realization = self._realization_for(lead)
        geometry = None
        fixed_rows = realization.fixed_rows if realization is not None else None
        if realization is not None and realization.geometry is not None:
            geometry = SessionGeometry(realization.geometry, None)
        from daecore.inference.providers import provider_entries, resident_intra_op_threads

        threads = resident_intra_op_threads()
        session_key = (
            provider_entries(provider_chain), threads,
            None if geometry is None else geometry.geometry,
        )
        session = next((peer._session for peer in self._session_peers
                        if peer._session is not None and peer._session_key == session_key), None)
        if session is None:
            session = create_resident_session(
                self.model_dir / 'model.onnx',
                providers=provider_chain,
                intra_op_threads=threads,
                log_severity_level=3,
                retry_on_crash=geometry is None,
                geometry=geometry.geometry if geometry is not None else None,
            )
        if self._architecture in {
            ARCHITECTURE_DIRECT_MULTILABEL,
            ARCHITECTURE_GLICLASS_SINGLE_PASS,
        }:
            _validate_onnx_session_geometry(session)
        if geometry is not None:
            geometry.session_started()
            geometry.observe_budget(session.device_memory())
        self._geometry = geometry
        self._fixed_rows = fixed_rows
        self._lead_provider = lead
        self._session = LockedSession(session)
        self._session_key = session_key
        self._session_generation += 1

    def _load_torch(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        from daecore.inference.memory_budget import ModelMemory

        self._torch_memory = ModelMemory('CUDAExecutionProvider' if str(device).startswith('cuda') else CPU_PROVIDER,
                                         self.model_dir)
        with MODEL_SCHEDULER.hold(provider=str(device), operation='evaluation classifier construction'):
            with self._torch_memory.construction():
                self._model = (
                    AutoModelForSequenceClassification.from_pretrained(str(self.model_dir))
                    .to(device)
                    .eval()
                )
        self._device = device
        config = self._model.config.to_dict()
        if self._architecture is None:
            self._architecture = _legacy_architecture_from_config(config)
        if self._architecture == ARCHITECTURE_NLI_PAIR:
            self._entail_idx = _resolve_entailment_index(
                self._model.config.label2id
            )
        elif self._architecture == ARCHITECTURE_DIRECT_MULTILABEL:
            _validate_direct_label_mapping(config)
        elif self._architecture == ARCHITECTURE_GLICLASS_SINGLE_PASS:
            raise ValueError(
                'GLiClass production serving is ONNX-only'
            )
        else:  # pragma: no cover - constructor/metadata validation owns this
            raise ValueError(
                f'unsupported classifier architecture {self._architecture!r}'
            )

    def _entail_probs_onnx(self, premises: list[str], hypothesis: str) -> list[float]:
        import numpy as np

        encs = self._tok.encode_batch([(p, hypothesis) for p in premises])
        ids = np.array([e.ids for e in encs], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        logits = self._session.run(
            ['logits'], {'input_ids': ids, 'attention_mask': mask},
        )[0].astype(np.float32)
        shifted = logits - logits.max(axis=-1, keepdims=True)
        exp = np.exp(shifted)
        probs = exp / exp.sum(axis=-1, keepdims=True)
        return [float(p) for p in probs[:, self._entail_idx]]

    def _entail_probs_torch(self, premises: list[str], hypothesis: str) -> list[float]:
        import torch

        try:
            with MODEL_SCHEDULER.hold(provider=str(self._device), operation='evaluation classification'), torch.no_grad():
                enc = self._tokenizer(
                    premises,
                    [hypothesis] * len(premises),
                    truncation='only_first',
                    max_length=MAX_LEN,
                    padding=True,
                    return_tensors='pt',
                ).to(self._device)
                with self._torch_memory.batch(None, enc):
                    probs = torch.softmax(
                        self._model(**enc).logits.float(), -1
                    )[:, self._entail_idx].cpu().numpy()
        except AcceleratorError as exc:
            if exc.code != 'gpu_capacity_unknown' or len(premises) <= 1:
                raise
            return [value for text in premises for value in self._entail_probs_torch([text], hypothesis)]
        return [float(p) for p in probs]

    def _direct_probs_onnx(self, texts: list[str]) -> list[list[float]]:
        import numpy as np

        encs = self._tok.encode_batch(texts)
        ids = np.array([encoding.ids for encoding in encs], dtype=np.int64)
        mask = np.array(
            [encoding.attention_mask for encoding in encs],
            dtype=np.int64,
        )
        logits = self._session.run(
            ['logits'], {'input_ids': ids, 'attention_mask': mask},
        )[0]
        return _direct_posteriors_from_logits(
            logits,
            batch_size=len(texts),
        )

    def _gliclass_probs_onnx(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        if self._prompt_prefix is None:
            raise ValueError(
                'GLiClass prompt preprocessing was not bound by metadata'
            )
        raw_probabilities = self._direct_probs_onnx([
            f'{self._prompt_prefix}{text}'
            for text in texts
        ])
        if self._probability_calibration is None:
            raise ValueError(
                'GLiClass probability calibration was not bound by metadata'
            )
        temperatures = self._probability_calibration['temperatures']
        clip = float(self._probability_calibration['probability_clip'])
        return [
            [
                _temperature_scale_probability(
                    probability,
                    temperature=float(temperatures[facet]),
                    clip=clip,
                )
                for facet, probability in zip(FACETS, row, strict=True)
            ]
            for row in raw_probabilities
        ]

    def _direct_probs_torch(self, texts: list[str]) -> list[list[float]]:
        import torch

        try:
            with MODEL_SCHEDULER.hold(provider=str(self._device), operation='evaluation classification'), torch.no_grad():
                enc = self._tokenizer(
                    texts,
                    truncation=True,
                    max_length=MAX_LEN,
                    padding=True,
                    return_tensors='pt',
                ).to(self._device)
                with self._torch_memory.batch(None, enc):
                    logits = self._model(**enc).logits.float().cpu().numpy()
        except AcceleratorError as exc:
            if exc.code != 'gpu_capacity_unknown' or len(texts) <= 1:
                raise
            return [value for text in texts for value in self._direct_probs_torch([text])]
        return _direct_posteriors_from_logits(
            logits,
            batch_size=len(texts),
        )

    def classify(self, text: str) -> FacetStamps:
        return self.classify_batch([text])[0]

    def _provider_tiers(self, chain: list[str]) -> list[str]:
        """The ordered providers this instance may serve on, lead first.

        The lead is the filtered chain's head; the fallbacks are the role
        placement's ``fallback_realizations`` mapped through this instance's
        realizations, in order; CPU is the terminal floor whether
        or not the placement lists it. A fallback tier whose provider this
        runtime cannot load is dropped with a note, never
        silently. The lead is never dropped: a lead this runtime cannot load
        fails at session construction with the real error, which boot
        already reports as a suspect profile.
        """
        lead = chain[0]
        tiers = [lead]
        if self._providers is None:
            from daecore.inference.profile import placement

            for key in placement(self._role).fallback_realizations:
                entry = next(
                    (item for item in self._realizations if item.key == key), None,
                )
                if entry is not None and entry.provider not in tiers:
                    tiers.append(entry.provider)
        if CPU_PROVIDER not in tiers:
            tiers.append(CPU_PROVIDER)
        try:
            import onnxruntime as ort

            loadable = set(ort.get_available_providers())
        except Exception:  # noqa: BLE001 - session construction reports the real error
            loadable = set(tiers)
        usable = [lead]
        for provider in tiers[1:]:
            if provider == CPU_PROVIDER or provider in loadable:
                usable.append(provider)
            else:
                print(
                    f'daecore: classifier {self._role.value} fallback tier '
                    f'{provider} is not loadable in this runtime and is skipped',
                    file=sys.stderr,
                )
        return usable

    def _first_usable_tier(self) -> int:
        """The first tier whose incident circuit allows use, marking a campaign."""
        from daecore.inference import profile as execution_profile

        assert self._tiers is not None
        circuits = execution_profile.default_circuits()
        for index, provider in enumerate(self._tiers):
            if provider == CPU_PROVIDER:
                return index
            decision = self._provider_admission(circuits, provider)
            if decision.use == execution_profile.BLOCKED:
                print(
                    f'daecore: classifier {self._role.value} skips {provider} '
                    f'({decision.reason})',
                    file=sys.stderr,
                )
                continue
            return index
        return len(self._tiers) - 1

    def _drop_session(self) -> None:
        """Release the current session so its device memory is free before a
        replacement is built. Called under the transition lock."""
        previous = self._session
        for peer in self._session_peers:
            if peer._session is previous:
                peer._session = None
                peer._geometry = None
                peer._session_key = None
                if peer is not self:
                    peer._session_generation += 1
        # An exception traceback can still own the old proxy during rebuild.
        # Explicit close queues native release even while that proxy is alive.
        close = getattr(previous, 'close', None)
        if callable(close):
            close()
        del close, previous
        import gc

        gc.collect()

    def _build_on_current_tier(self) -> None:
        """Build on the current tier, falling through the tiers on a provider fault.

        Construction is governed like execution: a capacity refusal holds the
        primary off for a while without counting an incident (the device is
        contended, not faulty); any other provider fault counts one incident
        on that tier; an input error and a failure on the CPU floor
        propagate. Called under the transition lock.
        """
        from daecore.inference import profile as execution_profile

        assert self._tiers is not None
        circuits = execution_profile.default_circuits()
        while True:
            lead = self._tiers[self._tier_index]
            try:
                self._build_session()
                return
            except Exception as exc:  # noqa: BLE001 - classified below
                kind = classify_fault(exc)
                if kind == INPUT or lead == CPU_PROVIDER:
                    raise
                reason = f'{type(exc).__name__}: {exc}'[:200]
                if isinstance(exc, AcceleratorError) and exc.code == 'gpu_request_deadline':
                    record_failure(exc)
                    raise
                if kind == CAPACITY or isinstance(exc, AcceleratorError) and exc.temporary:
                    self._hold_primary()
                else:
                    self._record_fault(circuits, lead, reason)
                self._drop_session()
                record_failure(exc)
                if not self._advance_tier(reason):
                    raise

    def _record_fault(self, circuits, lead: str, reason: str) -> None:
        from daecore._exclusive_lock import LockHeldError

        try:
            circuits.note_incident(self._role, lead, reason)
        except (OSError, LockHeldError) as exc:
            circuits.note_unavailable(self._role, lead, exc)
            self._hold_primary()

    def _provider_admission(self, circuits, lead: str):
        from daecore._exclusive_lock import LockHeldError
        from daecore.inference import profile as execution_profile

        try:
            return circuits.decide(self._role, lead)
        except (OSError, LockHeldError) as exc:
            reason = circuits.note_unavailable(self._role, lead, exc)
            self._hold_primary()
            return execution_profile.Decision(execution_profile.BLOCKED, 'unavailable', reason, -1)

    def _hold_primary(self) -> None:
        self._primary_hold_until = time.monotonic() + _CAPACITY_HOLD_SECONDS

    def _advance_tier(self, reason: str) -> bool:
        """Point at the next tier, announcing the fallthrough; False on the floor."""
        assert self._tiers is not None
        if self._tier_index + 1 >= len(self._tiers):
            return False
        previous = self._tiers[self._tier_index]
        self._tier_index += 1
        print(
            f'daecore: classifier {self._role.value} falls through '
            f'{previous} -> {self._tiers[self._tier_index]} ({reason})',
            file=sys.stderr,
        )
        return True

    def _rebuild_session(self) -> None:
        """Replace the session on the current tier; a rebuild that faults
        counts its fault and falls through. Called under the transition lock."""
        self._drop_session()
        self._build_on_current_tier()

    def _fall_through(self, reason: str) -> bool:
        """Move to the next tier and build there; False when the floor is
        already serving. Called under the transition lock."""
        if not self._advance_tier(reason):
            return False
        self._drop_session()
        self._build_on_current_tier()
        return True

    def _yield_for_capacity(self, reason: str) -> bool:
        """Finish on the next tier after a refusal geometry cannot shrink.

        Contention is not a provider fault: nothing is counted, the
        fallthrough is announced, and the primary is retried after a hold.
        Called under the transition lock.
        """
        self._hold_primary()
        return self._fall_through(reason)

    def _maybe_restore_primary(self) -> None:
        """Return to the primary tier when its circuit admits it and no
        capacity hold stands."""
        from daecore.inference import profile as execution_profile

        with self._tier_lock:
            if self._tiers is None or self._tier_index == 0 or self._session is None:
                return
            if time.monotonic() < self._primary_hold_until:
                return
            primary = self._tiers[0]
            decision = self._provider_admission(execution_profile.default_circuits(), primary)
            if decision.use == execution_profile.BLOCKED:
                return
            self._tier_index = 0
            self._drop_session()
            # A primary that cannot be rebuilt counts its fault and lands
            # back on the tier that was serving, or an earlier one.
            self._build_on_current_tier()

    def _run_direct(
        self, direct_probs, batch: list[str],
    ) -> tuple[list[list[float]], float]:
        """Run one batch under the provider-fault policy.

        Returns the posteriors and the wall time of the attempt that produced
        them. A capacity refusal or an input error propagates untouched (the
        planner owns capacity). A retryable provider fault is retried exactly
        once on a rebuilt session of the same tier; a second failure, or a
        fault the provider cannot recover from, counts one incident on that
        tier and the role falls through to the next tier (a campaign failure
        reopens the circuit). Whenever the session that will answer is not
        the one the batch was planned for — a rebuild that fell through,
        another thread's transition — the call is handed back to the planner
        as ``_SessionReplaced`` so the rows are re-planned for the tier now
        serving instead of run as an accelerator-sized batch on the floor.
        CPU is the floor: its faults propagate.
        """
        from daecore.inference import profile as execution_profile

        circuits = execution_profile.default_circuits()
        retried = False
        while True:
            with self._tier_lock:
                lead = self._lead_provider or CPU_PROVIDER
                admission = None if lead == CPU_PROVIDER else self._provider_admission(circuits, lead)
                if admission is not None and admission.use == execution_profile.BLOCKED:
                    if not self._fall_through(admission.reason):
                        raise RuntimeError(f'classifier provider circuit is blocked: {admission.reason}')
                    raise _SessionReplaced
                started = time.perf_counter()
                try:
                    result = direct_probs(batch)
                except Exception as exc:  # noqa: BLE001 - classified below
                    kind = classify_fault(exc)
                    if isinstance(exc, AcceleratorError) and exc.code == 'gpu_request_deadline':
                        record_failure(exc)
                        raise
                    if isinstance(exc, AcceleratorError) and exc.preflight_refusal:
                        raise  # the planner owns a conservative retry, not a tier change
                    if isinstance(exc, AcceleratorError) and exc.temporary and kind != CAPACITY:
                        record_failure(exc)
                        if not self._yield_for_capacity(str(exc)):
                            raise
                        raise _SessionReplaced from exc
                    if kind in (CAPACITY, INPUT) or lead == CPU_PROVIDER:
                        raise
                    reason = f'{type(exc).__name__}: {exc}'[:200]
                    if kind == RETRYABLE and not retried:
                        tier_before = self._tier_index
                        self._rebuild_session()
                        if self._tier_index != tier_before:
                            # The rebuild fell through: the new tier plans
                            # its own rows.
                            raise _SessionReplaced from exc
                        retried = True
                        continue
                    self._record_fault(circuits, lead, reason)
                    if not self._fall_through(reason):
                        raise
                    raise _SessionReplaced from exc
                elapsed = getattr(self._session, 'last_run_seconds', None)
                seconds = elapsed if isinstance(elapsed, float) else time.perf_counter() - started
                from daecore._exclusive_lock import LockHeldError

                try:
                    if admission is not None and admission.use == execution_profile.USE_CAMPAIGN:
                        circuits.note_campaign_batch(self._role, lead, admission=admission, passed=True)
                    elif admission is not None and self._tier_index == 0:
                        circuits.note_recovery(self._role, lead, admission=admission)
                except (OSError, LockHeldError) as exc:
                    reason = circuits.note_unavailable(self._role, lead, exc)
                    self._hold_primary()
                    if not self._fall_through(reason):
                        raise
                    raise _SessionReplaced from exc
                return result, seconds

    def _token_lengths(self, texts: list[str]) -> list[int]:
        """True token count of each row as the serving tokenizer will see it."""
        assert self._length_tok is not None
        prefix = self._prompt_prefix or ''
        lengths: list[int] = []
        # Chunked so a long restamp never materialises every encoding at once.
        for start in range(0, len(texts), 512):
            chunk = [f'{prefix}{text}' for text in texts[start:start + 512]]
            lengths.extend(
                len(encoding.ids)
                for encoding in self._length_tok.encode_batch(chunk)
            )
        return lengths

    def _admission(self):
        # Cold construction is a dependency wait; a resident session's lock
        # can be held by a running batch and spends GPU availability instead.
        # The realized lead owns that policy, never an unfiltered requested chain.
        return request_lock(self._tier_lock, provider=self._lead_provider or 'GPU',
                            availability_wait=self._session is not None)

    def _classify_planned(
        self,
        texts: list[str],
        direct_probs,
        posteriors: list[dict[str, float]],
        on_progress,
    ) -> None:
        """Run ``texts`` through the session in batches planned for it.

        Under an accelerated session rows are grouped longest first so each
        batch's padded length is set by its first row, and each group is as
        many rows as the live device budget allows at that length; a session
        without a device budget takes its realization's fixed rows, one on
        CPU. A refused allocation halves that
        length's ceiling and re-plans everything still pending; a batch that
        ran like paged overflow halves the ceiling for everything still
        pending; a single row the device refuses finishes the call on the
        next tier. Whenever the session is replaced mid-call — a rebuild that
        fell through, another thread's transition — the pending rows, the
        faulted batch's included, are re-planned against the session now
        serving.
        """
        lengths: list[int] | None = None
        pending: set[int] = set(range(len(texts)))
        queue: list[list[int]] = []
        planned_generation: int | None = None
        done = 0
        retry_limit: int | None = None

        def plan(geometry: SessionGeometry | None, fixed_rows: int | None) -> list[list[int]]:
            nonlocal lengths
            if geometry is None:
                rows = fixed_rows if fixed_rows is not None else BATCH_SIZE
                order = sorted(
                    sorted(pending), key=lambda index: len(texts[index]), reverse=True,
                )
                return [order[start:start + rows] for start in range(0, len(order), rows)]
            if lengths is None:
                lengths = self._token_lengths(texts)
            indexes = sorted(pending)
            groups = plan_batches(
                [lengths[index] for index in indexes],
                rows_for=lambda tokens: min(geometry.rows_for(tokens), retry_limit or geometry.geometry.max_rows),
            )
            return [[indexes[position] for position in group] for group in groups]

        while pending:
            with self._admission():
                if self._session is None:
                    self._load()
                generation = self._session_generation
                geometry = self._geometry
                fixed_rows = self._fixed_rows
                budget_changed = geometry is not None and geometry.observe_budget(
                    self._session.device_memory(),
                )
                if generation != planned_generation or budget_changed:
                    planned_generation = generation
                    queue = plan(geometry, fixed_rows)
                idxs = queue.pop(0)
                padded = (
                    padded_length(max(lengths[index] for index in idxs))
                    if geometry is not None and lengths is not None
                    else None
                )
                try:
                    with inference_batch(final=len(idxs) == len(pending)):
                        probabilities, seconds = self._run_direct(
                            direct_probs, [texts[index] for index in idxs],
                        )
                except _SessionReplaced:
                    continue
                except Exception as exc:  # noqa: BLE001 - only an allocation refusal is re-planned
                    if geometry is None or padded is None:
                        raise
                    if self._session_generation != generation:
                        if is_capacity_refusal(exc) or (
                            isinstance(exc, AcceleratorError) and exc.preflight_refusal
                        ):
                            continue
                        raise
                    retry_rows = geometry.retry_rows(exc, len(idxs), padded)
                    if retry_rows is None:
                        if not is_capacity_refusal(exc):
                            raise
                        record_failure(exc)
                        if not self._yield_for_capacity(
                            f'{type(exc).__name__}: {exc}'[:200],
                        ):
                            raise
                        continue
                    if isinstance(exc, AcceleratorError) and exc.preflight_refusal:
                        retry_limit = min(retry_limit or geometry.geometry.max_rows, retry_rows)
                    queue = plan(geometry, fixed_rows)
                    continue
                for offset, row in enumerate(probabilities):
                    posteriors[idxs[offset]] = dict(zip(FACETS, row, strict=True))
                pending.difference_update(idxs)
                done += 1
                if geometry is not None and padded is not None:
                    if queue and geometry.ran_like_overflow(len(idxs), padded, seconds):
                        geometry.note_overflow(len(idxs), padded)
                        queue = plan(geometry, fixed_rows)
            if on_progress is not None:
                on_progress(done, done + len(queue))

    def classify_batch(
        self, texts: list[str], *, on_progress=None,
    ) -> list[FacetStamps]:
        """Classify texts through the artifact's bound architecture.

        ``on_progress(done, total)``, when supplied, is invoked after every
        forward pass. NLI counts ``facet x batch`` passes; direct multi-label
        counts one pass per text batch.
        """
        with self._admission():
            already_loaded = self._session is not None or self._model is not None
            self._load()
            if already_loaded and self._architecture in {
                ARCHITECTURE_DIRECT_MULTILABEL, ARCHITECTURE_GLICLASS_SINGLE_PASS,
            }:
                # A first construction that just fell through finishes on
                # that tier; restoration belongs to a subsequent call.
                self._maybe_restore_primary()
        if self._architecture in {
            ARCHITECTURE_DIRECT_MULTILABEL,
            ARCHITECTURE_GLICLASS_SINGLE_PASS,
        }:
            if self._architecture == ARCHITECTURE_GLICLASS_SINGLE_PASS:
                direct_probs = self._gliclass_probs_onnx
            else:
                direct_probs = (
                    self._direct_probs_onnx if self._backend == 'onnx'
                    else self._direct_probs_torch
                )
            normalized = [(text or '') for text in texts]
            posteriors: list[dict[str, float]] = [{} for _ in texts]
            self._classify_planned(
                normalized, direct_probs, posteriors, on_progress,
            )
            version = self.version
            return [
                stamps_from_posteriors(
                    posterior,
                    tau=self.tau,
                    classifier_version=version,
                    tau_version=self.tau_version,
                )
                for posterior in posteriors
            ]
        if self._architecture != ARCHITECTURE_NLI_PAIR:
            raise ValueError(
                f'unsupported classifier architecture {self._architecture!r}'
            )

        entail_probs = (
            self._entail_probs_onnx if self._backend == 'onnx'
            else self._entail_probs_torch
        )

        premises = [(t or '')[:PREMISE_CHARS] for t in texts]
        posteriors: list[dict[str, float]] = [{} for _ in texts]
        # Length-sorted batching: padding is longest-in-batch, so grouping
        # like lengths cuts wasted pad compute (the forward pass is the whole
        # cost). Posteriors scatter back by original index — output order and
        # batch COUNT are unchanged (same progress-unit total) — and each
        # pair's logits are batch-independent (padding is attention-masked),
        # so the pinned tau calibration is untouched.
        order = sorted(
            range(len(premises)), key=lambda i: len(premises[i]), reverse=True,
        )
        n_batches = (len(premises) + BATCH_SIZE - 1) // BATCH_SIZE
        total_units = len(FACETS) * n_batches
        done_units = 0
        for facet in FACETS:
            hypothesis = FACET_HYPOTHESES[facet]
            for start in range(0, len(order), BATCH_SIZE):
                idxs = order[start:start + BATCH_SIZE]
                batch = [premises[i] for i in idxs]
                with inference_batch(final=done_units + 1 == total_units):
                    for offset, p in enumerate(entail_probs(batch, hypothesis)):
                        posteriors[idxs[offset]][facet] = float(p)
                done_units += 1
                if on_progress is not None:
                    on_progress(done_units, total_units)
        version = self.version
        return [
            stamps_from_posteriors(
                p, tau=self.tau,
                classifier_version=version, tau_version=self.tau_version,
            )
            for p in posteriors
        ]


def _resolve_model_dir() -> Path | None:
    """Resolve the classifier model directory WITHOUT any network download.

    The managed bundle is the only production source. When it is absent,
    callers degrade to deterministic/observation stamping.

    This stays cheap + offline-safe: it never calls `_ensure_classifier_staged`
    (which would download). Staging happens in `daecore models prepare` (and
    the install/update/daemon paths that share it); resolution happens here."""
    if classifier_bundle_ready():
        return _classifier_bundle_dir()
    return None


def available() -> bool:
    """True when the managed ONNX bundle and its dependencies resolve."""
    model_dir = _resolve_model_dir()
    if model_dir is None:
        return False
    try:
        contract = _resolve_artifact_architecture(model_dir)
    except ValueError:
        return False
    if contract is None:
        return False
    try:
        import onnxruntime  # noqa: F401
        import tokenizers  # noqa: F401
    except ImportError:
        return False
    return _detect_backend(model_dir) == 'onnx'


def resolved_model_identity() -> str | None:
    """Display identity of the release bundle that would load, if available.

    Reporting surfaces use this owner rather than reconstructing the stamp
    identity from filenames. Cheap and offline, like ``available()``: never
    downloads.
    """
    if not available():
        return None
    model_dir = _resolve_model_dir()
    if model_dir is None:  # pragma: no cover - available() already gated this
        return None
    # Report the version the staged classifier actually stamps. The declared
    # classifier_version applies only when classifier-metadata.json ships in
    # the bundle; otherwise loading falls through to <tag>@<weights-hash>,
    # where the tag is the stable bundle name — never the revision-addressed
    # directory name (see `_CLASSIFIER_BUNDLE_TAG`).
    if CLASSIFIER_BUNDLE.classifier_version and any(
        item.local_path == ARTIFACT_METADATA_FILENAME
        for item in CLASSIFIER_BUNDLE.artifacts
    ):
        version = CLASSIFIER_BUNDLE.classifier_version
    else:
        digest = next(
            (
                item.local_sha256 for item in CLASSIFIER_BUNDLE.artifacts
                if item.local_path == CLASSIFIER_BUNDLE.onnx_file
            ),
            None,
        )
        version = f'{_CLASSIFIER_BUNDLE_TAG}@{digest[:8]}' if digest else None
    return (
        f'{CLASSIFIER_BUNDLE.bundle_id} ({version})'
        if version else str(CLASSIFIER_BUNDLE.bundle_id)
    )


_resident_classifiers: dict[ModelRole, tuple[object, FacetClassifier]] = {}
_resident_classifier_lock = threading.Lock()


def _load_resident(providers, role):
    """Keep at most one resident view per role; builds use independent instances."""
    from daecore.inference.providers import (
        classifier_providers,
        provider_entries,
        resident_intra_op_threads,
    )

    with _resident_classifier_lock:
        model_dir = _resolve_model_dir()
        if model_dir is None:
            return None
        chain = providers or classifier_providers(role)
        key = (model_dir.resolve(), provider_entries(chain), resident_intra_op_threads(), providers is None)
        previous = _resident_classifiers.get(role)
        if previous is not None and previous[0] == key:
            return previous[1]
        classifier = load_default(providers=providers, role=role)
        if classifier is None:
            return None
        for _key, peer in _resident_classifiers.values():
            if peer.model_dir.resolve() == model_dir.resolve():
                # A common transition lock protects each planned batch and
                # invalidates every view before a shared session is closed.
                # Placement, circuits and batch geometry remain role-owned.
                with peer._tier_lock:
                    classifier._tier_lock = peer._tier_lock
                    classifier._session_peers = peer._session_peers
                    classifier._session_peers.add(classifier)
                break
        _resident_classifiers[role] = (key, classifier)
        return classifier


def load_default(
    providers: list[str] | None = None,
    *,
    role: ModelRole = ModelRole.BULK_CLASSIFICATION,
    resident: bool = False,
) -> FacetClassifier | None:
    """The resolved classifier, or None when its managed bundle or dependencies
    are unavailable. Callers treat None as
    'stamp deterministically only' — the degraded mode is the pre-classifier
    behavior, never an error. Resolution is offline: staging the bundle is a
    preparation-time concern, never paid on the load path.

    `providers` pins the ONNX execution providers; None uses the placement of
    `role` (bulk classification unless the caller serves the asynchronous
    write role, see `memory.write_classifier.get_write_classifier`). The role also selects
    the incident circuits and fallback tiers the instance answers to.

    Resident callers reuse a role's prepared classifier and share compatible
    native sessions. Build callers keep an independent release boundary."""
    if resident:
        return _load_resident(providers, role)
    if not available():
        return None
    model_dir = _resolve_model_dir()
    if model_dir is None:  # pragma: no cover - available() already gated this
        return None
    from daecore.inference.model.cache import record_runtime_bundle

    record_runtime_bundle(CLASSIFIER_BUNDLE.managed_bundle())
    return FacetClassifier(
        str(model_dir), providers=providers, version_tag=_CLASSIFIER_BUNDLE_TAG,
        role=role, realizations=CLASSIFIER_BUNDLE.realizations,
    )


__all__ = [
    'ARCHITECTURE_DIRECT_MULTILABEL', 'ARCHITECTURE_GLICLASS_SINGLE_PASS',
    'ARCHITECTURE_NLI_PAIR',
    'ARTIFACT_METADATA_FILENAME', 'ARTIFACT_METADATA_SCHEMA_VERSION',
    'BATCH_SIZE', 'CLASSIFIER_BUNDLE', 'ClassifierBundleSpec',
    'FacetClassifier', 'FACETS', 'FACET_HYPOTHESES',
    'GLICLASS_LABEL_PROMPTS', 'GLICLASS_MAX_LEN',
    'GLICLASS_METADATA_SCHEMA_VERSION', 'FacetStamps', 'MAX_LEN',
    'PREMISE_CHARS',
    'TAU_CONTRACT', 'TAU_RECALL_LEANING',
    'TAU_VERSION_CONTRACT', 'TAU_VERSION_RECALL_LEANING',
    '_validate_onnx_session_geometry', 'available', 'load_default',
    'resolved_model_identity', 'stamps_from_posteriors',
]
