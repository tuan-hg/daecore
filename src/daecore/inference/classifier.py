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

Resolution is layered. The fine-tuned bundle ships from a PUBLIC Hugging Face
repo and is staged on first `warm` exactly like the reranker bundle
(`_stage_classifier_bundle`, mirroring `lora_reranker._stage_rerank_bundle`).
`load_default()` then RESOLVES — never downloads — the model directory in
precedence order: an explicit `DAECORE_CLASSIFIER_DIR` env
override wins; else the staged bundle directory when it passes
`_classifier_staged_ok`; else None. When nothing resolves, or the matching
engine's dependencies fail to import, `load_default()` returns None and callers
degrade to deterministic stamping — fail-soft, never fail-broken. So a fresh
install with the bundle staged serves a working classifier with no env var set,
and a machine that never ran `warm` simply stays in the pre-classifier
deterministic mode.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from daecore import envconf
from daecore.inference._locked_session import LockedSession
from daecore.memory.coordinates import CLASSIFIER_FACETS

# The asserted facets (single taxonomy source: memory/coordinates.py), in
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
# Swept on 8GB DirectML at near-max premises (seq<=320): 48 and 64 plateau at
# ~63 ms/chunk steady-state, 32/96 no better — no spill cliff in range, unlike
# the embedder's window-scaled cap.
BATCH_SIZE = 48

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

# Pinned thresholds, frozen with the promoted artifact. Two operating points:
# the recall-leaning table (write path — stamps lean toward recall; precision
# is recovered read-side by ranking) and the contract table (the per-facet
# precision-contract tiers). Calibrated against classifier mb5-v0-interim.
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


# === Bundle staging (stage-on-first-warm from a PUBLIC HF repo) ===
#
# The fine-tuned classifier ships from a public Hugging Face repo and is staged
# on first `warm` exactly like the off-the-shelf reranker bundle
# (`lora_reranker._stage_rerank_bundle`). The wheel stays small; the binary is
# pulled on demand, pinned to an immutable commit, and checksum-verified before
# the directory is trusted. `load_default()` only RESOLVES an already-staged
# bundle — it never downloads — so the cheap/offline guarantee holds.


@dataclass(frozen=True)
class ClassifierBundleSpec:
    """What to download to stand up the classifier bundle on
    first use. The ONNX engine hardcodes `model.onnx`; the bundle's
    `tokenizer.json` is self-contained (no `special_tokens_map.json`)."""

    bundle_id: str
    hf_repo: str
    revision: str          # immutable HF commit pin — never stage from a mutable `main`
    onnx_file: str         # name within the HF repo; copied flat to model.onnx
    files: tuple[tuple[str, str], ...] = field(default_factory=tuple)  # (name, sha256)
    classifier_version: str = ''


# The single bundle daecore stages for the classifier. Pins are
# immutable: the revision is a commit SHA (not `main`), and every file carries
# its expected sha256 so a corrupt copy is never trusted.
CLASSIFIER_BUNDLE = ClassifierBundleSpec(
    bundle_id='daecore/classifier',
    # Temporary publication source for the live interim artifact. The
    # promotion transaction will replace this repo, revision, and file set
    # together after the qualified successor is published.
    hf_repo='Daecore/comprehension-classifier',
    revision='6c2719f35780924b365594b9a7055074359639c6',
    onnx_file='model.onnx',
    files=(
        ('model.onnx', '4ee59d0132cf9a361581c371e627759b7348fb36f1724f7315275f54938ff582'),
        ('tokenizer.json', '6c8aaa9a542084f2457eab775d4eeb51f92a70c0fd9de28d5edb0ddec3c08d30'),
        ('config.json', 'c11dd530208f9e9c0e6b69f128fc748271659aa052076c0829ee9044a967a4d6'),
        ('tokenizer_config.json', '94945a9b4fd4889a497ddf7b56e16b3dd48ea6a176b60c0c39fbcdcaa693040f'),
    ),
    classifier_version='mb5-v0-interim',
)

_CLASSIFIER_STAGE_SENTINEL = '.staged-ok'
# Dedicated lock so a warmup thread and a first-classify thread racing the same
# cold bundle can't write the dir concurrently. Never the daemon's locks.
_CLASSIFIER_STAGE_LOCK = threading.Lock()


def _sha256(path: Path) -> str:
    """SHA-256 of a file, streamed in 1 MiB blocks. Mirrors the reranker's
    `lora_reranker._sha256` so the two staging paths verify identically."""
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _source_tree_models_dir() -> Path:
    """`<repo>/models` for a source checkout, else `~/.daecore/models`.

    Mirrors `lora_reranker._source_tree_models_dir`; replicated rather than
    imported so the classifier staging path stays self-contained and does not
    pull the reranker module's (heavier) import graph on a cheap availability
    check."""
    from daecore.paths import models_home
    if envconf.get('DAECORE_MODELS_HOME'):
        return models_home()
    for parent in Path(__file__).resolve().parents:
        if (parent / 'pyproject.toml').is_file() and (parent / 'src' / 'daecore').is_dir():
            return parent / 'models'
    return models_home()


def _classifier_bundle_dir() -> Path:
    """Staged-bundle directory: `<models>/classifier`."""
    return _source_tree_models_dir() / 'classifier'


def _stage_scratch_cache(dest: Path) -> Path:
    """Per-bundle Hugging Face cache used ONLY while staging.

    Downloading through the global hub cache left every artifact on disk twice
    — once as a cache blob, once as the flat staged copy — for no later
    benefit, since the bundle is always loaded from the flat layout. A
    dedicated cache confines the intermediate copy so it can be dropped once
    the bundle is verified. A SIBLING of the bundle dir, never a child, so a
    scratch left by an interrupted stage cannot sit inside the directory the
    classifier loads from. PER-PROCESS (pid-suffixed): the staging locks are
    in-process only, so a fixed shared path let two concurrent stagers rmtree
    the cache out from under each other's in-flight transfer. Mirrors
    `lora_reranker._stage_scratch_cache`."""
    return dest.with_name(f'{dest.name}.hf-cache.{os.getpid()}')


# A scratch untouched this long is abandoned, not in-flight: no download
# takes a day, and resume only ever needs a scratch briefly.
_SCRATCH_STALE_SECONDS = 86_400.0


def _sweep_stale_scratches(dest: Path) -> None:
    """Remove sibling scratches abandoned by processes that never finished.

    Only STALE ones: a fresh sibling may be another process's in-flight
    download, and deleting it out from under that transfer is exactly the
    cross-process race the pid-scoped scratch exists to prevent. Best-effort
    throughout. Mirrors `lora_reranker._sweep_stale_scratches`."""
    try:
        cutoff = time.time() - _SCRATCH_STALE_SECONDS
        for sibling in dest.parent.glob(dest.name + '.hf-cache*'):
            try:
                if sibling.stat().st_mtime < cutoff:
                    shutil.rmtree(sibling, ignore_errors=True)
            except OSError:
                continue
    except OSError:
        pass


def _drop_stage_scratch_cache(dest: Path) -> None:
    """Remove THIS process's staging cache once the flat bundle stands alone.

    Called after the sentinel (never before): while staging can still fail, the
    partial cache is what lets Hugging Face resume rather than restart the
    transfer. Also swept on the already-staged fast path so a scratch stranded
    by an earlier interrupted run does not outlive the bundle it was building.
    Only the pid-scoped scratch is dropped eagerly; siblings from other
    processes are swept once stale. Best-effort — a still-open file handle
    costs disk, never correctness."""
    scratch = _stage_scratch_cache(dest)
    if scratch.exists():
        shutil.rmtree(scratch, ignore_errors=True)
    _sweep_stale_scratches(dest)


def _classifier_staged_ok(dest: Path, spec: ClassifierBundleSpec) -> bool:
    """True only when `dest` holds a COMPLETE bundle at the spec's pinned
    revision. The sentinel (written LAST) records the staged commit; a sentinel
    from a different — or revision-less — stage is rejected so the bundle
    re-stages. The file set is then re-checked so a snapshot that wrote the
    sentinel but dropped a file is never trusted forever."""
    sentinel = dest / _CLASSIFIER_STAGE_SENTINEL
    if not sentinel.is_file():
        return False
    if sentinel.read_text(encoding='utf-8').strip() != spec.revision:
        return False
    return all((dest / name).is_file() for name, _sha in spec.files)


def _quiet_hub_noise() -> None:
    """Silence huggingface_hub telemetry + symlink chatter during staging.
    `setdefault` keeps any explicit operator override; nothing reads either
    variable as intent, so both are safe to leave set for the process.

    Progress bars are NOT handled here: their variable doubles as an operator
    opt-out that `model_registry._quiet_hf_download` honours process-wide, so
    suppressing them is scoped to the download itself via
    `model_registry.quiet_hub_progress`."""
    import os
    os.environ.setdefault('HF_HUB_DISABLE_TELEMETRY', '1')
    os.environ.setdefault('HF_HUB_DISABLE_SYMLINKS_WARNING', '1')


def _stage_classifier_bundle(spec: ClassifierBundleSpec, dest: Path) -> Path:
    """Download the spec's ONNX + tokenizer/config into `dest` (flat layout),
    pinned to spec.revision (an immutable commit). The repo is PUBLIC, so the
    anonymous `hf_hub_download` works with no token logic; it verifies each blob
    against that revision on download. The copy is then re-hashed against the
    spec's recorded sha256 BEFORE the bundle is marked ready, so a corrupt copy
    is never trusted. Idempotent + concurrency-safe (sentinel + dedicated lock),
    mirroring `lora_reranker._stage_rerank_bundle`.

    The hub download lands in a per-bundle scratch cache instead of the global
    one, so exactly ONE persistent copy of each artifact survives staging (see
    `_stage_scratch_cache`)."""
    if _classifier_staged_ok(dest, spec):
        _drop_stage_scratch_cache(dest)
        return dest
    with _CLASSIFIER_STAGE_LOCK:
        if _classifier_staged_ok(dest, spec):  # double-checked under the lock
            _drop_stage_scratch_cache(dest)
            return dest
        if not spec.revision:
            raise RuntimeError(
                f'classifier bundle {spec.bundle_id} has no pinned revision; '
                'refusing to stage from a mutable ref'
            )
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as e:  # pragma: no cover - hf_hub is a fastembed dep
            raise RuntimeError(
                'huggingface_hub is required to stage the classifier bundle'
            ) from e
        from daecore.inference.model_registry import quiet_hub_progress
        _quiet_hub_noise()
        expected = {name: sha for name, sha in spec.files}
        dest.mkdir(parents=True, exist_ok=True)
        scratch = _stage_scratch_cache(dest)
        scratch.mkdir(parents=True, exist_ok=True)
        # Scoped to this download: suppression that outlived it would read as an
        # operator opting out of progress and silence a later embedder stage.
        with quiet_hub_progress():
            for name, want_sha in spec.files:
                repo_file = spec.onnx_file if name == 'model.onnx' else name
                src = hf_hub_download(
                    spec.hf_repo, repo_file, revision=spec.revision,
                    cache_dir=str(scratch),
                )
                out = dest / name
                shutil.copy2(src, out)
                got_sha = _sha256(out)
                if got_sha != want_sha:
                    # Drop the corrupt copy so a retry re-downloads cleanly, and
                    # never write the sentinel — a mismatched file must not cache.
                    out.unlink(missing_ok=True)
                    raise RuntimeError(
                        f'staging classifier {spec.bundle_id}: checksum mismatch on '
                        f'{name} (got {got_sha[:12]}, want {want_sha[:12]}); '
                        'refusing to mark the bundle ready'
                    )
        # Confirm the FULL set landed before writing the sentinel — an unguarded
        # sentinel on a partial download caches an unusable bundle.
        missing = [name for name in expected if not (dest / name).is_file()]
        if missing:
            raise RuntimeError(
                f'staging classifier {spec.bundle_id} is incomplete — missing '
                f'{missing}; refusing to mark the bundle ready'
            )
        (dest / _CLASSIFIER_STAGE_SENTINEL).write_text(spec.revision, encoding='utf-8')
        # Sentinel written, so every artifact is present and checksum-verified:
        # the scratch cache is now pure duplication. Dropping it only here
        # keeps download resume available for every attempt that failed.
        _drop_stage_scratch_cache(dest)
    return dest


def _ensure_classifier_staged(dest: Path | None = None) -> Path:
    """Stage the classifier bundle on first use; return the staged dir.

    `dest` defaults to `_classifier_bundle_dir()`. On a staging failure
    (network / checksum) the sentinel is NOT written, so a later call re-stages
    — and `_classifier_staged_ok` keeps reporting unstaged in the meantime."""
    target = Path(dest) if dest is not None else _classifier_bundle_dir()
    return _stage_classifier_bundle(CLASSIFIER_BUNDLE, target)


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
    ) -> None:
        if backend not in (None, 'onnx', 'torch'):
            raise ValueError(f'unknown backend {backend!r}')
        self.model_dir = Path(model_dir)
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
        # Explicit ONNX execution providers, or None for the bulk (GPU-first)
        # default. The shared write-path classifier pins CPU: DirectML sessions
        # are thread-affine + device-serialized, so a singleton constructed on
        # one thread (the daemon warmup) and run on another (the WAL drainer /
        # a test main thread) crashes the GPU (0xc0000374). CPU has neither
        # constraint, and the write path is async so its latency is invisible.
        self._providers = providers
        self._model = None
        self._tokenizer = None
        self._session = None
        self._tok = None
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
            tag = self.model_dir.name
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
        self._session = None
        self._model = None
        self._tokenizer = None
        self._tok = None
        import gc

        gc.collect()

    def _load_onnx(self) -> None:
        import onnxruntime as ort
        from tokenizers import Tokenizer

        from daecore.inference.providers import (
            _embedder_providers,
            resident_session_options,
        )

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
        # and DirectML JIT-compiles kernels per shape. Snapping bounds the
        # shape count at MAX_LEN/32 while short batches stay cheap. Padding is
        # attention-masked, so logits — and the pinned tau tables — are
        # unchanged.
        tok.enable_padding(
            pad_id=int(config.get('pad_token_id') or 0), pad_token=pad_token,
            pad_to_multiple_of=32,
        )
        self._tok = tok
        # Explicit `providers` (the write path pins CPU) wins; otherwise the
        # bulk default (DML > CUDA > CPU, DAECORE_USE_GPU override) — corpus
        # ingest batches like the embedder, constructed+run on the same build
        # thread (no cross-thread DML hazard). LockedSession serializes run()
        # for non-concurrency-safe EPs.
        # The log floor stays at ERROR: the previous DeBERTa-v3 bundle emitted
        # ~70 benign constant-folding WARNINGs per session build, and quieting
        # remains harmless for any bundle. Scoped to this session only; the
        # global default logger is left untouched.
        # resident_session_options: this session lives for the daemon's whole
        # life (write-classifier singleton, ingest classifier) — capped thread
        # pools + spinning disabled, or an idle daemon's native pool can hold
        # whole cores (see providers.resident_session_options).
        so = resident_session_options(log_severity_level=3)
        session = ort.InferenceSession(
            str(self.model_dir / 'model.onnx'),
            sess_options=so,
            providers=self._providers or _embedder_providers(),
        )
        if self._architecture in {
            ARCHITECTURE_DIRECT_MULTILABEL,
            ARCHITECTURE_GLICLASS_SINGLE_PASS,
        }:
            _validate_onnx_session_geometry(session)
        self._session = LockedSession(session)

    def _load_torch(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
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

        with torch.no_grad():
            enc = self._tokenizer(
                premises,
                [hypothesis] * len(premises),
                truncation='only_first',
                max_length=MAX_LEN,
                padding=True,
                return_tensors='pt',
            ).to(self._device)
            probs = torch.softmax(
                self._model(**enc).logits.float(), -1
            )[:, self._entail_idx].cpu().numpy()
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

        with torch.no_grad():
            enc = self._tokenizer(
                texts,
                truncation=True,
                max_length=MAX_LEN,
                padding=True,
                return_tensors='pt',
            ).to(self._device)
            logits = self._model(**enc).logits.float().cpu().numpy()
        return _direct_posteriors_from_logits(
            logits,
            batch_size=len(texts),
        )

    def classify(self, text: str) -> FacetStamps:
        return self.classify_batch([text])[0]

    def classify_batch(
        self, texts: list[str], *, on_progress=None,
    ) -> list[FacetStamps]:
        """Classify texts through the artifact's bound architecture.

        ``on_progress(done, total)``, when supplied, is invoked after every
        forward pass. NLI counts ``facet x batch`` passes; direct multi-label
        counts one pass per text batch.
        """
        self._load()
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
            order = sorted(
                range(len(normalized)),
                key=lambda index: len(normalized[index]),
                reverse=True,
            )
            n_batches = (len(normalized) + BATCH_SIZE - 1) // BATCH_SIZE
            done_units = 0
            for start in range(0, len(order), BATCH_SIZE):
                idxs = order[start:start + BATCH_SIZE]
                batch = [normalized[index] for index in idxs]
                probabilities = direct_probs(batch)
                for offset, row in enumerate(probabilities):
                    posteriors[idxs[offset]] = dict(
                        zip(FACETS, row, strict=True),
                    )
                done_units += 1
                if on_progress is not None:
                    on_progress(done_units, n_batches)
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

    Precedence:
      1. `DAECORE_CLASSIFIER_DIR` env override (must be an
         existing directory) — wins, preserving the bring-your-own-bundle
         contract.
      2. the staged bundle dir, but only when `_classifier_staged_ok` — a fresh
         install that ran `warm` lands here with no env var set.
      3. None — degrade to deterministic/observation stamping (unchanged).

    This stays cheap + offline-safe: it never calls `_ensure_classifier_staged`
    (which would download). Staging happens in `warm`, resolution happens here."""
    override = envconf.get('DAECORE_CLASSIFIER_DIR')
    if override:
        path = Path(str(override))
        return path if path.is_dir() else None
    staged = _classifier_bundle_dir()
    if _classifier_staged_ok(staged, CLASSIFIER_BUNDLE):
        return staged
    return None


def available() -> bool:
    """True when a model directory RESOLVES (env override or staged bundle) and
    the matching engine's dependencies import. The ONNX bundle needs only
    onnxruntime + tokenizers (present with the base install); unexported
    checkpoints need torch + transformers. Cheap enough for doctor/status paths
    — never downloads."""
    model_dir = _resolve_model_dir()
    if model_dir is None:
        return False
    try:
        contract = _resolve_artifact_architecture(model_dir)
    except ValueError:
        return False
    if contract is None:
        return False
    if _detect_backend(model_dir) == 'onnx':
        try:
            import onnxruntime  # noqa: F401
            import tokenizers  # noqa: F401
        except ImportError:
            return False
        return True
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


def resolved_model_identity() -> str | None:
    """Display identity of the bundle that WOULD load, or None if none would.

    Reporting surfaces (`reports stats`, doctor) need to name the classifier the
    way they name the embedder and reranker. They must not re-derive the
    override-vs-staged precedence from the environment: this module owns that
    rule, and a caller that reimplements it would keep agreeing only by
    coincidence — a later change here (say, an invalid override falling back to
    the staged bundle) would leave the operator reading a model that is not the
    one loading.

    A bring-your-own bundle has no published id, so its directory IS its
    identity. Cheap and offline, like `available()`: never downloads.
    """
    if not available():
        return None
    model_dir = _resolve_model_dir()
    if model_dir is None:  # pragma: no cover - available() already gated this
        return None
    if model_dir != _classifier_bundle_dir():
        return f'{model_dir} (custom bundle)'
    # Report the version the staged classifier actually stamps. The declared
    # classifier_version applies only when classifier-metadata.json ships in
    # the bundle; otherwise loading falls through to <dir>@<weights-hash>.
    if CLASSIFIER_BUNDLE.classifier_version and any(
        name == ARTIFACT_METADATA_FILENAME for name, _digest in CLASSIFIER_BUNDLE.files
    ):
        version = CLASSIFIER_BUNDLE.classifier_version
    else:
        digest = next(
            (
                digest for name, digest in CLASSIFIER_BUNDLE.files
                if name == CLASSIFIER_BUNDLE.onnx_file
            ),
            None,
        )
        version = f'{model_dir.name}@{digest[:8]}' if digest else None
    return (
        f'{CLASSIFIER_BUNDLE.bundle_id} ({version})'
        if version else str(CLASSIFIER_BUNDLE.bundle_id)
    )


def load_default(
    providers: list[str] | None = None,
) -> FacetClassifier | None:
    """The resolved classifier, or None when unavailable (no env override AND no
    staged bundle, or missing inference dependencies). Callers treat None as
    'stamp deterministically only' — the degraded mode is the pre-classifier
    behavior, never an error. Resolution is offline: staging the bundle is a
    `warm`-time concern, never paid on the load path.

    `providers` pins the ONNX execution providers; None keeps the bulk
    (GPU-first) default. The async write path passes CPU (see
    `engine._get_write_classifier`); batched corpus ingest keeps the default."""
    if not available():
        return None
    model_dir = _resolve_model_dir()
    if model_dir is None:  # pragma: no cover - available() already gated this
        return None
    return FacetClassifier(str(model_dir), providers=providers)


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
