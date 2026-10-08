"""Classifier artifact declarations, validation and managed-bundle delivery.

The disk contract binds architecture, output order, preprocessing, calibration and
exact serving bytes. This owner loads no inference engine; the classifier role
owns sessions and execution after validation.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from daecore.classifier_facets import CLASSIFIER_FACETS as FACETS
from daecore.file_hash import sha256_file
from daecore.inference.batch_geometry import RealizationGeometry
from daecore.inference.model.assets import (
    ArtifactFile,
    ManagedBundle,
    bundle_ready,
    stage_managed_bundle,
)

MAX_LEN = 320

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
class ArtifactContract:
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


def resolve_entailment_index(label2id: dict) -> int:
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


def legacy_architecture_from_config(config: dict) -> str:
    """Resolve a metadata-free artifact only when it proves the legacy shape."""
    try:
        resolve_entailment_index(config.get('label2id'))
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


def validate_gliclass_config(config: dict) -> None:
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
        if sha256_file(path) != binding['sha256']:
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


def resolve_artifact_contract(
    model_dir: Path,
) -> ArtifactContract | None:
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
            validate_gliclass_config(config)
            _validate_bound_files(model_dir, payload['files'])
            return ArtifactContract(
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
            validate_direct_label_mapping(config)
            return ArtifactContract(
                architecture=str(architecture),
                tau=tau,
                tau_version=tau_version,
            )
        return ArtifactContract(architecture=str(architecture))

    config = _read_config(model_dir, required=False)
    if config is None:
        return None
    return ArtifactContract(
        architecture=legacy_architecture_from_config(config),
    )


def validate_direct_label_mapping(config: dict) -> None:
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


def validate_onnx_session_geometry(session) -> None:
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


def detect_backend(model_dir: Path) -> str:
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


def classifier_bundle_ready() -> bool:
    """True when the registered classifier bundle verifies on disk.

    Exact evidence through the shared managed layer: sentinel plus every
    registered artifact's byte count and digest (memoized per process)."""
    try:
        return bundle_ready(CLASSIFIER_BUNDLE.managed_bundle())
    except ValueError:
        return False


def stage_classifier_bundle() -> Path:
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


def resolve_model_dir() -> Path | None:
    """Resolve the classifier model directory WITHOUT any network download.

    The managed bundle is the only production source. When it is absent,
    callers degrade to deterministic/observation stamping.

    This stays cheap + offline-safe: it never calls `stage_classifier_bundle`
    (which would download). Staging happens in `daecore models prepare` (and
    the install/update/daemon paths that share it); resolution happens here."""
    if classifier_bundle_ready():
        return CLASSIFIER_BUNDLE.managed_bundle().dir()
    return None


__all__ = [
    'ARCHITECTURE_DIRECT_MULTILABEL',
    'ARCHITECTURE_GLICLASS_SINGLE_PASS',
    'ARCHITECTURE_NLI_PAIR',
    'ARTIFACT_METADATA_FILENAME',
    'ARTIFACT_METADATA_SCHEMA_VERSION',
    'ArtifactContract',
    'CLASSIFIER_BUNDLE',
    'ClassifierBundleSpec',
    'ClassifierRealization',
    'GLICLASS_LABEL_PROMPTS',
    'GLICLASS_LABEL_TOKEN',
    'GLICLASS_MAX_LEN',
    'GLICLASS_METADATA_SCHEMA_VERSION',
    'GLICLASS_PREPROCESSING_SCHEMA',
    'GLICLASS_SEPARATOR_TOKEN',
    'MAX_LEN',
    'TAU_CONTRACT',
    'TAU_RECALL_LEANING',
    'TAU_VERSION_CONTRACT',
    'TAU_VERSION_RECALL_LEANING',
    'classifier_bundle_ready',
    'detect_backend',
    'filter_classifier_providers',
    'legacy_architecture_from_config',
    'resolve_artifact_contract',
    'resolve_entailment_index',
    'resolve_model_dir',
    'stage_classifier_bundle',
    'validate_direct_label_mapping',
    'validate_gliclass_config',
    'validate_onnx_session_geometry',
]
