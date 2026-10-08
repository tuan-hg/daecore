"""Synthetic classifier artifacts with independently hashed file bindings; no model execution."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from daecore.classifier_facets import CLASSIFIER_FACETS as FACETS
from daecore.inference.roles.classifier_artifacts import GLICLASS_LABEL_PROMPTS


def write_artifact_metadata(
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


def write_gliclass_artifact(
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
