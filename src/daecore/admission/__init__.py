"""Corpus admission — knowledge-vs-junk classification for workspace ingest.

Two submodules behind one surface:

- ``cascade``: the staged classifier (Stage-1 heuristics, Stage-2 embedding
  gate) and its report/config-building types.
- ``prototypes``: the in-wheel exemplar set and the ``ProtoScorer``
  nearest-exemplar margin scorer that powers Stage-2.

Consumers import from ``daecore.admission``; the internal split is not part
of the contract.
"""
# Underscore names are bound (not exported) because retrieval/indexer's lazy
# `from daecore import admission` alias reads them as package attributes.
from daecore.admission.cascade import (  # noqa: F401
    AdmissionReport,
    FileVerdict,
    Verdict,
    _cap_source_name,
    _is_ignored,
    build_config_data,
    classify_workspace,
    load_ignore_rules,
    stage1_classify,
    stage2_admit_unsure,
)
from daecore.admission.prototypes import (
    ADMISSION_SAMPLE_MAX_TOKENS,
    ADMIT_HI,
    DEFAULT_SCORING_MODE,
    EXCL_LO,
    EmbedFn,
    ProtoScore,
    ProtoScorer,
    Prototype,
    ScoringMode,
    load_prototypes,
    prototype_fingerprint,
)

__all__ = [
    'ADMISSION_SAMPLE_MAX_TOKENS',
    'ADMIT_HI',
    'AdmissionReport',
    'DEFAULT_SCORING_MODE',
    'EXCL_LO',
    'EmbedFn',
    'FileVerdict',
    'ProtoScore',
    'ProtoScorer',
    'Prototype',
    'ScoringMode',
    'Verdict',
    'build_config_data',
    'classify_workspace',
    'load_ignore_rules',
    'load_prototypes',
    'prototype_fingerprint',
    'stage1_classify',
    'stage2_admit_unsure',
]
