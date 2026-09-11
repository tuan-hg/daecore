"""Two-class Stage-3 admission scoring with fixed in-wheel exemplars.

Every workspace is scored against the same authored knowledge and junk shapes
from ``data/admission_prototypes.jsonl``. The packaged set contains only
bounded, independently authored synthetic examples; private evaluation and
repository-snapshot text never enter it. The production teacher embeds each
sample independently, so its score cannot change with batch neighbors or
workspace enumeration order.

All modes use ``knowledge_score - junk_score`` as the three-band margin:

- ``nearest`` takes the strongest same-class exemplar and is the production
  default for heterogeneous Markdown, plain text, and structured records.
- ``centroid`` compares each class mean.
- ``mean_top3`` averages the three strongest same-class exemplars.

The mode is configurable per scorer or per call. Cached exemplar vectors are
mode-independent.

``load_prototypes()`` reads package data with ``importlib.resources``.
``ProtoScorer`` lazily embeds the effective exemplar set with a caller-supplied
production embedder and caches the vectors by embedder identity, exemplar
content, and admission budget. Scoring errors propagate to the admission
cascade, which owns fail-open policy; this module only returns semantic bands.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Literal

import numpy as np

from daecore._atomic_file import atomic_write_bytes
from daecore.model_ids import EMBEDDER_MODEL_ID
from daecore.paths import home

Label = Literal['knowledge', 'junk']
Band = Literal['admit', 'exclude', 'uncertain']
ScoringMode = Literal['centroid', 'nearest', 'mean_top3']

# Default reduction: nearest-exemplar (see module docstring for why it replaced
# centroid -- heterogeneous out-of-sample knowledge generalization).
DEFAULT_SCORING_MODE: ScoringMode = 'nearest'

# For `mean_top3`: how many nearest same-class exemplars to average.
_MEAN_TOP_K: int = 3

# --- Admission embed geometry ----------------------------------------------
# Admission is a file-classification path, independent of retrieval and
# reranking passage budgets. Samples and exemplars share this bounded content
# budget, and the value is part of the vector-cache fingerprint.
ADMISSION_SAMPLE_MAX_TOKENS: int = 512

# Samples and shipped exemplars share this character-level sampling envelope.
# It bounds file I/O and keeps every production exemplar whole; it is not a
# token estimate. The dedicated admission tokenizer independently enforces the
# exact 512-token geometry by compacting the sampled material across its head,
# middle, and tail. The scorer retains the character cap for custom callers.
ADMISSION_SAMPLE_MAX_CHARS: int = ADMISSION_SAMPLE_MAX_TOKENS * 4

# `embed_fn(texts) -> one vector per text`, coerced to a 2D float array here.
# The cascade accepts arrays or plain lists; this module normalizes through
# `np.asarray`.
EmbedFn = Callable[[list[str]], np.ndarray]

_RESOURCE_PACKAGE = 'daecore'
_RESOURCE_NAME = 'data/admission_prototypes.jsonl'

# --- Three-band decision constants -----------------------------------------
#
# Bands apply to ``knowledge_score - junk_score``. The route-aligned prototype
# promotion retained these conservative values without threshold search: the
# grouped open calibration panel produced zero false exclusions across 556
# positive documents. A reject now requires both a margin at or below
# ``EXCL_LO`` and direct junk-class support at or above ``JUNK_SUPPORT_MIN``.
# The support guard removed false exclusions caused by weak, nearly tied class
# similarities while retaining useful junk exclusions. Every other low-margin
# result remains a fail-open admit that is flagged for review. Any future mode,
# exemplar, budget, or decision-rule change requires new governed evidence.
@dataclass(frozen=True)
class AdmissionBands:
    """The three-band Stage-3 thresholds qualified for one embedder.

    Margins are cosine differences, so the bands are provider- and
    model-sensitive: an embedder replacement requalifies them on the routed
    admission panel against the incumbent control before it may serve.
    """

    admit_hi: float
    excl_lo: float
    junk_support_min: float

    def __post_init__(self) -> None:
        if not self.excl_lo < self.admit_hi:
            raise ValueError('admission bands must keep a non-empty uncertain band')
        if not 0.0 <= self.junk_support_min <= 1.0:
            raise ValueError('junk support minimum must be a cosine similarity')


# Qualified with the release embedder on the routed admission panel.
RELEASE_BANDS = AdmissionBands(admit_hi=-0.15, excl_lo=-0.200, junk_support_min=0.56)
ADMISSION_BANDS: dict[str, AdmissionBands] = {EMBEDDER_MODEL_ID: RELEASE_BANDS}


class UnqualifiedAdmissionEmbedder(ValueError):
    """The embedder has no qualified Stage-3 bands; scoring with it would borrow another model's thresholds."""


def admission_bands(model_id: str) -> AdmissionBands:
    """The qualified bands of one embedder; an unqualified embedder is refused."""
    try:
        return ADMISSION_BANDS[model_id]
    except KeyError:
        raise UnqualifiedAdmissionEmbedder(
            f'no qualified Stage-3 admission bands for embedder {model_id!r}; '
            f'qualified models: {", ".join(sorted(ADMISSION_BANDS))}'
        ) from None


@dataclass(frozen=True)
class Prototype:
    """One authored exemplar in the in-wheel prototype set."""
    id: str
    archetype: str
    label: Label
    source: str          # packaged production set uses independently authored synthetic text
    content: str


@dataclass(frozen=True)
class ProtoScore:
    """One file sample's score against the prototype set.

    `knowledge_sim` / `junk_sim` are the per-class REDUCED similarities under
    whatever `ScoringMode` produced this score (class centroid cosine, max
    single-exemplar cosine, or mean-of-top-3) -- not necessarily a centroid
    cosine. `margin` is `knowledge_sim - junk_sim`, the banding statistic.
    """
    knowledge_sim: float
    junk_sim: float
    margin: float
    band: Band


@cache
def _prototypes_raw_bytes() -> bytes:
    """Raw package-data bytes, cached -- also the input to the content hash."""
    return resources.files(_RESOURCE_PACKAGE).joinpath(_RESOURCE_NAME).read_bytes()


def _prototype_set_content_hash(prototypes: Sequence[Prototype]) -> str:
    """Hash the effective exemplar identities, labels, provenance, and text."""

    payload = [
        {
            'id': prototype.id,
            'archetype': prototype.archetype,
            'label': prototype.label,
            'source': prototype.source,
            'content': prototype.content,
        }
        for prototype in prototypes
    ]
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(',', ':'),
        sort_keys=True,
    ).encode('utf-8')
    return hashlib.sha256(encoded).hexdigest()[:16]


def prototype_fingerprint(
    embedder_fingerprint: str | None,
    *,
    prototypes: Sequence[Prototype] | None = None,
    embed_budget: int = ADMISSION_SAMPLE_MAX_TOKENS,
) -> str:
    """Identify the effective exemplar vectors used by admission.

    The marker remains useful on fail-open passes where no embedder ran: it
    still records the exemplar set and budget that governed the configured
    Stage-3 route, while ``embedder_fingerprint`` separately records whether a
    concrete model identity was available.
    """

    effective = prototypes if prototypes is not None else load_prototypes()
    embedder = embedder_fingerprint or "unverified-embedder"
    return (
        f"{embedder}|{_prototype_set_content_hash(effective)}"
        f"|maxseq={embed_budget}"
    )


@cache
def _load_prototypes_cached() -> tuple[Prototype, ...]:
    text = _prototypes_raw_bytes().decode('utf-8')
    protos: list[Prototype] = []
    seen_ids: set[str] = set()
    required_fields = {'id', 'archetype', 'label', 'source', 'content'}
    for line_number, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        if not isinstance(raw, dict) or set(raw) != required_fields:
            raise ValueError(
                f"shipped prototype row {line_number} has invalid fields"
            )
        if any(not isinstance(raw[field], str) for field in required_fields):
            raise ValueError(
                f"shipped prototype row {line_number} must contain strings"
            )
        prototype = Prototype(
            id=raw['id'],
            archetype=raw['archetype'],
            label=raw['label'],
            source=raw['source'],
            content=raw['content'],
        )
        if (
            not prototype.id
            or prototype.id in seen_ids
            or not prototype.archetype
            or prototype.label not in {'knowledge', 'junk'}
            or prototype.source != 'synthetic'
            or not prototype.content.strip()
        ):
            raise ValueError(
                f"shipped prototype row {line_number} has invalid metadata"
            )
        if len(prototype.content) > ADMISSION_SAMPLE_MAX_CHARS:
            raise ValueError(
                f"shipped prototype {prototype.id!r} exceeds the "
                f"{ADMISSION_SAMPLE_MAX_CHARS}-character admission budget"
            )
        seen_ids.add(prototype.id)
        protos.append(prototype)
    if not protos:
        raise ValueError("shipped prototype set is empty")
    return tuple(protos)


def load_prototypes() -> list[Prototype]:
    """Load the in-wheel prototype exemplar set from package data (cached).

    Reads `data/admission_prototypes.jsonl` bundled in the wheel. Evaluation
    corpora are not package data and cannot enter this path. Returns a fresh
    list per call; the underlying parse is cached because packaged data does
    not change within a process.
    """
    return list(_load_prototypes_cached())


# A sample vector whose L2 norm is at/below this epsilon is degenerate
# (all-zero or near-zero -- e.g. a broken/misconfigured embedder), never a
# real semantic signal. A degenerate row dot-products to ~0.0 against every
# exemplar in every mode, landing its margin exactly at 0.0 == ADMIT_HI --
# `score_vectors` uses this to force such rows into the fail-open 'uncertain'
# band rather than let them read as a confident, unflagged admit. Set well
# below any plausible genuine embedding norm (unit vectors are ~1.0); this
# only ever catches the 0/near-0 pathological case.
_ZERO_NORM_EPSILON: float = 1e-9


def _l2_normalize_rows(mat: np.ndarray) -> np.ndarray:
    """L2-normalize each row. A zero row is left as-is (can't normalize; its
    dot products with anything are 0, which is a harmless degenerate score
    rather than a NaN from a divide-by-zero)."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _l2_normalize_vec(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return vec
    return vec / norm


def _vector_cache_sha256(know: np.ndarray, junk: np.ndarray) -> str:
    """Hash exact cached matrices, including class and shape boundaries."""

    digest = hashlib.sha256()
    for label, matrix in ((b"knowledge", know), (b"junk", junk)):
        values = np.asarray(matrix, dtype="<f8", order="C")
        digest.update(label)
        digest.update(json.dumps(values.shape, separators=(",", ":")).encode())
        digest.update(b"\0")
        digest.update(values.tobytes(order="C"))
    return digest.hexdigest()


def _mean_top_k(sims: np.ndarray, k: int) -> np.ndarray:
    """Row-wise mean of the k largest values (k capped at the row width).

    `sims` is (n_samples, n_class_exemplars). `np.partition` puts the k largest
    in the last k columns (unordered among themselves -- fine, since only their
    average is taken), which is cheaper than a full sort.
    """
    width = sims.shape[1]
    k = min(k, width)
    if k == width:
        return sims.mean(axis=1)
    top = np.partition(sims, width - k, axis=1)[:, width - k:]
    return top.mean(axis=1)


def _default_cache_dir() -> Path:
    return home() / 'admission' / 'prototype_cache'


class ProtoScorer:
    """Embed the in-wheel prototypes and score samples against each class.

    `embed_fn` is supplied by the caller; this class never loads a model.
    `embedder_fingerprint` identifies that embedder. The effective cache key
    also includes the exemplar content and admission budget, so callers do not
    need to track package-data revisions themselves.

    `mode` is the default reduction. Scoring methods accept a per-call override
    so multiple reductions can reuse one set of embedded exemplars.

    Embedding exceptions propagate. The admission cascade owns the fail-open
    policy and records that outcome in its report.
    """

    def __init__(
        self,
        embed_fn: EmbedFn,
        embedder_fingerprint: str,
        *,
        mode: ScoringMode = DEFAULT_SCORING_MODE,
        embed_budget: int = ADMISSION_SAMPLE_MAX_TOKENS,
        prototypes: list[Prototype] | None = None,
        cache_dir: Path | None = None,
        bands: AdmissionBands,
    ) -> None:
        self._embed_fn = embed_fn
        self._embedder_fingerprint = embedder_fingerprint
        self._mode = mode
        self._bands = bands
        # The exact token clamp used for prototype vectors is part of the cache
        # key (`fingerprint`) so a geometry change re-derives them.
        self._embed_budget = embed_budget
        self._prototypes = tuple(
            prototypes if prototypes is not None else load_prototypes()
        )
        self._prototype_content_hash = _prototype_set_content_hash(self._prototypes)
        self._cache_dir = cache_dir if cache_dir is not None else _default_cache_dir()
        self._knowledge_vectors: np.ndarray | None = None
        self._junk_vectors: np.ndarray | None = None
        self._knowledge_centroid: np.ndarray | None = None
        self._junk_centroid: np.ndarray | None = None
        self._loaded_fingerprint: str | None = None

    @property
    def fingerprint(self) -> str:
        """Return the content-aware key for cached exemplar vectors.

        The embedder identity, exemplar content, and admission budget can all
        change vector values. The scoring mode is absent because every mode
        consumes the same vectors.
        """
        return (
            f"{self._embedder_fingerprint}|{self._prototype_content_hash}"
            f"|maxseq={self._embed_budget}"
        )

    def _cache_path(self) -> Path:
        digest = hashlib.sha256(self.fingerprint.encode('utf-8')).hexdigest()[:24]
        return self._cache_dir / f'{digest}.json'

    def _ensure_loaded(self) -> None:
        """Lazy one-time embed of the prototype set, re-derived whenever
        the effective fingerprint changes (embedder swap or prototype edit)."""
        if self._knowledge_vectors is not None and self._loaded_fingerprint == self.fingerprint:
            return
        cached = self._read_cache()
        if cached is not None:
            know_vecs, junk_vecs = cached
        else:
            know_vecs, junk_vecs = self._embed_prototypes()
            self._write_cache(know_vecs, junk_vecs)
        self._knowledge_vectors = know_vecs
        self._junk_vectors = junk_vecs
        self._knowledge_centroid = _l2_normalize_vec(know_vecs.mean(axis=0))
        self._junk_centroid = _l2_normalize_vec(junk_vecs.mean(axis=0))
        self._loaded_fingerprint = self.fingerprint

    def _embed_prototypes(self) -> tuple[np.ndarray, np.ndarray]:
        # Apply the shared character envelope before the embedder's independent
        # exact-token clamp. Shipped exemplars are short enough to remain whole.
        texts = [p.content[:ADMISSION_SAMPLE_MAX_CHARS] for p in self._prototypes]
        vectors = np.asarray(self._embed_fn(texts), dtype=np.float64)
        if (
            vectors.ndim != 2
            or vectors.shape[0] != len(texts)
            or vectors.shape[1] < 1
            or not np.isfinite(vectors).all()
        ):
            raise ValueError("prototype embedder returned an invalid finite matrix")
        vectors = _l2_normalize_rows(vectors)
        know_idx = [i for i, p in enumerate(self._prototypes) if p.label == 'knowledge']
        junk_idx = [i for i, p in enumerate(self._prototypes) if p.label == 'junk']
        if not know_idx or not junk_idx:
            raise ValueError(
                'prototype set must contain at least one knowledge AND one junk '
                f'exemplar (got {len(know_idx)} knowledge, {len(junk_idx)} junk)'
            )
        return vectors[know_idx], vectors[junk_idx]

    def _read_cache(self) -> tuple[np.ndarray, np.ndarray] | None:
        path = self._cache_path()
        try:
            raw = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None
        if not isinstance(raw, dict):
            return None
        if raw.get('fingerprint') != self.fingerprint:
            return None
        try:
            know = np.asarray(raw['knowledge_vectors'], dtype=np.float64)
            junk = np.asarray(raw['junk_vectors'], dtype=np.float64)
        except (KeyError, TypeError, ValueError):
            return None
        expected_knowledge = sum(
            prototype.label == 'knowledge' for prototype in self._prototypes
        )
        expected_junk = len(self._prototypes) - expected_knowledge
        if (
            know.ndim != 2
            or junk.ndim != 2
            or know.shape[0] != expected_knowledge
            or junk.shape[0] != expected_junk
            or know.shape[1] < 1
            or know.shape[1] != junk.shape[1]
            or not np.isfinite(know).all()
            or not np.isfinite(junk).all()
            or raw.get('vectors_sha256') != _vector_cache_sha256(know, junk)
        ):
            return None
        return know, junk

    def _write_cache(self, know: np.ndarray, junk: np.ndarray) -> None:
        path = self._cache_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                'fingerprint': self.fingerprint,
                'knowledge_vectors': know.tolist(),
                'junk_vectors': junk.tolist(),
                'vectors_sha256': _vector_cache_sha256(know, junk),
            }
            atomic_write_bytes(
                path,
                json.dumps(
                    payload,
                    allow_nan=False,
                    separators=(',', ':'),
                    sort_keys=True,
                ).encode('utf-8'),
            )
        except (OSError, ValueError):
            # The cache is a pure optimization (lazy-embed-once). A write
            # failure (read-only disk, permissions) must not break scoring --
            # the vectors are already held in memory on `self`.
            pass

    def _class_sims(
        self, sample_vecs: np.ndarray, mode: ScoringMode,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-class reduced similarity for each row of `sample_vecs`."""
        if mode == 'centroid':
            return sample_vecs @ self._knowledge_centroid, sample_vecs @ self._junk_centroid
        # Both remaining modes need the full per-exemplar similarity matrices.
        know = sample_vecs @ self._knowledge_vectors.T   # (n_samples, n_know)
        junk = sample_vecs @ self._junk_vectors.T        # (n_samples, n_junk)
        if mode == 'nearest':
            return know.max(axis=1), junk.max(axis=1)
        if mode == 'mean_top3':
            return _mean_top_k(know, _MEAN_TOP_K), _mean_top_k(junk, _MEAN_TOP_K)
        raise ValueError(f'unknown scoring mode: {mode!r}')

    def score_vectors(
        self, sample_vectors: np.ndarray, *, mode: ScoringMode | None = None,
    ) -> list[ProtoScore]:
        """Score already-embedded sample vectors (no `embed_fn` call for the
        samples; the prototypes are still lazily embedded once via `embed_fn`).

        Lets the eval harness embed a corpus ONCE and score it under every mode
        without re-embedding. Accepts a 1D vector (single sample) or a 2D
        (n_samples, dim) array.
        """
        mode = mode or self._mode
        self._ensure_loaded()
        arr = np.asarray(sample_vectors, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.shape[0] == 0:
            return []
        if (
            arr.ndim != 2
            or arr.shape[1] != self._knowledge_vectors.shape[1]
        ):
            raise ValueError("sample vectors must be a dimension-aligned matrix")
        finite_rows = np.isfinite(arr).all(axis=1)
        if not finite_rows.all():
            # A provider failure for one input must not discard the remaining
            # workspace. Replace only the bad row with the existing zero-vector
            # fail-open sentinel; its band is forced to ``uncertain`` below.
            arr = arr.copy()
            arr[~finite_rows] = 0.0
        # Detect a zero-norm (degenerate) sample BEFORE normalization --
        # normalizing would silently divide-by-1 and mask it, and its margin
        # computes to exactly 0.0 in every mode (dot product with anything is
        # 0), which equals ADMIT_HI. Left unchecked, `_band_for_score` reads
        # that as a confident, UNFLAGGED admit with no real signal behind it
        # (silent admit-everything if the embedder degrades). Force such rows
        # to the fail-open 'uncertain' band regardless of the computed margin.
        degenerate = (
            ~finite_rows
            | (np.linalg.norm(arr, axis=1) <= _ZERO_NORM_EPSILON)
        )
        arr = _l2_normalize_rows(arr)
        know_sims, junk_sims = self._class_sims(arr, mode)
        margins = know_sims - junk_sims
        return [
            ProtoScore(
                knowledge_sim=float(k),
                junk_sim=float(j),
                margin=float(m),
                band=(
                    'uncertain'
                    if is_degenerate
                    else _band_for_score(float(m), float(j), self._bands)
                ),
            )
            for k, j, m, is_degenerate in zip(know_sims, junk_sims, margins, degenerate, strict=True)
        ]

    def score_batch(
        self, sample_texts: list[str], *, mode: ScoringMode | None = None,
    ) -> list[ProtoScore]:
        """Embed and score multiple sample texts in one batched call."""
        self._ensure_loaded()
        if not sample_texts:
            return []
        vectors = np.asarray(self._embed_fn(sample_texts), dtype=np.float64)
        return self.score_vectors(vectors, mode=mode)

    def score(self, sample_text: str, *, mode: ScoringMode | None = None) -> ProtoScore:
        """Embed and score a single sample text. Wrapper over `score_batch`."""
        return self.score_batch([sample_text], mode=mode)[0]


def _band_for_score(margin: float, junk_similarity: float, bands: AdmissionBands) -> Band:
    if margin >= bands.admit_hi:
        return 'admit'
    if margin <= bands.excl_lo and junk_similarity >= bands.junk_support_min:
        return 'exclude'
    return 'uncertain'


__all__ = [
    'ADMISSION_SAMPLE_MAX_CHARS',
    'ADMISSION_BANDS',
    'ADMISSION_SAMPLE_MAX_TOKENS',
    'AdmissionBands',
    'RELEASE_BANDS',
    'DEFAULT_SCORING_MODE',
    'EmbedFn',
    'ProtoScore',
    'ProtoScorer',
    'UnqualifiedAdmissionEmbedder',
    'admission_bands',
    'Prototype',
    'ScoringMode',
    'load_prototypes',
]
