"""Stage-2 admission scorer: two-class authored-prototype knowledge-vs-junk axis.

REPLACES the one-class workspace-self-centroid in `admission.py::stage2_admit_unsure`
(that module is NOT edited here -- a follow-up change wires this scorer in). By
design, a per-workspace centroid built from the workspace's own Stage-1-ADMIT
docs is a divergent placeholder, not the designed mechanism. The designed
mechanism is a FIXED, in-wheel, two-class prototype set
(`data/admission_prototypes.jsonl`) --
authored knowledge exemplars (daecore's own docs/source; hygiene-clean, safe to
ship) and authored junk exemplars (synthetic-generic structural mimicry, so no
proprietary corpus content ships in the public wheel) -- against which every
workspace's candidate files are scored identically. This makes admission
deterministic across repos (prototype similarity must not overfit to
any one corpus), unlike a self-centroid that would admit the same file in one
repo and reject it in another.

The gte separation probe (`eval/scripts/admission/
probe_gte_separation.py`) proved the production embedder (Alibaba-NLP/
gte-modernbert-base) separates knowledge from junk/data/vendored text in its
native vector space (split-half AUC 0.9804) using a two-class centroid-margin
design. `eval/scripts/admission/validate_inwheel_prototypes.py` reproduces that
methodology against THIS module's prototypes as the acceptance gate, and sweeps
the three scoring modes below across the 512 and 1024 embed-clamp geometries.

Scoring modes (`ScoringMode`) -- three reductions over the per-class exemplar
similarities, all keying the three-band decision off the same MARGIN
(knowledge_score - junk_score):
  - `'centroid'`   -- cosine to each class's mean vector (the probe's design;
                      the dispatch's originally-pinned default). One blended
                      vector per class.
  - `'nearest'`    -- max cosine to ANY single same-class exemplar
                      (knowledge_max vs junk_max). DEFAULT. Adopted after the
                      first validation run: a daecore-only knowledge centroid is
                      prose+Python-dominated, so a heterogeneous out-of-sample
                      knowledge file (another repository's README, a TypeScript
                      source) sits far from the *blend* but near a *specific*
                      exemplar (the README exemplar, a code-doc exemplar).
                      Nearest-exemplar lets that specific match count without
                      dilution -- same prototypes, no hygiene change. Its risk
                      (a junk sample spuriously matching one knowledge exemplar
                      -> false-admit) is measured by the harness's junk
                      false-admit rate; see the eval results below.
  - `'mean_top3'`  -- mean of the 3 nearest same-class exemplars (falls back to
                      mean-of-all when a class has < 3). Middle ground between
                      centroid (all exemplars) and nearest (one) -- more
                      false-admit-resistant than nearest, less dilution-prone
                      than centroid.

The mode is a per-scorer default (`ProtoScorer(mode=...)`) and per-call
overridable (`score(text, mode=...)`), so the calling integration can pin one
mode while the eval harness sweeps all three from a single embed pass.

Design:
  - `load_prototypes()` reads the in-wheel jsonl via `importlib.resources` (NOT
    the eval-only `eval/private/admission_probe/corpus.jsonl`, which is
    gitignored and never ships).
  - `ProtoScorer` embeds the prototype set ONCE (lazily, on first score) via a
    caller-supplied `embed_fn` -- the SAME production embedder admission.py's
    caller already loaded; this module never instantiates its own embedder --
    and caches the full per-class exemplar vectors on disk (nearest / mean_top3
    need the individual exemplars, not just the two centroids; centroids are
    derived from them at load), keyed by a fingerprint that folds in the
    caller's embedder identity AND this module's own prototype-set content hash
    (see `ProtoScorer.fingerprint`: an embedder swap OR a prototype-text edit
    must each invalidate the cache). The scoring MODE is NOT part of the cache
    key -- the vectors are identical across modes; only the score-time
    reduction differs.
  - `score()` / `score_batch()` / `score_vectors()` return a `ProtoScore`
    (knowledge-score, junk-score, margin, three-band label) using the module
    constants `ADMIT_HI` / `EXCL_LO` (LOCKED -- see the detailed comment above
    their declaration). This module does not decide admit/
    exclude/fail-open POLICY -- it only returns the band; a later change to
    admission.py owns that decision, including what
    happens on an embedder exception (this module does not catch embed_fn
    errors -- they propagate to the caller, matching how `classify_workspace`
    already wraps `stage2_admit_unsure` in its own fail-open try/except).

PROVISIONAL, flagged for the orchestrator (see module-level comments at each
constant/mechanism below):
  - `ADMIT_HI` / `EXCL_LO` are now LOCKED, following a full-cascade eval over
    the complete 168-file labeled corpus, for the DEFAULT mode (`nearest`) at
    admission's own validated 512-token geometry -- see the detailed comment
    directly above the constants for the exact numbers, the knowledge-recall-
    safety reasoning behind `EXCL_LO`, and the mode/geometry AUC table. The
    eval-locking pass was gated on a separate embed-geometry decision -- the
    RETRIEVAL clamp (a different axis from admission's own 512-token budget,
    see `ADMISSION_SAMPLE_MAX_TOKENS` below) -- which resolved to 1024.
  - The embedder fingerprint: there is no dedicated "embedder fingerprint"
    accessor anywhere in daecore today. The reconcile registry's own
    'embedder' rule (`cli/update_reconcile.py::_embedder_package_fp`)
    fingerprints the embedder as nothing richer than
    `load_config().embedder_model` -- the resolved model-id STRING, not a
    weights/version hash, and NOT capturing the embed clamp. `ProtoScorer`
    accepts whatever fingerprint string its caller passes (expected to be that
    same model-id string) and folds in this module's own prototype-content hash
    (`_prototypes_content_hash`) so a prototype-text edit invalidates the cache
    even when the embedder id is unchanged. NOTE for future integration: if the
    embed clamp ever changes without the model-id changing, the caller MUST
    fold the clamp into the fingerprint string it passes here (the harness does
    this: `<model_id>|maxseq=<clamp>`), or a stale prototype-vector cache from
    the old geometry is silently reused.
  - The on-disk cache format: no existing daecore code caches derived embedding
    vectors (grepped `np.save`/`np.load`/`.npy`/cache_dir across `src/daecore`
    -- no hits). This module stores the per-class exemplar vectors as a small
    JSON file under `<daecore-home>/admission/prototype_cache/<hash>.json`,
    global (not per-workspace) since the vectors depend only on the embedder +
    the shipped prototype set, never on which repo is being scanned. This
    could later be folded into a dedicated `admission_cache` table for
    ops-wiring -- that table would be a per-workspace content-hash DECISION
    cache, a different concern from this module's embedder-global VECTOR
    cache.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Literal

import numpy as np

from daecore.paths import home

Label = Literal['knowledge', 'junk']
Band = Literal['admit', 'exclude', 'uncertain']
ScoringMode = Literal['centroid', 'nearest', 'mean_top3']

# Default reduction: nearest-exemplar (see module docstring for why it replaced
# centroid -- heterogeneous out-of-sample knowledge generalization).
DEFAULT_SCORING_MODE: ScoringMode = 'nearest'

# For `mean_top3`: how many nearest same-class exemplars to average.
_MEAN_TOP_K: int = 3

# --- Admission embed geometry (DECOUPLED from the retrieval clamp) ----------
#
# The admission sample AND the prototype exemplars are embedded at THIS token
# budget, deliberately NOT the global `inference.sequence_budget.
# DENSE_SEQUENCE_BUDGET` (1024, the RETRIEVAL clamp). Admission is a separate
# file-classification path with no reranker: the in-wheel prototypes were
# authored + validated at 512 tokens (out-of-sample AUC 0.928 at nearest/512 vs
# 0.901 at 1024), and embedding admission samples at 1024 measurably degrades
# code-doc (`well_commented_source`) separation. The wire-in enforces this
# geometry by capping the sample TEXT to ~512 tokens' worth of characters before
# it reaches `embed_fn` (so the embedder's own max_seq_len -- 512 or 1024 -- is
# moot: a sub-clamp input embeds identically either way). This budget is folded
# into `ProtoScorer.fingerprint` so a geometry change busts the prototype-vector
# cache -- its omission from that fingerprint is exactly what corrupted the
# 1024 validation run (stale 512-embedded prototype vectors were silently reused
# against 1024-embedded samples).
ADMISSION_SAMPLE_MAX_TOKENS: int = 512

# Char-budget operationalization of the token budget above (~4 chars/token),
# duplicating `admission.py::ADMISSION_SAMPLE_MAX_CHARS`'s exact derivation
# rather than importing it -- `admission.py` already imports FROM this module,
# so importing back would be circular. Prototype exemplar text is capped to
# this budget before embedding (`_embed_prototypes`): 14/60 shipped
# exemplars exceed 2048 chars (max 9353), so an uncapped embed lets the
# EMBEDDER's own live max_seq_len (512 or 1024, `DENSE_SEQUENCE_BUDGET`)
# decide the effective truncation point, silently reintroducing the very
# clamp-dependence the sample-side cap exists to remove -- two exemplars can
# then embed to DIFFERENT vectors purely because the retrieval clamp changed,
# matching neither the 512-validated arm nor the sample geometry, and
# re-arming the stale-cache bug the `maxseq=` fingerprint component
# (`fingerprint` below) was meant to close. Capping here makes prototype
# embedding clamp-invariant, exactly like samples.
_PROTOTYPE_EMBED_MAX_CHARS: int = ADMISSION_SAMPLE_MAX_TOKENS * 4

# `embed_fn(texts) -> one vector per text`, coerced to a 2D float array here.
# Mirrors `admission.py`'s `EmbedFn` alias -- same calling convention, numpy
# output (admission.py's own stage-2 accepts numpy arrays or plain lists; this
# module always coerces via `np.asarray`).
EmbedFn = Callable[[list[str]], np.ndarray]

_RESOURCE_PACKAGE = 'daecore'
_RESOURCE_NAME = 'data/admission_prototypes.jsonl'

# --- Three-band decision constants -----------------------------------------
#
# LOCKED -- a full-cascade eval over the complete 168-file labeled corpus
# confirmed recall-primacy (see the EXCL_LO paragraph below for the numbers).
# These are calibrated for the DEFAULT mode (`nearest`) at the VALIDATED
# geometry: the 512-token admission budget (`ADMISSION_SAMPLE_MAX_TOKENS`),
# NOT the global retrieval clamp (`DENSE_SEQUENCE_BUDGET`). Admission SAMPLES
# are char-capped to this budget by the wire-in
# (`admission.py::ADMISSION_SAMPLE_MAX_CHARS`), and prototype EXEMPLARS are
# now capped identically in `_embed_prototypes` (`_PROTOTYPE_EMBED_MAX_CHARS`)
# -- together with this class's `maxseq=` fingerprint component,
# that makes 512 the ONE effective geometry regardless of whatever token
# clamp the live retrieval embedder happens to be configured at. A different
# mode shifts the margin distribution and would need its own numbers.
#
# Both bands are evaluated against the MARGIN (knowledge_score - junk_score),
# not either score alone -- this matches how the separation probe bands its
# "uncertain" region (percentiles of the signed margin;
# `probe_gte_separation.py::uncertain_band`) and how the architecture design's
# "sim >= admit_hi" / "sim <= excl_lo" shorthand is operationalized -- "sim"
# there means the decision statistic (the margin), not `knowledge_score` in
# isolation. Flagged as a judgment call: the design prose never spells out
# "margin" at the point it introduces "sim", so this reading, while
# well-supported by the probe's own methodology, is an interpretation.
#
# Numbers from `eval/scripts/admission/validate_inwheel_prototypes.py`
# (nearest mode, 512 clamp -- the VALIDATED arm; see
# `eval/results/document_admission/inwheel_prototypes_v0/maxseq512/`). The
# headline generalization figure is `auc_out_of_sample` -- AUC excluding the 28
# corpus files that are ALSO this module's own knowledge prototypes, i.e. the
# apples-to-apples number against the probe's out-of-fold 0.9804 (`auc_all` is
# inflated by that in-sample memorization and is NOT the comparable figure). At
# nearest/512: auc_out_of_sample = 0.928, clearing the 0.90 bar cleanly (the
# mode x geometry sweep, n=140 out-of-sample, also ran centroid at 0.893/0.894
# and mean_top3 at 0.934/0.898, 512/1024 respectively; nearest was adopted for
# its knowledge-recall property -- see the module docstring -- not raw AUC).
#
# The SIBLING nearest/1024 figure (auc_out_of_sample = 0.9008, marginally over
# the 0.90 bar) is CACHE-SUSPECT, not a real geometry effect, and MUST NOT be
# used to re-derive these constants: that run's cache fingerprint omitted
# `max_seq_len`, so it almost certainly reused stale 512-embedded prototype
# vectors against 1024-embedded samples -- exactly the bug the `maxseq=`
# fingerprint component and the exemplar text cap in `_embed_prototypes`
# both close.
#
# CALIBRATION FINDING (drives the numbers below): the nearest-exemplar MARGIN
# distribution is NOT 0-centered -- it is shifted negative. max-cosine to any
# of 32 junk exemplars is systematically >= max to any of 28 knowledge
# exemplars, so a "predicted-knowledge iff margin > 0" reading is miscalibrated
# even though the AUC (rank-based, shift-invariant) is fine. The bands
# therefore track the empirical margin distribution, NOT 0. A future mode or
# geometry change MUST re-derive these per-mode AND per-geometry -- a mode or
# clamp change shifts this distribution wholesale.
#
# ADMIT_HI = 0.00: the upper edge of the uncertain band, ~P60 of the 512-
# nearest margin distribution -- a confident-admit (no-flag) band of margin
# >= 0 is essentially junk-free at this geometry. A margin below this still
# lands in 'uncertain', which the fail-open wire-in ALSO admits (admit+flag)
# -- so ADMIT_HI's exact value affects operator-visible FLAGGING, not recall.
#
# EXCL_LO = -0.12: deliberately NOT the naive low-percentile of the (shifted)
# margin -- that band confidently (non-uncertain, non-flagged) excludes a
# large slice of real knowledge, violating the fail-open asymmetry design goal
# (a false-exclude is invisible and unrecoverable; a false-admit is mild noise).
# -0.12 is the tightest threshold at which ZERO of the measured knowledge
# files (in- and out-of-sample, 86 total) fall at or below it. It confidently
# excludes ~20/82 junk -- Stage-2 punts the rest to the uncertain band
# (admit+flag) for operator review; that conservatism is the correct trade
# given the recall-bias design goal, not a defect. LOCKED: a
# full end-to-end cascade run over the complete 168-file labeled corpus (86
# knowledge / 82 junk, single-blend, 2-repo, head-<=2000-char samples)
# confirmed zero knowledge false-excludes -- 0/86 overall, 0/58 restricted to
# the out-of-sample files (the harder, primary gate, since those 58 are not
# also in-wheel exemplars). Re-validate against a larger and more diverse
# multi-repo sample before tightening EXCL_LO any further -- this corpus's
# size and provenance are the generalization caveat, not present doubt about
# the locked value.
ADMIT_HI: float = 0.00
EXCL_LO: float = -0.12


@dataclass(frozen=True)
class Prototype:
    """One authored exemplar in the in-wheel prototype set."""
    id: str
    archetype: str
    label: Label
    source: str          # 'daecore' (own docs/source) | 'synthetic' (authored junk)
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


@cache
def _prototypes_content_hash() -> str:
    """Short, stable hash of the shipped prototype file's exact bytes.

    Folded into `ProtoScorer.fingerprint` so an edit to the exemplar texts
    (a future eval-tuning pass) invalidates the vector cache even when the
    embedder identity string is unchanged. Cached (like its sibling
    package-data accessors above) since `ProtoScorer.fingerprint` reads this
    on every cache lookup -- cheap either way (sha256 over ~140KB), but no
    reason to repeat it every property access within a process.
    """
    return hashlib.sha256(_prototypes_raw_bytes()).hexdigest()[:16]


@cache
def _load_prototypes_cached() -> tuple[Prototype, ...]:
    text = _prototypes_raw_bytes().decode('utf-8')
    protos: list[Prototype] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        protos.append(Prototype(
            id=raw['id'],
            archetype=raw['archetype'],
            label=raw['label'],
            source=raw.get('source', 'unknown'),
            content=raw['content'],
        ))
    return tuple(protos)


def load_prototypes() -> list[Prototype]:
    """Load the in-wheel prototype exemplar set from package data (cached).

    Reads `data/admission_prototypes.jsonl` bundled in the wheel -- NEVER the
    eval-only `eval/private/admission_probe/corpus.jsonl` (gitignored, not
    shipped). Returns a fresh list per call; the underlying parse is cached
    (`functools.cache`) since the package data never changes within a process.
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
    """Embeds the in-wheel prototypes once and scores sample texts against the
    per-class exemplars under a selectable reduction (`ScoringMode`).

    `embed_fn` must be the SAME production embedder the caller uses elsewhere
    (this class never loads its own model). `embedder_fingerprint` should
    identify that embedder (see module docstring's PROVISIONAL note on why
    there is no richer accessor, and the clamp caveat) -- this class folds in
    its own prototype-content hash automatically, so the caller does not need
    to know about `data/admission_prototypes.jsonl` at all.

    `mode` is the default reduction; every scoring method accepts a per-call
    `mode=` override (so the eval harness sweeps all three from one embed pass).

    Fail-open is NOT this class's concern: the scoring methods let any
    `embed_fn` exception propagate. The caller (the integration that wires
    this in, ultimately `admission.py`) decides what an embedding failure
    means for the cascade,
    exactly as `classify_workspace` already wraps `stage2_admit_unsure` in its
    own fail-open try/except today.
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
    ) -> None:
        self._embed_fn = embed_fn
        self._embedder_fingerprint = embedder_fingerprint
        self._mode = mode
        # The token clamp the prototype vectors are embedded at -- part of the
        # cache key (`fingerprint`) so a geometry change re-derives them.
        self._embed_budget = embed_budget
        self._prototypes = prototypes if prototypes is not None else load_prototypes()
        self._cache_dir = cache_dir if cache_dir is not None else _default_cache_dir()
        self._knowledge_vectors: np.ndarray | None = None
        self._junk_vectors: np.ndarray | None = None
        self._knowledge_centroid: np.ndarray | None = None
        self._junk_centroid: np.ndarray | None = None
        self._loaded_fingerprint: str | None = None

    @property
    def fingerprint(self) -> str:
        """Effective cache key: caller's embedder fingerprint + this module's
        own prototype-set content hash + the admission embed budget (see class +
        module docstrings). The embed budget (the token clamp the prototype
        texts are embedded at) MUST be part of the key: the prototype VECTORS
        change with the clamp, so a 512<->1024 geometry change has to invalidate
        the cache -- omitting it silently reused 512-embedded vectors in the
        1024 validation run, which is exactly the bug that folding the embed
        budget into this key fixes. The scoring MODE is intentionally absent
        -- the cached vectors are mode-independent."""
        return (
            f'{self._embedder_fingerprint}'
            f'|{_prototypes_content_hash()}'
            f'|maxseq={self._embed_budget}'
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
        # Cap each exemplar's text at the same admission char budget samples
        # are capped to, so a sub-clamp input embeds identically
        # regardless of the embedder's own live token clamp (see
        # `_PROTOTYPE_EMBED_MAX_CHARS`'s WHY comment above).
        texts = [p.content[:_PROTOTYPE_EMBED_MAX_CHARS] for p in self._prototypes]
        vectors = _l2_normalize_rows(np.asarray(self._embed_fn(texts), dtype=np.float64))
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
        if raw.get('fingerprint') != self.fingerprint:
            return None
        try:
            know = np.asarray(raw['knowledge_vectors'], dtype=np.float64)
            junk = np.asarray(raw['junk_vectors'], dtype=np.float64)
        except (KeyError, TypeError, ValueError):
            return None
        if know.ndim != 2 or junk.ndim != 2 or know.shape[0] == 0 or junk.shape[0] == 0:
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
            }
            path.write_text(json.dumps(payload), encoding='utf-8')
        except OSError:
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
        # Detect a zero-norm (degenerate) sample BEFORE normalization --
        # normalizing would silently divide-by-1 and mask it, and its margin
        # computes to exactly 0.0 in every mode (dot product with anything is
        # 0), which equals ADMIT_HI. Left unchecked, `_band_for_margin` reads
        # that as a confident, UNFLAGGED admit with no real signal behind it
        # (silent admit-everything if the embedder degrades). Force such rows
        # to the fail-open 'uncertain' band regardless of the computed margin.
        degenerate = np.linalg.norm(arr, axis=1) <= _ZERO_NORM_EPSILON
        arr = _l2_normalize_rows(arr)
        know_sims, junk_sims = self._class_sims(arr, mode)
        margins = know_sims - junk_sims
        return [
            ProtoScore(
                knowledge_sim=float(k),
                junk_sim=float(j),
                margin=float(m),
                band='uncertain' if is_degenerate else _band_for_margin(float(m)),
            )
            for k, j, m, is_degenerate in zip(know_sims, junk_sims, margins, degenerate, strict=True)
        ]

    def score_batch(
        self, sample_texts: list[str], *, mode: ScoringMode | None = None,
    ) -> list[ProtoScore]:
        """Embed and score multiple sample texts in ONE embed call.

        Mirrors `admission.py::stage2_admit_unsure`'s existing convention of
        embedding every Stage-1-UNSURE file's sample in a single batched
        `embed_fn` call rather than one call per file.
        """
        self._ensure_loaded()
        if not sample_texts:
            return []
        vectors = np.asarray(self._embed_fn(sample_texts), dtype=np.float64)
        return self.score_vectors(vectors, mode=mode)

    def score(self, sample_text: str, *, mode: ScoringMode | None = None) -> ProtoScore:
        """Embed and score a single sample text. Wrapper over `score_batch`."""
        return self.score_batch([sample_text], mode=mode)[0]


def _band_for_margin(margin: float) -> Band:
    if margin >= ADMIT_HI:
        return 'admit'
    if margin <= EXCL_LO:
        return 'exclude'
    return 'uncertain'


__all__ = [
    'ADMISSION_SAMPLE_MAX_TOKENS',
    'ADMIT_HI',
    'DEFAULT_SCORING_MODE',
    'EXCL_LO',
    'EmbedFn',
    'ProtoScore',
    'ProtoScorer',
    'Prototype',
    'ScoringMode',
    'load_prototypes',
]
