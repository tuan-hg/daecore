"""Second-stage coordinate-conditioned ranking over the fused candidate pool.

Reorders the hybrid pipeline's fused top-N pool using each row's ontological
coordinates (facets, provenance authority, lifecycle, recency, zone). Three
contract guarantees, in priority order:

1. Membership-monotone: the ranker returns a permutation of the pool it was
   given — it never adds, drops, or threshold-filters candidates. Membership
   changes belong to the explicit filter/threshold/slice mechanics around it.
2. Null-axis rule: an axis missing on either the query context or the
   candidate row contributes exactly zero — neither boost nor penalty. One
   deliberate exception: a corpus row with no authority stamp is canonical
   by the epistemic bridge contract (None -> canonical), not unknown. A pool
   with no coordinate data still keeps its incoming (fused) order
   byte-identically — the normalization is uniform and ties keep incoming
   order.
3. Provenance ladder: at equal everything-else, higher provenance authority
   (canonical > local > imported > generated) never ranks below lower. The
   guarantee is structural — authority uses an ascending encoding and every
   coefficient is constrained non-negative — so no coefficient assignment can
   violate it; tuning changes magnitudes only.

Modes: 'on' (the default) reorders; 'shadow' computes and reports per-row
feature layers without touching the order (telemetry/training rows at zero
rank risk); 'off' passes the pool through untouched. Scoring is a per-tool
sign-constrained linear blend over the incoming order plus coordinate
features — a dot product per row, no model artifacts on the query path.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime

MODES = ('off', 'shadow', 'on')

# Ascending provenance ladder. Unknown labels map to None (null axis), not 0:
# an unrecognized authority must stay neutral rather than sink to the floor.
_AUTHORITY_LADDER = {
    'generated': 0.0,
    'generated_memory': 0.0,
    'imported': 1.0 / 3.0,
    'local': 2.0 / 3.0,
    'canonical': 1.0,
}

_LIFECYCLE_SCORE = {
    'active': 1.0,
    'candidate': 0.5,
    'superseded': 0.0,
    'refuted': 0.0,
    'deprecated': 0.0,
    'archived': 0.0,
}

# Which classifier facet a tool's results should lean toward. Tools without
# an affinity (brief, general search) leave the facet axis null.
_TOOL_FACET_AFFINITY = {
    'recall_decisions': 'decision',
    'recall_constraints': 'constraint',
    'recall_risks': 'trap',
    'recall_mechanism': 'mechanism',
    'recall_procedure': 'procedure',
}

_RECENCY_HALFLIFE_DAYS = 90.0

FEATURE_NAMES = (
    'fused',        # incoming-order anchor, always present
    'facet_match',  # posterior mass on the tool's affine facet
    'authority',    # provenance ladder position
    'validation',   # earned trust (no corpus plumbing yet; null until wired)
    'lifecycle',    # active > candidate > terminal
    'recency',      # halflife decay over corpus_date
    'zone_overlap', # query zone == row zone (needs query context)
)


@dataclass(frozen=True)
class QueryContext:
    """Coordinates known about the QUERY side. Every field optional —
    missing fields null the corresponding axis. `facet` (set by callers that
    route on the content-type axis directly) takes precedence over the
    tool-name affinity map.

    Bi-temporal ``as_of`` deliberately does NOT live here: snapshot recall is
    resolved at the MCP tool layer (``server/tools``, backed by
    ``daecore.memory.as_of``) before ranking, so the ranker never sees a
    time-travel axis. (A prior ``as_of`` field sat unread and unwritten on
    this class; removed as dark code.)"""
    tool: str | None = None
    facet: str | None = None
    zone: str | None = None


@dataclass(frozen=True)
class Coefficients:
    """Non-negative weights for one tool. The incoming-order anchor stays
    dominant by convention so coordinate features perturb locally instead of
    rewriting the ranking; the constructor enforces only the sign constraint
    (the structural ladder guarantee), not relative magnitudes. Head
    stability is a CALIBRATION property, not a constructor constraint: it
    holds while the coordinate-weight sum stays below the rank-1-2 anchor
    gap (0.5), and any coefficient change re-verifies it through the paired
    no-regression eval rather than a hard cap that would forbid earned
    magnitudes."""
    fused: float = 1.0
    # facet_match was not exercised by the original OCI coefficient calibration:
    # the axis was inert then — rows reached the ranker as raw JSON-string
    # facet_posteriors, so it resolved to a null axis until the decode below was
    # added — so this magnitude was never under that eval. It was validated
    # separately by a paired facet-on vs facet-off retrieval eval over a
    # classifier-stamped index (n=1386, bootstrap CIs): pooled hit@5 / hit@20 /
    # MRR gains all clear a CI-excludes-0 bar with no significant regression.
    # Unlike authority/recency this magnitude DOES perturb the top-5
    # (0.15*posterior can exceed the rank 3-5 anchor gaps); that eval shows the
    # perturbation is net-beneficial. Revisit the magnitude if a CI-backed
    # re-tune is run.
    facet_match: float = 0.15
    # Authority and recency magnitudes are paired-eval-calibrated against the
    # reciprocal anchor's tail gaps: 0.02 engages cross-class lift only from
    # ~rank 6 down, 0.01 limits recency reach to ~rank 9 down. Larger values
    # (0.10/0.05) let deep-pool rows leapfrog into the visible window past
    # fused-stronger candidates and regressed paired hit@20 with the CI
    # excluding zero.
    authority: float = 0.02
    validation: float = 0.0
    # Terminal lifecycle states are filtered before ranking, so a lifecycle
    # weight at entry only rewarded stamp PRESENCE (active vs unstamped) —
    # a metadata artifact, not relevance. Zero until calibration data earns
    # it a magnitude.
    lifecycle: float = 0.0
    recency: float = 0.01
    zone_overlap: float = 0.0

    def __post_init__(self):
        for name in FEATURE_NAMES:
            value = getattr(self, name)
            if value < 0:
                raise ValueError(
                    f'coefficient {name!r} is negative ({value}); the '
                    f'provenance-ladder guarantee requires non-negative '
                    f'weights over ascending encodings'
                )

    def as_dict(self) -> dict:
        return {name: getattr(self, name) for name in FEATURE_NAMES}


# Per-operation facet-weight (lambda) overrides for the recall-operation tools.
# Keyed by operation tool name; each sets only `facet_match` — the posterior
# weight on the tool's affine facet — off the conservative default. All are
# <= 0.10: a small soft nudge over the full pool, never a membership filter.
#
# Consumed ONLY on the full-pool operation path, passed as a path-local
# OciRankConfig.per_tool. Deliberately NOT wired into the global config: the
# reflex source-profile path mints QueryContext(tool='recall_<source>') names
# that collide with these operation names, and a global per_tool would silently
# re-rank that regime with weights calibrated for a different pool.
#
# These are hand-authored starting weights, not yet re-derived on the current
# classifier's posteriors; the paired sealed-eval re-derivation is the gate for
# promoting tuned values. `recall_procedure` shares `recall_mechanism`'s weight
# until separately measured. Lowering the operation weight below the 0.15
# default is the conservative choice while the classifier's precision is low.
OPERATION_COEFFICIENTS: dict[str, Coefficients] = {
    'recall_mechanism': Coefficients(facet_match=0.05),
    'recall_procedure': Coefficients(facet_match=0.05),
    'recall_constraints': Coefficients(facet_match=0.10),
    'recall_decisions': Coefficients(facet_match=0.05),
    'recall_risks': Coefficients(facet_match=0.10),
}


@dataclass
class OciRankConfig:
    mode: str = 'on'
    default: Coefficients = field(default_factory=Coefficients)
    per_tool: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f'oci_rank mode {self.mode!r} not in {MODES}')

    def coefficients_for(self, tool: str | None) -> Coefficients:
        if tool and tool in self.per_tool:
            return self.per_tool[tool]
        return self.default


def _parse_date(value) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except (ValueError, OverflowError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


def _row_get(row, key):
    try:
        value = row[key]
    except (KeyError, IndexError, TypeError):
        return None
    return value


def extract_features(row, *, position: int, pool_size: int,
                     context: QueryContext, now: datetime | None = None) -> dict:
    """Per-row feature vector. None marks a null axis (contributes zero);
    every non-null value lies in [0, 1] with 'better' always higher."""
    features: dict = {}

    # Incoming-order anchor: reciprocal rank, 1.0 for the head. Convexity is
    # load-bearing: head gaps (0.5 between ranks 1-2) exceed any possible
    # coordinate sum, so coordinates can only reorder the tail where fused
    # evidence is weak. A positionally LINEAR anchor was tried first and
    # failed the paired no-regression gate (MRR@20 -0.040, CI excluding 0,
    # n=1621): uniform adjacent gaps let modest coordinate boosts flip the
    # head as easily as the tail.
    features['fused'] = 1.0 / (1.0 + position)

    facet = context.facet or _TOOL_FACET_AFFINITY.get(context.tool or '')
    posteriors = _row_get(row, 'facet_posteriors')
    # The corpus retrieval seam hands rows straight from SQLite, where
    # facet_posteriors is the raw JSON string; decode it so the facet axis fires
    # on the live path and not only on pre-decoded in-memory rows (unit fixtures
    # pass dicts, which silently hid this — the axis was inert on every recall).
    # Mirrors storage.decode_posteriors but is inlined deliberately to keep the
    # ranker a pure scoring function with no storage-layer import.
    if isinstance(posteriors, str):
        try:
            posteriors = json.loads(posteriors)
        except (ValueError, TypeError):
            posteriors = None
    if facet and isinstance(posteriors, dict) and facet in posteriors:
        try:
            value = float(posteriors[facet])
        except (TypeError, ValueError):
            value = None
        # json.loads accepts Infinity/NaN, so a corrupt stored posterior could
        # otherwise clamp to a confident 1.0 max boost — null the axis instead.
        features['facet_match'] = (
            max(0.0, min(1.0, value))
            if value is not None and math.isfinite(value)
            else None
        )
    else:
        features['facet_match'] = None

    authority = _row_get(row, 'authority')
    if authority:
        features['authority'] = _AUTHORITY_LADDER.get(str(authority))
    else:
        # Unstamped corpus is canonical by the epistemic bridge contract
        # (None -> canonical); indexes built before write-time stamping
        # carry NULL authority on every corpus row, and treating that as a
        # null axis would let explicitly stamped imported/generated rows
        # outrank canonical content. Memory-class rows are always stamped
        # at projection, so a missing authority there stays a null axis.
        memory_class = _row_get(row, 'memory_class') or 'corpus'
        features['authority'] = (
            _AUTHORITY_LADDER['canonical'] if memory_class == 'corpus' else None
        )

    # Earned trust lives on memory records and is not projected into result
    # rows yet; the axis stays null (and its entry coefficient zero) until
    # the plumbing exists, so enabling it later is a data change, not a
    # contract change.
    features['validation'] = None

    lifecycle = _row_get(row, 'lifecycle_state')
    features['lifecycle'] = _LIFECYCLE_SCORE.get(str(lifecycle)) if lifecycle else None

    corpus_date = _parse_date(_row_get(row, 'corpus_date'))
    if corpus_date is not None:
        reference = now or datetime.now(UTC)
        age_days = max(0.0, (reference - corpus_date).total_seconds() / 86400.0)
        features['recency'] = math.exp(-math.log(2.0) * age_days / _RECENCY_HALFLIFE_DAYS)
    else:
        features['recency'] = None

    zone = _row_get(row, 'zone')
    if context.zone and zone:
        features['zone_overlap'] = 1.0 if str(zone) == context.zone else 0.0
    else:
        features['zone_overlap'] = None

    return features


def score_features(features: dict, coefficients: Coefficients) -> float:
    total = 0.0
    for name in FEATURE_NAMES:
        value = features.get(name)
        if value is None:
            continue
        total += getattr(coefficients, name) * value
    return total


def rank(rows, *, config: OciRankConfig, context: QueryContext,
         now: datetime | None = None):
    """Reorder a candidate pool by coordinate-conditioned score.

    Returns (ordered_rows, layers). `ordered_rows` is always a permutation of
    `rows`; in 'off' and 'shadow' modes it IS `rows` unchanged. `layers` is a
    per-row breakdown ALIGNED TO THE RETURNED ORDER — layers[i] describes
    ordered_rows[i] (the incoming position survives inside the 'fused'
    feature value). None in 'off' mode where nothing was computed.
    """
    rows = list(rows)
    if config.mode == 'off' or not rows:
        return rows, None

    if now is None:
        # Resolved once per call, not per row — recency decay across one
        # pool must share a single reference instant anyway.
        now = datetime.now(UTC)
    coefficients = config.coefficients_for(context.tool)
    pool_size = len(rows)
    scored = []
    for position, row in enumerate(rows):
        features = extract_features(
            row, position=position, pool_size=pool_size,
            context=context, now=now,
        )
        # The ROUNDED score is the canonical sort key: the logged layer and
        # the live ordering must agree exactly so offline reconstruction of
        # this sort from the query log is faithful. Sub-1e-6 gaps are noise;
        # resolving them by incoming order is the stable choice anyway.
        score = round(score_features(features, coefficients), 6)
        layer = {'features': features, 'score': score}
        scored.append((score, position, row, layer))

    if config.mode == 'on':
        # Stable on the incoming order: equal scores keep their fused rank.
        scored.sort(key=lambda item: (-item[0], item[1]))
    return (
        [row for _score, _position, row, _layer in scored],
        [layer for _score, _position, _row, layer in scored],
    )
