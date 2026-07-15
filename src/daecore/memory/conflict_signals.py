"""Multi-signal conflict detection for generated memory.

Detectors vote with category-max aggregation: multiple lexical-directional
signals count once, while distinct evidence categories add together. The
semantic detector is optional; without an embedder the lexical, numeric, and
lifecycle signals still run.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from daecore.memory.policy import (
    CONFLICT_FLAG_THRESHOLD,
    CONFLICT_MIN_SHARED_TERMS,
    CONFLICT_SIGNAL_WEIGHTS,
    SEMANTIC_DIVERGENCE_COSINE_THRESHOLD,
)
from daecore.memory.schema import MemoryRecord, origin_workspaces

_WORD_RE = re.compile(r'[\w./\-]+', re.UNICODE)

_STOPWORDS = frozenset({
    'the', 'a', 'an', 'to', 'for', 'after', 'before', 'can', 'be',
    'is', 'are', 'on', 'in', 'of', 'and', 'or', 'with', 'use',
    'this', 'that', 'these', 'those', 'it', 'as', 'at', 'by', 'from',
})

_NEGATION_RE = re.compile(
    r"\b("
    r"not|never|cannot|can't|dont|don't|"
    r"avoid|reject|rejects|rejected|"
    r"forbid|forbids|forbidden|"
    r"disallow|disallows|disallowed|"
    r"must\s+not|should\s+not|do\s+not"
    r")\b",
    re.IGNORECASE,
)

_ANTONYM_PAIRS: tuple[tuple[str, str], ...] = (
    ('must use', 'must not use'),
    ('should use', 'should not use'),
    ('can rely', 'cannot rely'),
    ('is enough', 'not enough'),
    ('always', 'never'),
    ('enable', 'disable'),
    ('enabled', 'disabled'),
    ('allow', 'forbid'),
    ('allow', 'disallow'),
    ('allow', 'deny'),
    ('grant', 'revoke'),
    ('require', 'optional'),
    ('required', 'optional'),
    ('prefer', 'avoid'),
    ('include', 'exclude'),
    ('add', 'remove'),
    ('start', 'stop'),
    ('open', 'close'),
    ('connect', 'disconnect'),
    ('mount', 'unmount'),
    ('lock', 'unlock'),
)

_ANTONYM_LOOKUP: tuple[tuple[re.Pattern[str], re.Pattern[str], str, str], ...] = tuple(
    (
        re.compile(r'\b' + re.escape(positive) + r'\b', re.IGNORECASE),
        re.compile(r'\b' + re.escape(negative) + r'\b', re.IGNORECASE),
        positive,
        negative,
    )
    for positive, negative in _ANTONYM_PAIRS
)

_SUPERSESSION_RE = re.compile(
    r'\b('
    r'deprecated|no\s+longer|legacy|removed\s+in|removed\s+from|'
    r'old\s+approach|superseded\s+by|replaced\s+by|obsolete|outdated'
    r')\b',
    re.IGNORECASE,
)

_NUMERIC_RE = re.compile(
    r'\b([A-Za-z][\w\-]{1,40})\s*(?:[=:]|\bis\b|\bto\b)\s*'
    r'([+-]?\d+(?:\.\d+)?)\s*'
    r'([A-Za-z%]{0,8})\b',
    re.IGNORECASE,
)


class _EmbedderLike(Protocol):
    def embed(
        self,
        texts: Sequence[str],
        batch_size: int = ...,
        parallel: int = ...,
    ) -> Iterable[Sequence[float]]: ...


@dataclass(frozen=True)
class ConflictSignal:
    name: str
    category: str
    weight: float
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            'name': self.name,
            'category': self.category,
            'weight': round(self.weight, 6),
            'evidence': dict(self.evidence),
        }


@dataclass(frozen=True)
class ConflictReport:
    flagged: bool
    score: float
    signals: tuple[ConflictSignal, ...]
    cosine: float | None
    threshold: float

    def to_dict(self) -> dict[str, Any]:
        return {
            'flagged': self.flagged,
            'score': round(self.score, 6),
            'threshold': round(self.threshold, 6),
            'cosine': round(self.cosine, 6) if self.cosine is not None else None,
            'signals': [signal.to_dict() for signal in self.signals],
            'category_contributions': {
                category: round(weight, 6)
                for category, weight in _category_contributions(self.signals).items()
            },
        }


def tokens(text: str) -> set[str]:
    return {
        match.lower()
        for match in _WORD_RE.findall(text or '')
        if len(match) > 2 and match.lower() not in _STOPWORDS
    }


def shared_terms(left: MemoryRecord, right: MemoryRecord) -> set[str]:
    return tokens(left.content) & tokens(right.content)


def _negation_asymmetry(
    left: MemoryRecord,
    right: MemoryRecord,
    ctx: dict[str, Any],
) -> ConflictSignal | None:
    if len(ctx['shared']) < CONFLICT_MIN_SHARED_TERMS:
        return None
    left_match = _NEGATION_RE.search(left.content)
    right_match = _NEGATION_RE.search(right.content)
    # Identical content needs no separate guard: equal text yields equal
    # negation-match truthiness, so the asymmetry check above already returns.
    if bool(left_match) == bool(right_match):
        return None
    return ConflictSignal(
        name='negation_asymmetry',
        category='lexical_directional',
        weight=CONFLICT_SIGNAL_WEIGHTS['negation_asymmetry'],
        evidence={
            'negated_side': 'left' if left_match else 'right',
            'marker': (left_match or right_match).group(1).lower(),
            'shared_term_count': len(ctx['shared']),
        },
    )


def _antonym_pair(
    left: MemoryRecord,
    right: MemoryRecord,
    ctx: dict[str, Any],
) -> ConflictSignal | None:
    text_a = left.content
    text_b = right.content
    for pos_re, neg_re, pos_str, neg_str in _ANTONYM_LOOKUP:
        a_pos, a_neg = pos_re.search(text_a), neg_re.search(text_a)
        b_pos, b_neg = pos_re.search(text_b), neg_re.search(text_b)
        a_only_pos = bool(a_pos) and not a_neg
        a_only_neg = bool(a_neg) and not a_pos
        b_only_pos = bool(b_pos) and not b_neg
        b_only_neg = bool(b_neg) and not b_pos
        if (a_only_pos and b_only_neg) or (a_only_neg and b_only_pos):
            return ConflictSignal(
                name='antonym_pair',
                category='lexical_directional',
                weight=CONFLICT_SIGNAL_WEIGHTS['antonym_pair'],
                evidence={
                    'positive_phrase': pos_str,
                    'negative_phrase': neg_str,
                    'left_polarity': 'positive' if a_only_pos else 'negative',
                    'right_polarity': 'positive' if b_only_pos else 'negative',
                },
            )
    return None


def _semantic_divergence(
    left: MemoryRecord,
    right: MemoryRecord,
    ctx: dict[str, Any],
) -> ConflictSignal | None:
    if ctx.get('cosine') is None:
        return None
    if len(ctx['shared']) < CONFLICT_MIN_SHARED_TERMS:
        return None
    cosine = float(ctx['cosine'])
    if cosine >= SEMANTIC_DIVERGENCE_COSINE_THRESHOLD:
        return None
    return ConflictSignal(
        name='semantic_divergence',
        category='semantic',
        weight=CONFLICT_SIGNAL_WEIGHTS['semantic_divergence'],
        evidence={
            'cosine': round(cosine, 6),
            'cosine_threshold': SEMANTIC_DIVERGENCE_COSINE_THRESHOLD,
            'shared_term_count': len(ctx['shared']),
        },
    )


def _numeric_disagreement(
    left: MemoryRecord,
    right: MemoryRecord,
    ctx: dict[str, Any],
) -> ConflictSignal | None:
    left_pairs = _extract_numeric_pairs(left.content)
    right_pairs = _extract_numeric_pairs(right.content)
    if not left_pairs or not right_pairs:
        return None
    for key, (left_value, left_unit) in sorted(left_pairs.items()):
        if key not in right_pairs:
            continue
        right_value, right_unit = right_pairs[key]
        if left_unit != right_unit or left_value == right_value:
            continue
        return ConflictSignal(
            name='numeric_disagreement',
            category='quantitative',
            weight=CONFLICT_SIGNAL_WEIGHTS['numeric_disagreement'],
            evidence={
                'key': key,
                'left_value': left_value,
                'right_value': right_value,
                'unit': left_unit or None,
            },
        )
    return None


def _supersession_marker(
    left: MemoryRecord,
    right: MemoryRecord,
    ctx: dict[str, Any],
) -> ConflictSignal | None:
    if len(ctx['shared']) < CONFLICT_MIN_SHARED_TERMS:
        return None
    left_match = _SUPERSESSION_RE.search(left.content)
    right_match = _SUPERSESSION_RE.search(right.content)
    if bool(left_match) == bool(right_match):
        return None
    marker = (left_match or right_match).group(1).lower().strip()
    return ConflictSignal(
        name='supersession_marker',
        category='lifecycle',
        weight=CONFLICT_SIGNAL_WEIGHTS['supersession_marker'],
        evidence={
            'marker_side': 'left' if left_match else 'right',
            'marker': re.sub(r'\s+', ' ', marker),
            'shared_term_count': len(ctx['shared']),
        },
    )


_DETECTORS: tuple = (
    _negation_asymmetry,
    _antonym_pair,
    _semantic_divergence,
    _numeric_disagreement,
    _supersession_marker,
)


def evaluate_conflict(
    left: MemoryRecord,
    right: MemoryRecord,
    *,
    cosine: float | None = None,
    threshold: float = CONFLICT_FLAG_THRESHOLD,
) -> ConflictReport:
    # Records attributed to DISJOINT workspace origin-sets are parallel
    # truths about different codebases, not a conflict; unattributed records
    # conflict with anything (no identity to separate them). Disjointness is
    # decided over the FULL origin set (primary + corroborations) — a shared
    # record whose primary attribution is A but that B corroborated genuinely
    # coexists with B-local records, so a B-local contradiction against it is
    # a real conflict, not a parallel truth.
    left_origins = origin_workspaces(left) - {None}
    right_origins = origin_workspaces(right) - {None}
    if left_origins and right_origins and not (left_origins & right_origins):
        return ConflictReport(
            flagged=False,
            score=0.0,
            signals=(),
            cosine=cosine,
            threshold=threshold,
        )
    ctx = {
        'shared': shared_terms(left, right),
        'cosine': cosine,
    }
    signals: list[ConflictSignal] = []
    for detector in _DETECTORS:
        signal = detector(left, right, ctx)
        if signal is not None:
            signals.append(signal)
    signals.sort(key=lambda s: (-s.weight, s.name))
    score = sum(_category_contributions(signals).values())
    return ConflictReport(
        flagged=score >= threshold,
        score=score,
        signals=tuple(signals),
        cosine=cosine,
        threshold=threshold,
    )


def _category_contributions(signals: Iterable[ConflictSignal]) -> dict[str, float]:
    contributions: dict[str, float] = {}
    for signal in signals:
        contributions[signal.category] = max(contributions.get(signal.category, 0.0), signal.weight)
    return contributions


def cosine_similarity(left_vec: Sequence[float], right_vec: Sequence[float]) -> float:
    if not left_vec or not right_vec:
        return 0.0
    if len(left_vec) != len(right_vec):
        raise ValueError(
            f'Embedding length mismatch: {len(left_vec)} vs {len(right_vec)}'
        )
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(left_vec, right_vec, strict=True):
        a_f = float(a)
        b_f = float(b)
        dot += a_f * b_f
        norm_a += a_f * a_f
        norm_b += b_f * b_f
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / ((norm_a ** 0.5) * (norm_b ** 0.5))


def embed_records(
    records: Sequence[MemoryRecord],
    embedder: _EmbedderLike,
) -> dict[str, list[float]]:
    if not records:
        return {}
    texts = [record.content for record in records]
    vectors: dict[str, list[float]] = {}
    # parallel=None → in-process. The batch_size cap (== len or 32) keeps
    # len(texts) >= batch_size, so fastembed would otherwise always spawn a
    # worker — which can't see a runtime-registered custom encoder (gte) and
    # would raise "not supported". A single worker gives no parallelism anyway.
    iterator = embedder.embed(texts, batch_size=max(1, min(len(texts), 32)), parallel=None)
    # strict: a short embed batch must fail loudly — silent truncation here
    # would drop tail records' vectors and skew conflict scoring invisibly.
    for record, vector in zip(records, iterator, strict=True):
        vectors[record.id] = list(vector)
    return vectors


def _extract_numeric_pairs(text: str) -> dict[str, tuple[float, str]]:
    pairs: dict[str, tuple[float, str]] = {}
    for match in _NUMERIC_RE.finditer(text or ''):
        key = match.group(1).lower()
        if key in _STOPWORDS or len(key) <= 2:
            continue
        try:
            value = float(match.group(2))
        except ValueError:
            continue
        unit = (match.group(3) or '').lower()
        pairs.setdefault(key, (value, unit))
    return pairs
