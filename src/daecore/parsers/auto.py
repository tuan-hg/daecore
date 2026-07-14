"""Universal parser — auto-detects markdown shape and dispatches to a per-shape extractor.

`auto` is the only parser a daecore.toml source names; the `parser =` key is
otherwise inert. The detector classifies each file's shape from its raw text
and dispatches to the matching per-shape extractor in `builtin.py`
(`parse_dated_entries` / `parse_dated_incidents` / `parse_sections` /
`parse_titled_sections`, plus `parse_jsonl_records` / `parse_plaintext_blocks`
by extension).

The current scope is shape detection plus dispatch to the existing regex
extractors. Future extractors can replace the regex implementation behind the
same dispatcher contract.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from daecore.parsers import (
    ChunkDict,
    builtin,
    induced_rules,
    read_source_text,
    register,
)

logger = logging.getLogger(__name__)

Shape = Literal[
    'dated_entries', 'dated_incidents', 'titled_sections', 'sections',
    'jsonl_records', 'plaintext_blocks', 'unknown',
]

# Confidence bands by the top-2 RELATIVE detection margin (see `detect_shape`):
# CONFIDENT (margin ≥ τ_high), LOW (τ_low ≤ margin < τ_high), and ABSTAIN
# (below τ_low, or no signal → `unknown`, routed to the safe superset).
Band = Literal['CONFIDENT', 'LOW', 'ABSTAIN']

# `sections` is the safe-superset shape an ABSTAIN file dispatches to: its
# extractor (`parse_sections` → `_build_section_chunks` →
# `_split_long_body`) splits any over-cap body into `part N/M` chunks, so it
# never emits an oversized blob. This is already `parse_auto`'s `else`-branch
# fallback for `unknown`, so routing ABSTAIN here is no behaviour change.
SAFE_SUPERSET_SHAPE: Shape = 'sections'


@dataclass(frozen=True)
class ShapeVerdict:
    """Confidence-bearing, operator-reviewable result of shape detection.

    `shape` is the verbatim argmax (including `unknown`) — dispatch reads it
    exactly where it read the bare `Shape` before, and `induced_rules` keys
    `base_shape` on it. The remaining fields are provenance that rides in
    `metadata.parser_trace` (parity-safe: never embedded / FTS / BM25-scored).

    `score`/`margin`/`runner_up` carry the weighted-scorer numerics for markdown
    shapes (top score, top-2 relative margin, second-ranked shape). The
    extension-dispatched non-markdown shapes set `score` but leave `margin` /
    `runner_up` None (they skip scoring).
    """

    shape: Shape
    band: Band
    score: float | None = None
    margin: float | None = None
    runner_up: Shape | None = None
    evidence: tuple[str, ...] = field(default_factory=tuple)

# Shape detection scores independent graded signals over a widened 32 KB head
# (catches structure below a large preamble — the G1 case — vs the old 8 KB
# window). The argmax shape wins; the top-2 RELATIVE margin is the confidence.
# This replaces the older ordered first-match chain, which matched a broad shape
# (sections) before its more specific one. NOTE: a compacted archive is detected
# by labelled-bullet DENSITY + its `## Archived` group header (near the top), NOT
# by the window size — its only `## date - Title` header can sit past 32 KB.
_HEAD_BYTES = 32768

# Signal patterns. Bullet patterns are indent-tolerant (`^\s*-`) so nested /
# indented incident bullets are not missed. `_INCIDENT_HEADER` mirrors the
# `parse_dated_incidents` extractor's header grammar EXACTLY — an optional
# leading decoration dash, then an ISO date, with the separator/title optional —
# so the detector never routes a header the extractor can parse (dash-first or
# no-separator) to the wrong shape. The bold-label-bullet gate (`is_incident`),
# NOT the header separator, is what distinguishes an incident log from a
# date-only lessons header (the latter has no `- **Label:**` bullets).
_FRONTMATTER = re.compile(r'\A(---|\+\+\+)[ \t]*\r?\n')           # leading YAML / TOML fence
_FILENAME_DATE = re.compile(r'^\d{4}-\d{2}-\d{2}')
_H2 = re.compile(r'^## ', re.M)
_INCIDENT_HEADER = re.compile(r'^## [-–—]?\s*\d{4}-\d{2}-\d{2}', re.M)
_GROUP_HEADER = re.compile(r'^## Archived \d{4}-\d{2}-\d{2}\s*\(', re.M)
_DATE_ONLY_HEADER = re.compile(r'^## \d{4}-\d{2}-\d{2}\s*$', re.M)
_BOLD_LABEL_BULLET = re.compile(r'^\s*- \*\*[^*]+:\*\*', re.M)    # incident bullet (the spine)
_LESSON_BULLET = re.compile(r'^\s*- (?:TRAP|PATTERN|REVIEW_PATTERN)\b', re.M)
_DATED_LABEL_BULLET = re.compile(r'^\s*- [A-Z][A-Z0-9_]*\s*\(\d{4}-\d{2}-\d{2}\)', re.M)

# Confidence bands operate on the top-2 RELATIVE margin (top1-top2)/top1, so the
# thresholds are scale-invariant across tiny and huge files. Calibrated on the
# eval corpus (eval/parser/) and pinned here as frozen constants that ship with
# the package; re-derive from `shape_metrics` when the corpus changes — never
# hand-tune in isolation.
_TAU_HIGH = 0.18   # margin ≥ τ_high → CONFIDENT
_TAU_LOW = 0.08    # τ_low ≤ margin < τ_high → LOW; below → ABSTAIN


def score_shapes(path: Path, content: str) -> tuple[dict[Shape, float], tuple[str, ...]]:
    """Graded multi-signal score per markdown shape + the fired-signal evidence.

    `dated_incidents` is gated on labelled-bullet DENSITY (the spine): the
    date-title / group headers are bonuses, never sufficient alone — a file with
    incident headers but zero `- **Label:**` bullets is not an incident log (its
    extractor would yield nothing), so it falls through to `sections`.
    """
    head = content[:_HEAD_BYTES]
    n_bold = len(_BOLD_LABEL_BULLET.findall(head))
    n_incident_hdr = len(_INCIDENT_HEADER.findall(head))
    n_group = len(_GROUP_HEADER.findall(head))
    n_lesson = len(_LESSON_BULLET.findall(head))
    n_dated_label = len(_DATED_LABEL_BULLET.findall(head))
    n_date_only = len(_DATE_ONLY_HEADER.findall(head))
    n_h2 = len(_H2.findall(head))
    has_fm = bool(_FRONTMATTER.match(content))
    fn_date = bool(_FILENAME_DATE.match(path.name))

    # An incident log needs labelled-bullet density sitting UNDER a dated/group
    # header. Density alone over-matches a generic doc that merely uses
    # `- **Bold:**` bullets (a rules/ADR file); a date header alone over-matches
    # a doc with a Quick-Reference bullet list up top and a stray dated changelog
    # header midway (e.g. schema-change-policy.md). Requiring a bold bullet AFTER
    # the first header captures both real shapes (incident headers, or an
    # `## Archived` group header) while excluding the unassociated case — whose
    # extractor would yield nothing anyway.
    headers = [m.start() for m in _INCIDENT_HEADER.finditer(head)]
    headers += [m.start() for m in _GROUP_HEADER.finditer(head)]
    first_header = min(headers) if headers else None
    bold_under_header = (
        sum(1 for m in _BOLD_LABEL_BULLET.finditer(head) if m.start() >= first_header)
        if first_header is not None else 0
    )
    is_incident = bold_under_header >= 1
    # `## ` headers that belong to dated/lesson structure are not generic
    # sections; only the remainder counts toward `sections` / `titled_sections`.
    structural_h2 = n_group + n_date_only + (n_incident_hdr if is_incident else 0)
    n_generic_h2 = max(0, n_h2 - structural_h2)
    titled = has_fm or fn_date

    scores: dict[Shape, float] = {
        'dated_incidents': (2.0 * n_bold + 3.0 * n_incident_hdr + 3.0 * n_group) if is_incident else 0.0,
        'dated_entries': 2.0 * n_lesson + 2.0 * n_dated_label + 1.0 * n_date_only,
        'titled_sections': (n_generic_h2 + 5.0 * has_fm + 3.0 * fn_date) if titled else 0.0,
        'sections': n_generic_h2 if not titled else 0.0,
    }

    ev: list[str] = []
    for label, n in (('bold_label', n_bold), ('incident_hdr', n_incident_hdr),
                     ('group_hdr', n_group), ('lesson', n_lesson),
                     ('dated_label', n_dated_label), ('date_hdr', n_date_only),
                     ('h2', n_generic_h2)):
        if n:
            ev.append(f'{label}={n}')
    if has_fm:
        ev.append('frontmatter')
    if fn_date:
        ev.append('filename_date')
    return scores, tuple(ev)


def detect_shape(path: Path, content: str) -> ShapeVerdict:
    """Classify a file's shape from filename + a 32 KB content head.

    Deterministic, no MDAST / embedding. Non-markdown shapes dispatch by
    extension; markdown shapes are scored by `score_shapes` and the argmax wins,
    with the top-2 relative margin setting the confidence band. Below the
    low-margin floor (or when no signal fires) the verdict ABSTAINs — `parse_auto`
    then routes to the safe-superset `sections` extractor and flags loud, never a
    silent mis-chunk. `.shape` is the dispatch contract; the rest rides in
    `parser_trace` (parity-safe: never embedded / FTS / BM25-scored).
    """
    suffix = path.suffix.lower()
    if suffix in ('.jsonl', '.ndjson'):
        return ShapeVerdict('jsonl_records', 'CONFIDENT', score=1.0, evidence=(f'ext:{suffix}',))
    if suffix == '.txt':
        return ShapeVerdict('plaintext_blocks', 'CONFIDENT', score=1.0, evidence=('ext:.txt',))

    scores, evidence = score_shapes(path, content)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_shape, top_score = ranked[0]
    runner_up, runner_score = ranked[1] if len(ranked) > 1 else (None, 0.0)

    if top_score <= 0.0:
        # No signal fired anywhere → honest abstention (e.g. a near-empty stub).
        return ShapeVerdict(
            'unknown', 'ABSTAIN', score=0.0, margin=0.0, runner_up=None,
            evidence=evidence or ('no_shape_signal',),
        )

    margin = (top_score - runner_score) / top_score
    if margin >= _TAU_HIGH:
        shape, band = top_shape, 'CONFIDENT'
    elif margin >= _TAU_LOW:
        shape, band = top_shape, 'LOW'
    else:
        # Genuinely ambiguous: route to the safe-superset and flag loud.
        shape, band = 'unknown', 'ABSTAIN'
    return ShapeVerdict(
        shape, band, score=round(top_score, 3), margin=round(margin, 3),
        runner_up=runner_up if runner_score > 0 else None, evidence=evidence,
    )


@register('auto')
def parse_auto(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> list[ChunkDict]:
    """Auto-detect shape and dispatch to the matching per-shape extractor.

    Empty/unreadable file → empty chunk list (matches existing extractor
    behaviour on OSError / empty content).

    `options` is forwarded verbatim to the dispatched extractor; per-shape
    options that don't apply (e.g. `labels` on a `sections` file) are
    ignored by that extractor.
    """
    try:
        content = read_source_text(filepath)
    except OSError:
        return []
    if not content.strip():
        return []

    verdict = detect_shape(filepath, content)
    shape = verdict.shape

    if shape == 'dated_entries':
        chunks = builtin.parse_dated_entries(filepath, source_name, options, repo_root)
    elif shape == 'dated_incidents':
        chunks = builtin.parse_dated_incidents(filepath, source_name, options, repo_root)
    elif shape == 'titled_sections':
        chunks = builtin.parse_titled_sections(filepath, source_name, options, repo_root)
    elif shape == 'sections':
        chunks = builtin.parse_sections(filepath, source_name, options, repo_root)
    elif shape == 'jsonl_records':
        chunks = builtin.parse_jsonl_records(filepath, source_name, options, repo_root)
    elif shape == 'plaintext_blocks':
        chunks = builtin.parse_plaintext_blocks(filepath, source_name, options, repo_root)
    else:
        # ABSTAIN (verdict.shape == 'unknown'): no shape signal fired. Dispatch
        # to the safe-superset `sections` extractor — it splits any over-cap
        # body into `part N/M` chunks, so it never emits an oversized blob, and
        # this is a strictly better outcome than dropping the file. The verdict
        # records band=ABSTAIN so doctor + the loud log below surface it.
        chunks = builtin.parse_sections(
            filepath, source_name, options, repo_root,
        )

    # Fail-loud: an admitted file chunked under a non-confident verdict is
    # surfaced immediately (operator-reviewable), never silently. The durable
    # surface is doctor's source-quality band arm (reads parser_trace.band);
    # this log is the index-time mirror.
    if verdict.band != 'CONFIDENT':
        logger.warning(
            'shape-detection %s for %s -> dispatched %r (evidence=%s)',
            verdict.band, filepath, shape, ','.join(verdict.evidence) or '-',
        )

    # Induced-rule application layer: read `.daecore/induced-rules.json` and enrich
    # chunks with rule-extracted fields + `parser_trace` provenance. Parity
    # is preserved by construction when the sidecar is missing — the loader
    # returns an empty LoadedRules and `apply` adds only parser_trace, which
    # downstream storage ignores unless it explicitly reads the key. The
    # detection verdict rides in the same parser_trace (parity-safe).
    loaded = induced_rules.load_sidecar(repo_root)
    induced_rules.apply(
        chunks,
        loaded,
        base_shape=shape,
        source_name=source_name,
        parser_name='auto',
        verdict=verdict,
    )
    return chunks
