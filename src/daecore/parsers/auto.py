"""Universal parser — auto-detects markdown shape and dispatches to a per-shape extractor.

The detector classifies each file's shape from its raw text and dispatches to
the matching per-shape extractor in `builtin.py`
(`parse_dated_entries` / `parse_dated_incidents` / `parse_sections` /
`parse_titled_sections`, plus `parse_jsonl_records_outcome` /
`parse_csv_records_outcome` / `parse_json_document_outcome` /
`parse_plaintext_blocks` by extension).

The current scope is shape detection plus dispatch to the existing regex
extractors. Future extractors can replace the regex implementation behind the
same dispatcher contract.
"""
from __future__ import annotations

import hashlib
import logging
import re
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from daecore.document_formats import (
    DOCUMENT_EXTRACTION_SUFFIXES,
    MARKDOWN_DOCUMENT_SUFFIXES,
    PLAINTEXT_DOCUMENT_SUFFIXES,
)
from daecore.documents.publication import document_is_sealed
from daecore.file_read import lexical_path
from daecore.input_budget import DocumentLimitExceeded, bounded_parse, charge
from daecore.parsers import (
    ChunkDict,
    ExtractionOutcome,
    ParseDisposition,
    builtin,
    held_source_text,
    register,
    resolve_source_path,
    source_text_overrides,
)
from daecore.source_capture import capture_source

# Text documents are read whole by their extractors, so the one read that hashes
# them is kept and becomes the document text an index stores. Record files
# (JSON, JSON Lines, CSV, logs) are hashed in bounded blocks and parsed from disk.
TEXT_DOCUMENT_SUFFIXES: frozenset[str] = frozenset(
    MARKDOWN_DOCUMENT_SUFFIXES | PLAINTEXT_DOCUMENT_SUFFIXES
)

logger = logging.getLogger(__name__)

Shape = Literal[
    'dated_entries', 'dated_incidents', 'titled_sections', 'sections',
    'jsonl_records', 'csv_records', 'json_document', 'plaintext_blocks', 'unknown',
]

# Confidence bands by the top-2 RELATIVE detection margin (see `detect_shape`):
# CONFIDENT (margin ≥ τ_high), LOW (τ_low ≤ margin < τ_high), and ABSTAIN
# (below τ_low, or no signal → `unknown`, routed to the safe superset).
Band = Literal['CONFIDENT', 'LOW', 'ABSTAIN']

# `sections` is the safe-superset shape an ABSTAIN file dispatches to: its
# extractor (`parse_sections` → `_build_section_chunks` →
# `_split_long_body`) splits any over-cap body into `part N/M` chunks, so it
# never emits an oversized blob. This is already `parse_auto_outcome`'s `else`-branch
# fallback for `unknown`, so routing ABSTAIN here is no behaviour change.
SAFE_SUPERSET_SHAPE: Shape = 'sections'


@dataclass(frozen=True)
class ShapeVerdict:
    """Confidence-bearing, operator-reviewable result of shape detection.

    `shape` is the verbatim argmax (including `unknown`) and dispatch reads it
    exactly where it read the bare `Shape` before. The remaining fields are
    structural provenance that rides in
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


@dataclass(frozen=True)
class ParseOutcome:
    """Evidence-bearing admission result for one parser input."""

    chunks: list[ChunkDict]
    verdict: ShapeVerdict
    disposition: ParseDisposition
    reason: str
    input_content_hash: str | None
    input_bytes: int | None
    records_seen: int = 0
    records_emitted: int = 0
    skipped_records: int = 0
    malformed_records: int = 0
    # The decoded text every extractor read, for a text document; None for a
    # record file. Content-bearing, so it never enters ``to_dict``.
    input_text: str | None = None
    extraction: dict | None = None

    def to_dict(self) -> dict[str, Any]:
        """Content-free operational projection for indexing results/logs."""
        return {
            'disposition': self.disposition,
            'reason': self.reason,
            'input_content_hash': self.input_content_hash,
            'input_bytes': self.input_bytes,
            'shape': self.verdict.shape,
            'band': self.verdict.band,
            'records_seen': self.records_seen,
            'records_emitted': self.records_emitted,
            'skipped_records': self.skipped_records,
            'malformed_records': self.malformed_records,
            **({'extraction': {key: value for key, value in self.extraction.items() if key != 'sections'}}
               if self.extraction is not None else {}),
        }

# Shape detection scores independent graded signals over a widened 32 KB head
# so structure below a large preamble is not missed by the former 8 KB window.
# The argmax shape wins; the top-2 RELATIVE margin is the confidence.
# This replaces the older ordered first-match chain, which matched a broad shape
# (sections) before its more specific one. NOTE: a compacted archive is detected
# by labelled-bullet DENSITY + its `## Archived` group header (near the top), NOT
# by the window size — its only `## date - Title` header can sit past 32 KB.
_HEAD_BYTES = 32768


@dataclass(frozen=True)
class _InputInspection:
    head: str
    sha256: str
    byte_count: int
    data: bytes | None = None


def _inspect_input(filepath: Path, *, retain: bool, copy_to=None, root=None) -> _InputInspection:
    """Hash an input, retaining its detector head and, for a text document, its bytes.

    A record file is hashed with bounded memory. A text document's extractor
    reads the whole file anyway, so its bytes are kept for that one read.
    """
    limit = builtin.JSON_MAX_INPUT_BYTES if filepath.suffix.lower() == '.json' else None
    if filepath.suffix.lower() in DOCUMENT_EXTRACTION_SUFFIXES:
        from daecore.input_budget import document_input_limit

        limit = document_input_limit(filepath.suffix)
    capture = capture_source(resolve_source_path(filepath), root=root, retain=retain, destination=copy_to,
                             max_bytes=limit)
    return _InputInspection(
        head=capture.head.decode('utf-8', errors='replace'),
        sha256=capture.sha256,
        byte_count=capture.size,
        data=capture.data,
    )


@contextmanager
def _input_snapshot(filepath: Path, repo_root: Path):
    """One hashed input for detection and extraction, with bounded copy memory.

    Text bytes are already retained for their whole-file extractors. Record
    files use a leased disk copy unless the caller supplied a frozen build
    input. The work collector can remove a released copy after process death
    or failed immediate cleanup.
    """
    retain = Path(filepath).suffix.lower() in TEXT_DOCUMENT_SUFFIXES
    logical = lexical_path(filepath)
    if retain or resolve_source_path(filepath) != logical:
        yield _inspect_input(filepath, retain=retain,
                             root=repo_root if resolve_source_path(filepath) == logical else None)
        return
    from daecore.paths import home
    from daecore.work import WorkArea

    with WorkArea(home()).allocate('parser-input', reason='parser input copy is no longer in use') as work:
        with work.payload.open('xb') as target:
            inspection = _inspect_input(filepath, retain=False, copy_to=target, root=repo_root)
        with source_text_overrides({logical: work.payload}):
            yield inspection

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
    # Match the entry extractor's stripped-line grammar. A date heading with
    # prose alone is a section; routing it to the bullet extractor loses it.
    has_entry_bullet = any(line.strip().startswith('- ') for line in head.splitlines())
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
    structural_h2 = n_group + (n_date_only if has_entry_bullet else 0) + (n_incident_hdr if is_incident else 0)
    n_generic_h2 = max(0, n_h2 - structural_h2)
    titled = has_fm or fn_date

    scores: dict[Shape, float] = {
        'dated_incidents': (2.0 * n_bold + 3.0 * n_incident_hdr + 3.0 * n_group) if is_incident else 0.0,
        'dated_entries': (2.0 * n_lesson + 2.0 * n_dated_label + 1.0 * n_date_only) if has_entry_bullet else 0.0,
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
    low-margin floor (or when no signal fires) the verdict ABSTAINs — `parse_auto_outcome`
    then routes to the safe-superset `sections` extractor and flags loud, never a
    silent mis-chunk. `.shape` is the dispatch contract; the rest rides in
    `parser_trace` (parity-safe: never embedded / FTS / BM25-scored).
    """
    suffix = path.suffix.lower()
    if suffix in ('.jsonl', '.ndjson'):
        return ShapeVerdict('jsonl_records', 'CONFIDENT', score=1.0, evidence=(f'ext:{suffix}',))
    if suffix == '.csv':
        return ShapeVerdict('csv_records', 'CONFIDENT', score=1.0, evidence=('ext:.csv',))
    if suffix == '.json':
        return ShapeVerdict('json_document', 'CONFIDENT', score=1.0, evidence=('ext:.json',))
    if suffix in PLAINTEXT_DOCUMENT_SUFFIXES or suffix == '.log':
        return ShapeVerdict(
            'plaintext_blocks',
            'CONFIDENT',
            score=1.0,
            evidence=(f'ext:{suffix}',),
        )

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


def _list_extraction(chunks: list[ChunkDict]) -> ExtractionOutcome:
    if chunks:
        return ExtractionOutcome(chunks, 'parsed', 'chunks_emitted')
    return ExtractionOutcome([], 'empty', 'no_indexable_content')


def _extract_for_verdict(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
    verdict: ShapeVerdict,
) -> ExtractionOutcome:
    """Dispatch one supported shape while retaining extractor diagnostics."""
    shape = verdict.shape
    if shape == 'dated_entries':
        return _list_extraction(
            builtin.parse_dated_entries(filepath, source_name, options, repo_root)
        )
    if shape == 'dated_incidents':
        return _list_extraction(
            builtin.parse_dated_incidents(filepath, source_name, options, repo_root)
        )
    if shape == 'titled_sections':
        return _list_extraction(
            builtin.parse_titled_sections(filepath, source_name, options, repo_root)
        )
    if shape == 'sections':
        return _list_extraction(
            builtin.parse_sections(filepath, source_name, options, repo_root)
        )
    if shape == 'jsonl_records':
        return builtin.parse_jsonl_records_outcome(
            filepath, source_name, options, repo_root,
        )
    if shape == 'csv_records':
        return builtin.parse_csv_records_outcome(
            filepath, source_name, options, repo_root,
        )
    if shape == 'json_document':
        return builtin.parse_json_document_outcome(
            filepath, source_name, options, repo_root,
        )
    if shape == 'plaintext_blocks':
        return _list_extraction(
            builtin.parse_plaintext_blocks(filepath, source_name, options, repo_root)
        )
    # ABSTAIN routes to the existing safe Markdown superset.
    return _list_extraction(
        builtin.parse_sections(filepath, source_name, options, repo_root)
    )


@register('auto')
@bounded_parse
def parse_auto_outcome(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> ParseOutcome:
    """Auto-detect and parse one file with explicit zero-chunk evidence.

    Input hashing streams the admitted bytes, so even a rejected size-bound
    file has a stable identity without requiring whole-file materialization.
    A file over its own limit is unsupported and yields no partial text.
    """
    try:
        with _input_snapshot(filepath, repo_root) as inspection:
            try:
                return _parse_inspected(filepath, source_name, options, repo_root, inspection)
            except DocumentLimitExceeded as exc:
                return ParseOutcome([], ShapeVerdict('unknown', 'ABSTAIN'), 'unsupported', exc.reason,
                                    inspection.sha256, inspection.byte_count)
    except DocumentLimitExceeded as exc:
        return ParseOutcome([], ShapeVerdict('unknown', 'ABSTAIN'), 'unsupported', exc.reason, None, None)
    except UnicodeError:
        return ParseOutcome([], ShapeVerdict('unknown', 'ABSTAIN'), 'malformed',
                            'invalid_unicode', None, None, malformed_records=1)
    except OSError:
        verdict = ShapeVerdict(
            'unknown',
            'ABSTAIN',
            score=0.0,
            margin=0.0,
            evidence=('input_unreadable',),
        )
        return ParseOutcome(
            [], verdict, 'unreadable', 'input_unreadable', None, None,
        )


@bounded_parse
def parse_auto_capture(
    filepath: Path,
    data: bytes,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> ParseOutcome:
    """Parse bytes a caller already captured from the text document at ``filepath``.

    The file is not read again: text extractors read the held capture, so a
    caller that bounded its own read keeps that bound through parsing.
    """
    if Path(filepath).suffix.lower() not in TEXT_DOCUMENT_SUFFIXES:
        raise ValueError(f'{filepath} is not a text document; parse it from its file')
    charge(allocation=len(data) * 12)
    inspection = _InputInspection(
        head=data[:_HEAD_BYTES].decode('utf-8', errors='replace'),
        sha256=hashlib.sha256(data).hexdigest(),
        byte_count=len(data),
        data=data,
    )
    return _parse_inspected(filepath, source_name, options, repo_root, inspection)


def _parse_inspected(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
    inspection: _InputInspection,
) -> ParseOutcome:
    """Extract while the caller holds the bytes that supplied this fingerprint."""
    document = None
    data = inspection.data
    if filepath.suffix.lower() in DOCUMENT_EXTRACTION_SUFFIXES:
        from daecore.parsers import extract_source_document

        document = extract_source_document(filepath, sha256=inspection.sha256)
        verdict = ShapeVerdict('sections', 'CONFIDENT', score=1.0, evidence=('native_text_projection',))
        if document.disposition != 'parsed':
            return ParseOutcome([], verdict, document.disposition, document.reason, inspection.sha256,
                                inspection.byte_count, extraction=document.extraction)
        data = document.text.encode('utf-8')
        charge(allocation=len(data) * 8, work=len(data))
    else:
        if inspection.head.lstrip().startswith(('%PDF-', 'PK\x03\x04')) or '\x00' in inspection.head:
            return ParseOutcome([], ShapeVerdict('unknown', 'ABSTAIN'), 'unsupported',
                                'binary_or_mismatched_document_format', inspection.sha256, inspection.byte_count)
        verdict = detect_shape(filepath, inspection.head)
    shape = verdict.shape
    if inspection.byte_count == 0:
        return ParseOutcome(
            [],
            verdict,
            'empty',
            'empty_input',
            inspection.sha256,
            inspection.byte_count,
        )

    if data is not None:
        with held_source_text(filepath, data) as input_text:
            extraction = _extract_for_verdict(
                filepath, source_name, options, repo_root, verdict,
            )
    else:
        extraction = _extract_for_verdict(
            filepath, source_name, options, repo_root, verdict,
        )
        input_text = None
    chunks = extraction.chunks

    # Fail-loud: an admitted file chunked under a non-confident verdict is
    # surfaced immediately (operator-reviewable), never silently. The durable
    # surface is doctor's source-quality band arm (reads parser_trace.band);
    # this log is the index-time mirror. Under an active live region the
    # term log bridge aggregates these into one count line so a large corpus
    # cannot flood the interactive transcript; non-TTY runs keep every line.
    if verdict.band != 'CONFIDENT':
        logger.warning(
            'shape-detection %s for %s -> dispatched %r (evidence=%s)',
            verdict.band, filepath, shape, ','.join(verdict.evidence) or '-',
            extra={
                'live_aggregate': 'shape-detection non-confident files',
                'live_aggregate_hint': 'per-file detail via `daecore doctor`',
            },
        )

    # Structural provenance is owned directly by the sole parser. It is not an
    # enrichment plugin: shape identity feeds deterministic facet stamping,
    # while score/evidence make uncertain dispatch inspectable. The trace is
    # never embedded, FTS-indexed, or BM25-scored.
    suffix = filepath.suffix.lower()
    document_sealed = (
        document_is_sealed(inspection.head, markdown=suffix in MARKDOWN_DOCUMENT_SUFFIXES,
                           complete_input=inspection.byte_count <= _HEAD_BYTES)
        if suffix in MARKDOWN_DOCUMENT_SUFFIXES | PLAINTEXT_DOCUMENT_SUFFIXES else False
    )
    source_locations = (
        {'## ' + item['projection_heading']: item['location'] for item in document.extraction['sections']}
        if document is not None else {}
    )
    for chunk in chunks:
        metadata = chunk.get('metadata')
        if not isinstance(metadata, dict):
            metadata = {}
        metadata['parser_trace'] = {
            'parser': 'auto',
            'base_shape': shape,
            'band': verdict.band,
            'score': verdict.score,
            'margin': verdict.margin,
            'runner_up': verdict.runner_up,
            'evidence': list(verdict.evidence),
            'document_sealed': document_sealed,
        }
        chunk['metadata'] = metadata
        if document is not None:
            section = chunk.get('section_path') or ''
            location = source_locations.get(section)
            if location is None:
                # Authored headings may end in the same text as a split suffix.
                location = source_locations.get(re.sub(r' \(part \d+/\d+\)$', '', section))
            if location is None:
                raise ValueError('document passage lost its source section')
            metadata['source_document'] = {
                'format': document.extraction['format'], 'class': 'native_text',
                'provider': document.extraction['provider'], 'input_sha256': inspection.sha256,
                'locations': [location], 'omissions': document.extraction['omissions'],
            }
    return ParseOutcome(
        chunks=chunks,
        verdict=verdict,
        disposition=extraction.disposition,
        reason=document.reason if document is not None else extraction.reason,
        input_content_hash=inspection.sha256,
        input_bytes=inspection.byte_count,
        records_seen=extraction.records_seen,
        records_emitted=extraction.records_emitted,
        skipped_records=extraction.skipped_records,
        malformed_records=extraction.malformed_records,
        input_text=input_text,
        extraction=document.extraction if document is not None else None,
    )

