"""Universal parser — auto-detects markdown shape and dispatches to a per-shape extractor.

`parser = "auto"` in daecore.toml routes here. The agent-facing UX win: users no
longer pick `bullet_lessons` / `bullet_errors` / `markdown_section` /
`markdown_h1_h2` per source. The detector classifies each file's shape from
its raw text and dispatches to the per-shape extractor.

The current scope is shape detection plus dispatch to the existing regex
extractors in `builtin.py`. Each dispatch path produces byte-identical
ChunkDict output to the corresponding named parser. Future extractors can
replace the regex implementation behind the same dispatcher contract.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from daecore.parsers import ChunkDict, builtin, induced_rules, register

logger = logging.getLogger(__name__)

Shape = Literal[
    'dated_entries', 'dated_incidents', 'titled_sections', 'sections',
    'jsonl_records', 'plaintext_blocks', 'unknown',
]

# Confidence bands by detection margin. The detector is currently ordered
# first-match, so only the two structurally-derivable bands are emitted:
# CONFIDENT (a shape signal fired) and ABSTAIN (no signal → `unknown`). LOW
# is reserved for a future weighted scorer that computes a real top-2 margin;
# until then `score`/`margin`/`runner_up` stay None.
Band = Literal['CONFIDENT', 'LOW', 'ABSTAIN']

# `sections` is the safe-superset shape an ABSTAIN file dispatches to: its
# extractor (`parse_markdown_section` → `_build_section_chunks` →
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

    `score`/`margin`/`runner_up` are populated by a future weighted scorer;
    today they are None because ordered first-match yields no numeric margin.
    """

    shape: Shape
    band: Band
    score: float | None = None
    margin: float | None = None
    runner_up: Shape | None = None
    evidence: tuple[str, ...] = field(default_factory=tuple)

# Detectors run on the file's head (first ~8KB) so shape classification stays
# O(1) regardless of file size. Order matters: stricter shapes are checked
# first because a file matching `dated_incidents` also matches `sections` (it
# has H2 headers), and the more specific extractor should win.
#
# Format references (kept here for auditing the detector when builtin.py
# format expectations change):
#   - dated_entries:    `- TRAP|PATTERN|REVIEW_PATTERN (YYYY-MM-DD): body`
#   - dated_incidents:  `## YYYY-MM-DD - Title` + `- **Label:** body`
#   - titled_sections:  `--- title: ... date: ... ---` frontmatter OR
#                       `YYYY-MM-DD-*.md` filename + H2 sections
#   - sections:         any markdown with `## H2` headers

_BULLET_ERROR_HEADER = re.compile(r'^## \d{4}-\d{2}-\d{2}\s*[-–—]\s*\S', re.M)
_BULLET_ERROR_BODY = re.compile(r'^- \*\*[^*]+:\*\*', re.M)
_BULLET_LESSON_BODY = re.compile(
    r'^- (?:TRAP|PATTERN|REVIEW_PATTERN)\s*\(\d{4}-\d{2}-\d{2}\)', re.M
)
_YAML_FRONTMATTER = re.compile(r'\A---\s*\n.*?\n---\s*\n', re.DOTALL)
_FILENAME_DATE = re.compile(r'^\d{4}-\d{2}-\d{2}')
_H2 = re.compile(r'^## ', re.M)

# Custom bullet-label sources (e.g. daecore.toml options.labels = ['BUG', 'IDEA'])
# need detection too. The detector accepts the default set; explicit custom
# label detection happens via `options.labels` arrival at parse_bullet_lessons
# itself. Auto-mode files using non-default labels won't hit bullet_lessons
# routing without an explicit override — that's a known limitation of pure
# auto-detection and is acceptable for the compatibility path (lessons.md uses
# the default label set).


def detect_shape(path: Path, content: str) -> ShapeVerdict:
    """Classify a file's shape from filename + first 8KB of content.

    Deterministic and fast: file-extension dispatch first (cheap), regex
    pattern matching second. No MDAST parse, no embedding. Returns a
    `ShapeVerdict` whose `.shape` drives `parse_auto`'s dispatch — the
    contract is stable even when the per-shape extractors change.

    This keeps the historical ordered first-match pick verbatim (no chunk
    output changes); it only wraps the result in a verdict, recording which
    signal fired (`evidence`) and a band (CONFIDENT when a shape signal fired,
    ABSTAIN when nothing matched → `unknown`). A future pass replaces this body
    with a weighted multi-signal scorer that computes a real margin and can flip picks.
    """
    # Non-markdown shapes dispatch by file extension first — cheaper than
    # content sniffing and impossible to false-match. `.ndjson` is a JSONL
    # alias seen in some pipelines.
    suffix = path.suffix.lower()
    if suffix in ('.jsonl', '.ndjson'):
        return ShapeVerdict('jsonl_records', 'CONFIDENT', evidence=(f'ext:{suffix}',))
    if suffix == '.txt':
        return ShapeVerdict('plaintext_blocks', 'CONFIDENT', evidence=('ext:.txt',))

    head = content[:8192]

    # dated_incidents is the strictest pattern (specific bullet body shape +
    # date-Title header on the same file); check first.
    if _BULLET_ERROR_HEADER.search(head) and _BULLET_ERROR_BODY.search(head):
        return ShapeVerdict(
            'dated_incidents', 'CONFIDENT',
            evidence=('bullet_error_header', 'bullet_error_body'),
        )

    # dated_entries next: presence of any TRAP/PATTERN/REVIEW_PATTERN bullet
    # with embedded date is enough; the per-bullet date header (`## YYYY-MM-DD`)
    # is optional in the canonical format.
    if _BULLET_LESSON_BODY.search(head):
        return ShapeVerdict('dated_entries', 'CONFIDENT', evidence=('bullet_lesson_body',))

    # titled_sections: YAML frontmatter at file top OR filename starts with date.
    if _YAML_FRONTMATTER.match(content):
        return ShapeVerdict('titled_sections', 'CONFIDENT', evidence=('yaml_frontmatter',))
    if _FILENAME_DATE.match(path.name):
        return ShapeVerdict('titled_sections', 'CONFIDENT', evidence=('filename_date',))

    # Generic markdown with H2 section breaks.
    if _H2.search(head):
        return ShapeVerdict('sections', 'CONFIDENT', evidence=('h2',))

    # No shape signal fired: ABSTAIN. The verbatim argmax is `unknown`;
    # `parse_auto` dispatches it to the safe-superset extractor and flags loud.
    return ShapeVerdict('unknown', 'ABSTAIN', evidence=('no_shape_signal',))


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
    options that don't apply (e.g. `labels` on a markdown_section file) are
    ignored by that extractor.
    """
    try:
        content = Path(filepath).read_text(encoding='utf-8', errors='replace')
    except OSError:
        return []
    if not content.strip():
        return []

    verdict = detect_shape(filepath, content)
    shape = verdict.shape

    if shape == 'dated_entries':
        chunks = builtin.parse_bullet_lessons(filepath, source_name, options, repo_root)
    elif shape == 'dated_incidents':
        chunks = builtin.parse_bullet_errors(filepath, source_name, options, repo_root)
    elif shape == 'titled_sections':
        chunks = builtin.parse_markdown_h1_h2(filepath, source_name, options, repo_root)
    elif shape == 'sections':
        chunks = builtin.parse_markdown_section(filepath, source_name, options, repo_root)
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
        chunks = builtin.parse_markdown_section(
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
