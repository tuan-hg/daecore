"""Per-file parser inference for `daecore init --auto`.

For each candidate markdown file, decide which built-in parser
(bullet_lessons, bullet_errors, markdown_h1_h2, markdown_section) is
the best fit, with a confidence label that surfaces in the CLI report.

Cascade (per LAUNCH_PLAN_V2.md §6.1):
  1. bullet_lessons  — `^- LABEL (YYYY-MM-DD):` bullets, ≥30% line match
  2. bullet_errors   — `## YYYY-MM-DD - Title` headers + `- **Label:**` bullets,
                       ≥1 header AND ≥3 bullets-per-header avg
  3. markdown_h1_h2  — frontmatter OR 1 H1 + 2+ H2
  4. markdown_section — default fallback

Confidence labels:
  high      — structural pattern hits cleanly (≥ 30% line match for bullets,
              full structural fit for h1_h2)
  medium    — partial signal (15-30% bullet-line match, or weak structural hit)
  low       — no specialized pattern; markdown_section default

Reads up to MAX_PROBE_BYTES per file. Larger files truncated for the
inference pass — full file is still indexed; the inference probe just
needs the head to decide parser.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from daecore.auto_init.walker import Candidate

# Cap on bytes read per file when probing for parser shape. Most
# bullet_lessons/bullet_errors files reveal their structure inside the
# first 32 KB; reading more is overhead that doesn't change the verdict.
# Files larger than this still get fully indexed downstream — this cap
# only applies to the inference probe.
MAX_PROBE_BYTES: int = 32_000

# Lessons-style label set. The parser_options.labels emitted in the
# generated daecore.toml is the intersection of observed labels with this
# set, plus custom labels that appear on enough lines to be load-bearing.
DEFAULT_LESSON_LABELS: tuple[str, ...] = (
    'TRAP', 'PATTERN', 'REVIEW_PATTERN', 'TIP', 'FIX', 'NOTE', 'WARN', 'GOTCHA',
)

# Errors-style label set; the bullet_errors parser anchors on these as
# the bullet labels under each `## YYYY-MM-DD - Title` header.
DEFAULT_ERROR_LABELS: tuple[str, ...] = (
    'Issue', 'Root Cause', 'Fix', 'Verification', 'Resolution',
    'Symptom', 'Diagnosis', 'Mitigation', 'Lesson',
)

# Thresholds — tuned per §6.1.
BULLET_LESSONS_HIGH_THRESHOLD: float = 0.30   # ≥ 30% of non-empty lines
BULLET_LESSONS_MEDIUM_THRESHOLD: float = 0.15  # 15-30% → medium confidence

BULLET_ERRORS_MIN_HEADERS: int = 1
BULLET_ERRORS_MIN_BULLETS_PER_HEADER: float = 3.0
# When headers exist but bullet-per-header average is low, flag medium —
# might be in-progress or a different shape.
BULLET_ERRORS_MEDIUM_BULLETS_PER_HEADER: float = 1.5

H1_H2_MIN_H2_SECTIONS: int = 2

# Frontmatter delimiter — opens at line 1, closes at the next `^---$`.
_FRONTMATTER_RE = re.compile(r'^---\s*\n(?:.*?\n)*?---\s*$', re.MULTILINE | re.DOTALL)
_H1_RE = re.compile(r'^# (.+)$', re.MULTILINE)
_H2_RE = re.compile(r'^## (.+)$', re.MULTILINE)
_BULLET_LESSONS_RE = re.compile(
    r'^-\s+(?P<label>[A-Z][A-Z0-9_]{1,30})\s*\((?P<date>\d{4}-\d{2}-\d{2})\)',
    re.MULTILINE,
)
_BULLET_ERRORS_HEADER_RE = re.compile(
    r'^##\s+(?P<date>\d{4}-\d{2}-\d{2})\s*[-–—]',
    re.MULTILINE,
)
_BULLET_ERRORS_BULLET_RE = re.compile(
    r'^-\s+\*\*(?P<label>[^*:]+):\*\*',
    re.MULTILINE,
)


@dataclass(frozen=True)
class InferredFile:
    """Result of inferring a parser for one candidate file."""
    path: Path
    rel_path: str
    parser: str
    confidence: str   # 'high' | 'medium' | 'low'
    parser_options: dict = field(default_factory=dict)
    line_match_pct: float | None = None  # for bullet_* parsers, surfaces in the report
    notes: tuple[str, ...] = ()


def infer_parser(candidate: Candidate, repo_root: Path) -> InferredFile:
    """Infer the best parser for one candidate file.

    Pure function; only filesystem touch is the file read. Reads at most
    MAX_PROBE_BYTES and decodes utf-8 with errors='replace' so a stray
    encoding hiccup doesn't crash the auto-detect.
    """
    text = _read_probe(candidate.path)

    # Cascade — first arm to commit wins.
    lessons = _try_bullet_lessons(text)
    if lessons is not None:
        parser, confidence, opts, match_pct, notes = lessons
        return InferredFile(
            path=candidate.path,
            rel_path=candidate.rel_path,
            parser=parser,
            confidence=confidence,
            parser_options=opts,
            line_match_pct=match_pct,
            notes=notes,
        )

    errors = _try_bullet_errors(text)
    if errors is not None:
        parser, confidence, opts, match_pct, notes = errors
        return InferredFile(
            path=candidate.path,
            rel_path=candidate.rel_path,
            parser=parser,
            confidence=confidence,
            parser_options=opts,
            line_match_pct=match_pct,
            notes=notes,
        )

    h1_h2 = _try_markdown_h1_h2(text)
    if h1_h2 is not None:
        parser, confidence, opts, notes = h1_h2
        return InferredFile(
            path=candidate.path,
            rel_path=candidate.rel_path,
            parser=parser,
            confidence=confidence,
            parser_options=opts,
            notes=notes,
        )

    # Default fallback. Still report at low confidence so the CLI surfaces
    # that no specialized pattern matched — this is information, not failure.
    return InferredFile(
        path=candidate.path,
        rel_path=candidate.rel_path,
        parser='markdown_section',
        confidence='low',
        parser_options={},
        notes=('no specialized pattern matched',),
    )


def _read_probe(path: Path) -> str:
    """Read up to MAX_PROBE_BYTES from a file as utf-8 (errors='replace')."""
    try:
        with open(path, 'rb') as f:
            raw = f.read(MAX_PROBE_BYTES)
    except OSError:
        return ''
    return raw.decode('utf-8', errors='replace')


def _non_empty_lines(text: str) -> list[str]:
    """Lines that aren't whitespace-only. Drops trailing newline."""
    return [ln for ln in text.splitlines() if ln.strip()]


def _try_bullet_lessons(text: str):
    """Probe for bullet_lessons shape. Returns None if not a fit.

    Match shape: `- LABEL (YYYY-MM-DD): body` on ≥ 15% of non-empty lines.
    Stricter cut (≥ 30%) earns 'high' confidence; 15-30% earns 'medium'.
    """
    lines = _non_empty_lines(text)
    if not lines:
        return None
    # Compute match-rate against non-empty lines.
    matches = list(_BULLET_LESSONS_RE.finditer(text))
    if not matches:
        return None
    pct = len(matches) / max(len(lines), 1)
    if pct < BULLET_LESSONS_MEDIUM_THRESHOLD:
        return None

    # Derive observed labels — keep only those that appear ≥ 2× to avoid
    # one-off typos polluting parser_options. Then intersect with the
    # default label set; surface anything custom in `notes` so the user
    # sees it in the CLI report.
    label_counts: dict[str, int] = {}
    for m in matches:
        label = m.group('label')
        label_counts[label] = label_counts.get(label, 0) + 1
    observed = {lbl for lbl, n in label_counts.items() if n >= 2}
    known = set(DEFAULT_LESSON_LABELS)
    derived_labels = sorted(observed & known)
    custom_labels = sorted(observed - known)

    # If observed labels overlap nothing in the default set, ship the
    # custom ones instead — the parser accepts arbitrary labels.
    if not derived_labels and custom_labels:
        derived_labels = custom_labels
    if not derived_labels:
        # No labels passed the ≥ 2× cut. Fall back to defaults so the
        # parser still works; the file just doesn't have enough volume
        # to derive a tight label set yet.
        derived_labels = list(DEFAULT_LESSON_LABELS[:3])

    confidence = 'high' if pct >= BULLET_LESSONS_HIGH_THRESHOLD else 'medium'
    opts = {'labels': derived_labels}
    notes: list[str] = []
    if custom_labels and confidence == 'high':
        notes.append(f"custom labels: {', '.join(custom_labels)}")
    return ('bullet_lessons', confidence, opts, round(pct * 100, 1), tuple(notes))


def _try_bullet_errors(text: str):
    """Probe for bullet_errors shape. Returns None if not a fit.

    Match shape: ≥ 1 `## YYYY-MM-DD - Title` header AND average bullets-
    per-header ≥ 3. Errors files reconstitute=True downstream so the
    parser groups all bullets of one entry under a stable section_path.
    """
    headers = list(_BULLET_ERRORS_HEADER_RE.finditer(text))
    if len(headers) < BULLET_ERRORS_MIN_HEADERS:
        return None
    bullets = list(_BULLET_ERRORS_BULLET_RE.finditer(text))
    if not bullets:
        return None
    bullets_per_header = len(bullets) / len(headers)
    if bullets_per_header < BULLET_ERRORS_MEDIUM_BULLETS_PER_HEADER:
        return None
    confidence = (
        'high' if bullets_per_header >= BULLET_ERRORS_MIN_BULLETS_PER_HEADER
        else 'medium'
    )
    notes = (
        f'{len(headers)} headers, {len(bullets)} bullets '
        f'({bullets_per_header:.1f}/header)',
    )
    return ('bullet_errors', confidence, {}, round(bullets_per_header, 1), notes)


def _try_markdown_h1_h2(text: str):
    """Probe for markdown_h1_h2 shape. Returns None if not a fit.

    Match shape: file starts with a YAML frontmatter block, OR has
    exactly 1 H1 followed by 2+ H2 sections. Frontmatter alone (no H2s)
    counts at medium confidence — common in ADR templates that haven't
    been filled in yet.
    """
    has_frontmatter = bool(_FRONTMATTER_RE.match(text))
    h1s = list(_H1_RE.finditer(text))
    h2s = list(_H2_RE.finditer(text))

    # The "1 H1 + ≥ 2 H2" structural fit — strongest signal.
    if len(h1s) == 1 and len(h2s) >= H1_H2_MIN_H2_SECTIONS:
        notes = (f'1 H1, {len(h2s)} H2 sections',)
        if has_frontmatter:
            notes = notes + ('frontmatter present',)
        return ('markdown_h1_h2', 'high', {}, notes)

    # Frontmatter alone (with or without sections) is a weaker signal —
    # ADR-template fingerprint without enough body yet.
    if has_frontmatter:
        notes = ('frontmatter present', f'{len(h2s)} H2 sections')
        confidence = 'high' if len(h2s) >= H1_H2_MIN_H2_SECTIONS else 'medium'
        return ('markdown_h1_h2', confidence, {}, notes)

    return None
