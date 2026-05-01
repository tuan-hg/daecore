"""Universal parser — auto-detects markdown shape and dispatches to a per-shape extractor.

See: tools/daecore/docs/plans/universal-parser-v1.md (P1).

`parser = "auto"` in daecore.toml routes here. The agent-facing UX win: users no
longer pick `bullet_lessons` / `bullet_errors` / `markdown_section` /
`markdown_h1_h2` per source. The detector classifies each file's shape from
its raw text and dispatches to the per-shape extractor.

P1 scope (parity-gated): shape detection + dispatch to the existing regex
extractors in `builtin.py`. Each dispatch path produces byte-identical
ChunkDict output to the corresponding existing parser, so paired-bootstrap
parity on the canonical corpus is guaranteed by construction (worse-side
bound = 0pp).

Future phases (P4 induction layer + per-shape MDAST extractors) replace the
regex extractors with AST-based ones; the dispatcher contract stays stable so
the rest of the pipeline doesn't notice.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from daecore.parsers import ChunkDict, register
from daecore.parsers import builtin, induced_rules

Shape = Literal[
    'dated_entries', 'dated_incidents', 'titled_sections', 'sections',
    'jsonl_records', 'plaintext_blocks', 'unknown',
]

# Detectors run on the file's head (first ~8KB) so shape classification stays
# O(1) regardless of file size. Order matters: stricter shapes are checked
# first because a file matching `dated_incidents` also matches `sections` (it
# has H2 headers), and we want the more specific extractor.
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
# auto-detection and is acceptable for P1 parity (canonical lessons.md uses
# the default label set).


def detect_shape(path: Path, content: str) -> Shape:
    """Classify a file's shape from filename + first 8KB of content.

    Deterministic and fast: file-extension dispatch first (cheap), regex
    pattern matching second. No MDAST parse, no embedding. Output drives
    `parse_auto`'s dispatch. The contract is stable across phases —
    replacing per-shape extractors at P4 does not change this function.
    """
    # Non-markdown shapes dispatch by file extension first — cheaper than
    # content sniffing and impossible to false-match. `.ndjson` is a JSONL
    # alias seen in some pipelines.
    suffix = path.suffix.lower()
    if suffix in ('.jsonl', '.ndjson'):
        return 'jsonl_records'
    if suffix == '.txt':
        return 'plaintext_blocks'

    head = content[:8192]

    # dated_incidents is the strictest pattern (specific bullet body shape +
    # date-Title header on the same file); check first.
    if _BULLET_ERROR_HEADER.search(head) and _BULLET_ERROR_BODY.search(head):
        return 'dated_incidents'

    # dated_entries next: presence of any TRAP/PATTERN/REVIEW_PATTERN bullet
    # with embedded date is enough; the per-bullet date header (`## YYYY-MM-DD`)
    # is optional in the canonical format.
    if _BULLET_LESSON_BODY.search(head):
        return 'dated_entries'

    # titled_sections: YAML frontmatter at file top OR filename starts with date.
    if _YAML_FRONTMATTER.match(content) or _FILENAME_DATE.match(path.name):
        return 'titled_sections'

    # Generic markdown with H2 section breaks.
    if _H2.search(head):
        return 'sections'

    return 'unknown'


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

    shape = detect_shape(filepath, content)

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
        # Unknown shape: generic sections parser is the safe fallback. It emits
        # one chunk for the whole body (no H2 to split on), which is better
        # than dropping the file entirely. P4b auto-induction will improve
        # this case by inducing structure from sloppy / partly-structured input.
        chunks = builtin.parse_markdown_section(
            filepath, source_name, options, repo_root,
        )

    # P4a application layer: read `.daecore/induced-rules.json` and enrich
    # chunks with rule-extracted fields + `parser_trace` provenance. Parity
    # is preserved by construction when the sidecar is missing — the loader
    # returns an empty LoadedRules and `apply` adds only parser_trace, which
    # downstream storage ignores unless it explicitly reads the key.
    loaded = induced_rules.load_sidecar(repo_root)
    induced_rules.apply(
        chunks,
        loaded,
        base_shape=shape,
        source_name=source_name,
        parser_name='auto',
    )
    return chunks
