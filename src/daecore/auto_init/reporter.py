"""CLI report formatter for `daecore init --auto`.

Produces the human-readable summary that prints BEFORE writing the
generated `daecore.toml` (per the §6.1 "no silent magic" contract). The
report includes:

  - candidate / excluded counts
  - inferred sources with confidence + line-match % + parser
  - name renames (sanitization) and collision resolutions
  - next-steps checklist

Output goes to stdout via the caller; this module returns a ready-to-
print string so unit tests can assert on the exact text.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from daecore.auto_init.naming import NamedSource
    from daecore.auto_init.walker import Candidate, ExcludedPath


# Confidence label widths so the inferred-sources block aligns columns.
_CONFIDENCE_WIDTH = 10
_NAME_WIDTH = 18


def format_report(
    *,
    target_dir: Path,
    candidates: list[Candidate],
    excluded: list[ExcludedPath],
    sources: list[NamedSource],
    renames: dict[str, str],
    collisions: dict[str, str],
) -> str:
    lines: list[str] = []
    lines.append(f'daecore init --auto (target: {target_dir})')
    lines.append(f'  detected {len(candidates)} markdown file(s)')

    excluded_summary = _summarize_exclusions(excluded)
    if excluded_summary:
        lines.append(f'  excluded {len(excluded)} path(s) ({excluded_summary})')

    lines.append('')
    lines.append('  inferred sources:')
    for ns in sources:
        lines.append('    ' + _render_source_row(ns))

    if renames:
        lines.append('')
        lines.append('  name renames (sanitized for MCP tool-name compatibility):')
        for path, rename in sorted(renames.items()):
            lines.append(f'    {path}  →  {rename}')

    if collisions:
        lines.append('')
        lines.append('  collisions resolved (parent-dir prefix applied):')
        for path, name in sorted(collisions.items()):
            lines.append(f'    {path}  →  {name}')

    if not collisions and not _has_pending_collisions(sources):
        lines.append('')
        lines.append('  no name collisions.')

    lines.append('')
    lines.extend(_render_next_steps())

    return '\n'.join(lines)


def _summarize_exclusions(excluded: list[ExcludedPath]) -> str:
    """One-line summary of exclusion reasons grouped by category."""
    if not excluded:
        return ''
    by_reason: dict[str, int] = {}
    for ex in excluded:
        # Bucket by leading reason keyword so the summary stays terse —
        # e.g. "matched skip-dir node_modules" + "matched skip-dir .git"
        # both count as "skip-dir matches".
        reason = ex.reason
        if reason.startswith('matched skip-dir'):
            key = 'skip-dir'
        elif reason.startswith('depth'):
            key = 'depth-cap'
        elif 'CHANGELOG.md too large' in reason:
            key = 'oversize CHANGELOG'
        elif reason == 'empty file':
            key = 'empty'
        elif 'symlink' in reason or 'junction' in reason:
            key = 'symlink'
        else:
            key = 'other'
        by_reason[key] = by_reason.get(key, 0) + 1
    items = sorted(by_reason.items(), key=lambda kv: -kv[1])
    return ', '.join(f'{count}×{reason}' for reason, count in items)


def _render_source_row(ns: NamedSource) -> str:
    """One row in the inferred-sources block.

    Format: `[<conf>]  <name>  (<n> file(s), parser=<p>, <pct>% match)`
    Aligned via fixed-width fields so columns scan cleanly even for
    long names / paths.
    """
    src = ns.source
    conf_field = f'[{src.confidence}]'.ljust(_CONFIDENCE_WIDTH + 2)
    name_field = ns.name.ljust(_NAME_WIDTH)

    detail_parts: list[str] = []
    if src.kind == 'single_file':
        detail_parts.append('1 file')
    else:
        detail_parts.append(f'{len(src.files)} file{"s" if len(src.files) != 1 else ""}')
    detail_parts.append(f'parser={src.parser}')
    if src.line_match_pct is not None:
        if src.parser == 'bullet_lessons':
            detail_parts.append(f'{src.line_match_pct}% line match')
        elif src.parser == 'bullet_errors':
            detail_parts.append(f'{src.line_match_pct} bullets/header')
    if src.reconstitute:
        detail_parts.append('reconstitute=true')
    if src.kind == 'catch_all' and src.exclude_globs:
        detail_parts.append(f'excludes {len(src.exclude_globs)}')

    return f'{conf_field}{name_field}({", ".join(detail_parts)})'


def _has_pending_collisions(sources: list[NamedSource]) -> bool:
    """Sanity check used to decide whether to print the no-collision line."""
    seen: set[str] = set()
    for ns in sources:
        if ns.name in seen:
            return True
        seen.add(ns.name)
    return False


def _render_next_steps() -> list[str]:
    return [
        '  next steps:',
        '    1. Review daecore.toml — adjust paths or pin a parser only if auto-detection misclassified a source.',
        '    2. daecore setup     — pre-download embedder + reranker.',
        '    3. daecore refresh   — build the index.',
        '    4. daecore doctor    — confirm sources produce non-zero chunks.',
        '    5. daecore search "your query"  — sanity-check retrieval.',
    ]
