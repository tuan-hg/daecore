"""TOML emitter for `daecore init --auto`.

Renders the discovered sources into a `daecore.toml` file with self-
documenting inline comments — the Tier 1 #2 supplement from
LAUNCH_PLAN_V2.md §6.2. Every block carries the inference rationale so
a user editing the file later understands what source shape was detected.

Output contract:
  - Must parse cleanly via `daecore.config.load_config()`
  - Sources emitted in stable order: single_file → directory_glob → catch_all
  - Catch-all source carries its `exclude_globs` to prevent double-indexing
  - File ends with `[graph]` block (default disabled), matching templates
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from daecore.auto_init.naming import NamedSource


def emit_toml(named_sources: list[NamedSource], *, _now: datetime | None = None) -> str:
    """Render `named_sources` into a complete `daecore.toml` document.

    `_now` is overridable for deterministic test output.
    """
    if _now is None:
        _now = datetime.now(UTC)
    lines: list[str] = []
    lines.extend(_render_header(_now))
    lines.append('')
    lines.append('schema_version = 1')
    lines.append('')
    lines.extend(_render_fusion_block())
    lines.append('')

    for ns in named_sources:
        lines.extend(_render_source(ns))
        lines.append('')

    lines.extend(_render_graph_block())
    lines.append('')
    return '\n'.join(lines)


def _render_header(now: datetime) -> list[str]:
    return [
        '# daecore.toml — auto-detected by `daecore init --auto`.',
        f'# Generated {now.strftime("%Y-%m-%d %H:%M:%S")} UTC.',
        '#',
        '# Each [[sources]] block carries its inference rationale as a comment.',
        '# parser = "auto" is intentional: Daecore detects Markdown variants,',
        '# JSONL, and plain text per file at index time.',
        '# Edit freely. Re-run `daecore init --auto --preview` to compare against',
        '# current detection without overwriting this file.',
    ]


def _render_fusion_block() -> list[str]:
    return [
        '[fusion]',
        '# RRF fusion is the default — robust across heterogeneous corpora.',
        '# Switch to "tm2c2" if your golden-set eval shows lift.',
        'mode = "rrf"',
        'alpha = 0.6',
    ]


def _render_graph_block() -> list[str]:
    return [
        '[graph]',
        '# Disabled by default. Enable + add patterns when your corpus has',
        '# stable cross-references (e.g. ADR-NNN, RFC-NNN, ticket IDs).',
        'enabled = false',
    ]


def _render_source(ns: NamedSource) -> list[str]:
    """One [[sources]] block including the inference rationale comment."""
    src = ns.source
    lines: list[str] = []
    lines.append('[[sources]]')
    lines.append(f'name = "{ns.name}"')
    lines.append(f'path = "{src.path}"')
    if src.glob:
        lines.append(f'glob = "{src.glob}"')
    if src.recursive:
        lines.append('recursive = true')
    lines.append('parser = "auto"')
    if src.reconstitute:
        lines.append('reconstitute = true')
    lines.extend(_render_inference_comment(ns))
    if src.parser_options:
        lines.extend(_render_parser_options(src.parser_options))
    if src.kind == 'catch_all':
        excludes = _compute_excludes(ns)
        if excludes:
            lines.extend(_render_exclude_globs(excludes))
    return lines


def _render_inference_comment(ns: NamedSource) -> list[str]:
    """Add the inline rationale comment after the [[sources]] block body.

    Format mirrors the §6.1 example:
        # auto-detected: confidence=high (62.3% lines match bullet_lessons regex)
    """
    src = ns.source
    parts = [f'confidence={src.confidence}']
    if src.kind == 'single_file' and src.line_match_pct is not None:
        if src.parser == 'bullet_lessons':
            parts.append(f'{src.line_match_pct}% lines match bullet_lessons regex')
        elif src.parser == 'bullet_errors':
            parts.append(f'{src.line_match_pct} bullets/header avg')
    elif src.kind == 'directory_glob':
        parts.append(f'{len(src.files)} files, {src.parser} dominant')
    elif src.kind == 'catch_all':
        parts.append(f'covers {len(src.files)} residual files under {src.path or "."}/')

    note = '; '.join(parts)
    return [f'# auto-detected: {note}']


def _render_parser_options(opts: dict) -> list[str]:
    """Render a [sources.parser_options] sub-block.

    Only string + list[str] values are emitted — that's all the existing
    parsers consume. Extending here when new parser_options arrive.
    """
    if not opts:
        return []
    out = ['[sources.parser_options]']
    for key, value in sorted(opts.items()):
        if isinstance(value, list):
            rendered_items = ', '.join(f'"{_toml_escape(str(x))}"' for x in value)
            out.append(f'{key} = [{rendered_items}]')
        elif isinstance(value, bool):
            out.append(f'{key} = {"true" if value else "false"}')
        elif isinstance(value, int | float):
            out.append(f'{key} = {value}')
        else:
            out.append(f'{key} = "{_toml_escape(str(value))}"')
    return out


def _compute_excludes(ns: NamedSource) -> list[str]:
    """Return the catch-all's `exclude_globs` patterns.

    The grouping pass in `__init__.py:_compute_exclude_globs` already
    produced these on the GroupedSource record (via the catch-all
    construction). This emitter is the consumer.
    """
    # exclude_globs are NOT a field on GroupedSource — they're computed
    # against the *full* source list during grouping and passed forward
    # via a side channel. Extract them from the source's own data:
    # `files` + the path/glob shape allows re-deriving what should be
    # excluded by walking back through prior NamedSource records.
    #
    # Cleaner approach: GroupedSource gets an `exclude_globs` field too.
    # That's done by adding the field upstream — see __init__.py.
    return list(getattr(ns.source, 'exclude_globs', ()) or ())


def _render_exclude_globs(patterns: list[str]) -> list[str]:
    if not patterns:
        return []
    out = ['exclude_globs = [']
    for pat in patterns:
        out.append(f'    "{_toml_escape(pat)}",')
    out.append(']')
    return out


def _toml_escape(s: str) -> str:
    """Escape the bare minimum for double-quoted TOML strings.

    TOML basic strings forbid unescaped " and \\. This emitter does not currently emit
    any value containing newlines; if that changes, prefer literal
    strings (single-quoted) instead of escaping `\\n`.
    """
    return s.replace('\\', '\\\\').replace('"', '\\"')
