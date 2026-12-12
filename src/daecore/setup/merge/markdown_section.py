"""Markdown section-marker merge engine.

Target files: the user-scoped markdown instruction surfaces that carry the
Continuity Constitution rendering (Claude rules file, Codex AGENTS.md,
Copilot user instructions).

The Daecore-owned block is delimited by paired HTML comments:

    <!-- daecore-setup:begin section=<name> version=<v> -->
    ...
    <!-- daecore-setup:end section=<name> -->

Content outside those markers is never modified. The template-version
marker (separate single-line comment) carries the SHA pair used by
`--refresh-templates` to detect both template churn and user edits inside the
managed section.
"""
from __future__ import annotations

import re
from pathlib import Path

from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
from daecore.sentinel.marker import parse_marker

from ._publish import publish_text, render_diff
from .types import (
    MergeAction,
    MergePlan,
    SetupError,
    require_setup_write_authority,
)

SECTION_NAME = 'daecore-continuity'
"""Canonical section identifier — stable across versions; bump only on shape change."""

TEMPLATE_MARKER_RE = re.compile(
    r'<!--\s*daecore-setup-template:\s*(?P<body>[^>]+?)\s*-->'
)

_BEGIN_MARKER_RE = re.compile(
    r'<!--\s*daecore-setup:begin\s+section=(?P<section>[A-Za-z0-9_-]+)'
    r'(?:\s+version=(?P<version>[^\s>-]+))?\s*-->'
)
_END_MARKER_RE = re.compile(
    r'<!--\s*daecore-setup:end\s+section=(?P<section>[A-Za-z0-9_-]+)\s*-->'
)


def _find_section_span(text: str, section: str) -> tuple[int, int, int, int] | None:
    """Locate a `(begin_start, begin_end, end_start, end_end)` span by section name.

    Returns `None` when either marker is missing. When duplicates exist
    the first pair wins — but `SetupError` is raised if `end` precedes
    `begin` (malformed file).
    """
    begin = _find_marker(text, _BEGIN_MARKER_RE, section)
    if not begin:
        return None
    end = _find_marker(text, _END_MARKER_RE, section, start=begin[1])
    if not end:
        raise SetupError(
            f'Found daecore-setup:begin for section={section!r} but no matching :end marker.'
        )
    return (begin[0], begin[1], end[0], end[1])


def _find_marker(
    text: str,
    pattern: re.Pattern[str],
    section: str,
    *,
    start: int = 0,
) -> tuple[int, int] | None:
    for match in pattern.finditer(text, start):
        if match.group('section') == section:
            return (match.start(), match.end())
    return None


class MarkdownSectionEngine:
    """Markdown engine — pure section-marker upsert; never reorders surrounding prose."""

    name = 'markdown-section'

    def __init__(self, section: str = SECTION_NAME) -> None:
        self.section = section

    def plan(
        self,
        existing: str | None,
        template: str,
        version: str,
        *,
        template_hash: str,
    ) -> MergePlan:
        template = normalise_newlines(template)
        rendered_inner = self._extract_template_inner(template)
        installed_hash = compute_content_hash(rendered_inner)
        marker_line = self._render_marker_line(version, template_hash, installed_hash)
        rendered_block = self._compose_block(marker_line, rendered_inner)

        if existing is None:
            payload = rendered_block.rstrip('\n') + '\n'
            return MergePlan(
                action=MergeAction.CREATE,
                target_path=Path('<unbound>'),
                payload=payload,
                diff_preview=render_diff('', payload),
                rationale='File absent; writing fresh Daecore section.',
            )

        existing = normalise_newlines(existing)
        span = _find_section_span(existing, self.section)
        if span is None:
            # Append block after a single blank-line separator.
            separator = '' if existing.endswith('\n\n') else ('\n' if existing.endswith('\n') else '\n\n')
            payload = existing + separator + rendered_block.rstrip('\n') + '\n'
            return MergePlan(
                action=MergeAction.MERGE_SECTION,
                target_path=Path('<unbound>'),
                payload=payload,
                diff_preview=render_diff(existing, payload),
                rationale='Daecore section absent; appending after existing content.',
            )

        # Section present — decide between NOOP, STALE_REFRESH, CUSTOMIZED.
        installed_inner = existing[span[1]:span[2]].strip('\n')
        current_inner_hash = compute_content_hash(installed_inner)
        marker_match = TEMPLATE_MARKER_RE.search(existing[: span[0]]) or TEMPLATE_MARKER_RE.search(existing)
        marker = parse_marker(marker_match.group('body')) if marker_match else None

        recorded_installed_hash = marker.installed_hash if marker else None
        if (
            marker
            and marker.matches_template(template_hash)
            and recorded_installed_hash == current_inner_hash
            and current_inner_hash == installed_hash
        ):
            return MergePlan(
                action=MergeAction.NOOP,
                target_path=Path('<unbound>'),
                payload=None,
                rationale='Installed template matches; section content untouched.',
            )

        # Daecore maintains everything inside its markers: an edit there is
        # replaced by the current rendering like any older template.
        edited = recorded_installed_hash is not None and recorded_installed_hash != current_inner_hash
        new_payload = self._replace_section(existing, span, marker_line, rendered_inner)
        return MergePlan(
            action=MergeAction.STALE_REFRESH,
            target_path=Path('<unbound>'),
            payload=new_payload,
            diff_preview=render_diff(existing, new_payload),
            rationale=(
                "Section edited inside Daecore's markers; restoring Daecore's content."
                if edited else 'Section at older template version; replacing in place.'
            ),
        )

    def entry_digest(self, existing: str | None, template: str) -> str | None:
        """A digest of Daecore's entry in ``existing`` as it stands, ``None`` when it holds none: what a
        review approves in a file other programs also write."""
        if existing is None:
            return None
        existing = normalise_newlines(existing)
        span = _find_section_span(existing, self.section)
        if span is None:
            return None
        marker = TEMPLATE_MARKER_RE.search(existing[: span[0]]) or TEMPLATE_MARKER_RE.search(existing)
        return compute_content_hash((marker.group(0) if marker else '') + '\n' + existing[span[0]:span[3]])

    def apply(self, path: Path, plan: MergePlan, *, preimage: str | None) -> None:
        if not plan.is_writable or plan.payload is None:
            return
        require_setup_write_authority()
        publish_text(path, plan.payload, preimage=preimage)

    def remove(self, existing: str) -> tuple[str, bool]:
        """Strip the Daecore-owned section (and its template-marker line) from `existing`.

        Returns `(new_text, was_removed)`. Idempotent — if the section is
        already absent, returns `(existing, False)` without modifying the
        text. Used by `daecore uninstall` to back out the section additively
        without disturbing surrounding consumer content. The companion
        template-marker line above the section is excised in the same
        pass (the marker is meaningless without its section).
        """
        text, removed = self.plan_removal(existing)
        return text, removed is not None

    def plan_removal(self, existing: str) -> tuple[str, str | None]:
        """Return the remaining text and the exact section and marker the review would remove."""
        existing = normalise_newlines(existing)
        span = _find_section_span(existing, self.section)
        if span is None:
            return existing, None
        before = existing[: span[0]]
        after = existing[span[3]:]
        removed = existing[span[0]:span[3]]
        # Strip an immediately-preceding template-marker line if it sits
        # alone above the section. Same predicate as `_replace_section`.
        marker_match = TEMPLATE_MARKER_RE.search(before)
        if marker_match is not None:
            tail = before[marker_match.end():]
            if tail.strip() == '':
                removed = marker_match.group(0) + '\n' + removed
                before = before[: marker_match.start()] + tail.lstrip('\n')
        # Collapse the newlines around the now-empty seam so the file
        # doesn't grow blank-line drift across re-installs.
        if before and not before.endswith('\n'):
            before = before + '\n'
        after = after.lstrip('\n')
        new_text = before + (('\n' + after) if after else '')
        # Trim any double trailing newlines that may have been introduced.
        while new_text.endswith('\n\n\n'):
            new_text = new_text[:-1]
        return new_text, removed

    def _extract_template_inner(self, template: str) -> str:
        """Strip surrounding markers from a shipped template for recomposition.

        Templates ship with the markers baked in (for documentation
        symmetry). The engine extracts the inner content and re-wraps
        with a freshly-rendered marker line that carries the live
        `INSTALLED_HASH`. Templates without markers are treated as
        already-inner content.
        """
        span = _find_section_span(template, self.section)
        if span is None:
            # No markers in template — return as-is (used by docs-only files).
            return template.strip('\n')
        return template[span[1]:span[2]].strip('\n')

    @staticmethod
    def _render_marker_line(
        version: str,
        template_hash: str,
        installed_hash: str,
    ) -> str:
        return (
            f'<!-- daecore-setup-template: v{version} sha:{template_hash} '
            f'content_hash:{installed_hash} -->'
        )

    def _compose_block(self, marker_line: str, inner: str) -> str:
        return (
            f'{marker_line}\n'
            f'<!-- daecore-setup:begin section={self.section} -->\n'
            f'{inner}\n'
            f'<!-- daecore-setup:end section={self.section} -->\n'
        )

    def _replace_section(
        self,
        existing: str,
        span: tuple[int, int, int, int],
        marker_line: str,
        rendered_inner: str,
    ) -> str:
        """Replace the span (and any preceding template-marker line) with a fresh block."""
        before = existing[: span[0]]
        after = existing[span[3]:]

        # Strip an immediately-preceding template-marker line to avoid
        # leave a stale marker above the new section.
        marker_match = TEMPLATE_MARKER_RE.search(before)
        if marker_match is not None:
            # Only strip when the marker is directly above the begin
            # tag (with at most a blank line between). Otherwise the
            # marker belongs to a different section / preamble.
            tail = before[marker_match.end():]
            if tail.strip() == '':
                before = before[: marker_match.start()] + tail.lstrip('\n')

        new_block = self._compose_block(marker_line, rendered_inner)
        # Ensure single newline boundary before block.
        if before and not before.endswith('\n'):
            before = before + '\n'
        # Ensure single newline boundary after block.
        if after.startswith('\n'):
            after = after.lstrip('\n')
            if after:
                after = '\n' + after
        return before + new_block + after
