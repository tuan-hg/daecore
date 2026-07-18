"""Whole-file MDC upsert engine for Cursor rule files.

Each rule file (`.cursor/rules/<n>-daecore-memory-layer.mdc`) is wholly
owned by Daecore — YAML frontmatter is managed; body sits inside the
shared section markers so the markdown-section engine's customisation
check (INSTALLED_HASH vs current-on-disk hash) carries over unchanged.
Sibling rule files in `.cursor/rules/` are never touched.
"""
from __future__ import annotations

import difflib
import re
from pathlib import Path

from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
from daecore.sentinel.marker import parse_marker

from .types import (
    DetectionResult,
    MergeAction,
    MergePlan,
    SetupError,
    require_setup_write_authority,
)

FRONTMATTER_RE = re.compile(r'^---\n(?P<body>.*?)\n---\n', re.DOTALL)
FRONTMATTER_FIELD_RE = re.compile(
    r'^(?P<key>[A-Za-z_][A-Za-z0-9_]*)\s*:\s*(?P<value>.*)$',
)
TEMPLATE_MARKER_RE = re.compile(
    r'<!--\s*daecore-setup-template:\s*(?P<body>[^>]+?)\s*-->'
)
# Whole-line match including a single surrounding newline on each side
# so canonical-body extraction leaves the body's blank-line spacing intact.
TEMPLATE_MARKER_LINE_RE = re.compile(
    r'\n?[ \t]*<!--\s*daecore-setup-template:[^>]*-->[ \t]*\n?'
)

OWNED_FIELD = '_daecore_owned'
VERSION_FIELD = '_daecore_setup_version'


class MdcEngine:
    """Cursor `.mdc` engine — owns the whole file when the sentinel field is present."""

    name = 'cursor-mdc'

    def detect(self, path: Path) -> DetectionResult:
        if not path.exists():
            return DetectionResult(present=False)
        text = normalise_newlines(path.read_text(encoding='utf-8'))
        frontmatter = _extract_frontmatter(text)
        if not frontmatter or OWNED_FIELD not in frontmatter:
            # File exists but is not owned by Daecore — refuse to take over.
            return DetectionResult(
                present=True,
                notes=(
                    f'{path.name} exists without `{OWNED_FIELD}` frontmatter field; '
                    'leaving untouched.',
                ),
            )
        marker_match = TEMPLATE_MARKER_RE.search(text)
        marker = parse_marker(marker_match.group('body')) if marker_match else None
        installed_hash = compute_content_hash(_canonical_body(text))
        return DetectionResult(
            present=True,
            installed_version=marker.version if marker else frontmatter.get(VERSION_FIELD),
            installed_hash=installed_hash,
            template_hash_recorded=marker.template_hash if marker else None,
        )

    def plan(
        self,
        existing: str | None,
        template: str,
        version: str,
        *,
        template_hash: str,
    ) -> MergePlan:
        template = normalise_newlines(template).rstrip('\n') + '\n'
        body_hash = compute_content_hash(_canonical_body(template))
        rendered = _stamp_marker(template, version, template_hash, body_hash)

        if existing is None:
            return MergePlan(
                action=MergeAction.CREATE,
                target_path=Path('<unbound>'),
                payload=rendered,
                diff_preview=_unified_diff('', rendered),
                rationale='File absent; writing fresh Cursor MDC rule.',
            )

        existing_text = normalise_newlines(existing).rstrip('\n') + '\n'
        existing_frontmatter = _extract_frontmatter(existing_text)
        if not existing_frontmatter or OWNED_FIELD not in existing_frontmatter:
            raise SetupError(
                'Existing MDC file lacks `_daecore_owned` frontmatter; refusing to overwrite. '
                'Move or rename the existing file before re-running setup.',
            )

        marker_match = TEMPLATE_MARKER_RE.search(existing_text)
        marker = parse_marker(marker_match.group('body')) if marker_match else None
        current_body_hash = compute_content_hash(_canonical_body(existing_text))

        if (
            marker is not None
            and marker.matches_template(template_hash)
            and marker.installed_hash == current_body_hash
        ):
            return MergePlan(
                action=MergeAction.NOOP,
                target_path=Path('<unbound>'),
                payload=None,
                rationale='Cursor MDC matches the current Daecore template.',
            )

        if (
            marker is not None
            and marker.installed_hash is not None
            and marker.installed_hash != current_body_hash
        ):
            return MergePlan(
                action=MergeAction.CUSTOMIZED,
                target_path=Path('<unbound>'),
                payload=rendered,
                diff_preview=_unified_diff(existing_text, rendered),
                rationale=(
                    'Cursor MDC body has been edited since install. '
                    'Run `daecore setup --refresh-templates` to resolve (prompts first).'
                ),
                metadata={
                    'installed_hash_recorded': marker.installed_hash,
                    'installed_hash_current': current_body_hash,
                },
            )

        return MergePlan(
            action=MergeAction.STALE_REFRESH,
            target_path=Path('<unbound>'),
            payload=rendered,
            diff_preview=_unified_diff(existing_text, rendered),
            rationale='Older Daecore template recorded; refreshing whole-file rule.',
        )

    def apply(self, path: Path, plan: MergePlan) -> None:
        if plan.action == MergeAction.NOOP or plan.payload is None:
            return
        require_setup_write_authority()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + '.daecore-tmp')
        tmp.write_text(plan.payload, encoding='utf-8', newline='\n')
        tmp.replace(path)


def _extract_frontmatter(text: str) -> dict[str, str] | None:
    """Parse the leading `---` fenced YAML block as a flat key→value mapping.

    Cursor MDC frontmatter is simple — flat keys, scalar values. A full
    YAML parser would buy nothing here and add a dependency.
    """
    match = FRONTMATTER_RE.match(text)
    if not match:
        return None
    fields: dict[str, str] = {}
    for raw in match.group('body').splitlines():
        if not raw.strip() or raw.lstrip().startswith('#'):
            continue
        m = FRONTMATTER_FIELD_RE.match(raw)
        if m:
            fields[m.group('key')] = m.group('value').strip().strip('"\'')
    return fields


def _canonical_body(text: str) -> str:
    """Body content used for hashing — strip the template-marker line so
    re-stamping doesn't keep churning the hash on every install.
    """
    return TEMPLATE_MARKER_LINE_RE.sub('\n', text).strip('\n')


def _stamp_marker(
    text: str,
    version: str,
    template_hash: str,
    installed_hash: str,
) -> str:
    """Replace or insert the template-marker line carrying the hash trio."""
    marker_line = (
        f'<!-- daecore-setup-template: v{version} sha:{template_hash} '
        f'content_hash:{installed_hash} -->'
    )
    if TEMPLATE_MARKER_RE.search(text):
        return TEMPLATE_MARKER_RE.sub(marker_line, text, count=1)
    # No marker — insert after frontmatter (if present) or at the top.
    # Body spacing is preserved verbatim so canonical-body hashing stays
    # stable round-trip (re-stamping must not alter body layout).
    fm_match = FRONTMATTER_RE.match(text)
    if fm_match:
        insertion = fm_match.end()
        return text[:insertion] + marker_line + '\n' + text[insertion:]
    return marker_line + '\n' + text


def _unified_diff(before: str, after: str) -> str:
    diff = difflib.unified_diff(
        before.splitlines(keepends=False),
        after.splitlines(keepends=False),
        fromfile='before',
        tofile='after',
        n=3,
        lineterm='',
    )
    return '\n'.join(diff)
