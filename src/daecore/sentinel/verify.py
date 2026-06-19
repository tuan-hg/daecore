"""High-level verification for comment-line sentinel-owned blocks."""
from __future__ import annotations

import re

from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
from daecore.sentinel.marker import VersionMarker, parse_marker, render_marker
from daecore.sentinel.ownership import parse_ownership_line, render_ownership_line
from daecore.sentinel.registry import SentinelRegistry
from daecore.sentinel.types import BreachKind, BreachReport, OwnedBlock


def _marker_line_re(comment_prefix: str) -> re.Pattern[str]:
    escaped = re.escape(comment_prefix)
    return re.compile(
        rf'^[ \t]*{escaped}[ \t]*daecore-setup-template:[ \t]*(?P<body>.+?)[ \t]*$',
        re.MULTILINE,
    )


def _marker_strip_re(comment_prefix: str) -> re.Pattern[str]:
    escaped = re.escape(comment_prefix)
    return re.compile(
        rf'\n?[ \t]*{escaped}[ \t]*daecore-setup-template:[^\n]*\n?',
    )


def _canonical_body(text: str, *, comment_prefix: str) -> str:
    """Return content used for installed-hash comparison.

    Mirrors whole-file setup semantics: strip the mutable template
    marker line but keep the ownership line, because current shipped
    whole-file templates include ownership in the body hash.
    """
    return _marker_strip_re(comment_prefix).sub('\n', text).strip('\n')


def _scan_marker(text: str, *, comment_prefix: str) -> tuple[VersionMarker | None, bool]:
    marker_line = _marker_line_re(comment_prefix).search(text)
    if marker_line is None:
        return None, False
    return parse_marker(marker_line.group('body')), True


def parse_owned_block(text: str, *, comment_prefix: str) -> OwnedBlock | None:
    """Parse a complete ownership+marker block, or ``None`` if incomplete."""
    text = normalise_newlines(text)
    ownership = parse_ownership_line(text, comment_prefix=comment_prefix)
    marker, marker_line_present = _scan_marker(text, comment_prefix=comment_prefix)
    if ownership is None or not marker_line_present or marker is None:
        return None
    key, ownership_version = ownership
    return OwnedBlock(
        key=key,
        version=ownership_version,
        content=_canonical_body(text, comment_prefix=comment_prefix),
        content_hash=marker.installed_hash,
    )


def render_owned_block(
    key,
    version: str,
    content: str,
    *,
    comment_prefix: str,
    template_hash: str | None = None,
) -> str:
    """Render a marker + ownership + content block.

    ``version`` is the ownership schema version. Existing setup engines
    still stamp package/template version separately; this helper is for
    sentinel-owned block verification and future consumers that can use
    a single ownership version for both lines.
    """
    ownership_line = render_ownership_line(key, version, comment_prefix=comment_prefix)
    body = ownership_line + '\n' + normalise_newlines(content).strip('\n')
    installed_hash = compute_content_hash(body.strip('\n'))
    marker_line = (
        f'{comment_prefix} daecore-setup-template: '
        f'{render_marker(version, template_hash or installed_hash, installed_hash)}'
    )
    return marker_line + '\n' + body.rstrip('\n') + '\n'


def verify_owned_text(
    text: str,
    *,
    comment_prefix: str,
    registry: SentinelRegistry,
) -> BreachReport | None:
    """Verify sentinel text and return a typed breach, if any."""
    text = normalise_newlines(text)
    ownership = parse_ownership_line(text, comment_prefix=comment_prefix)
    marker, marker_line_present = _scan_marker(text, comment_prefix=comment_prefix)

    if ownership is None and not marker_line_present:
        return None
    if ownership is None:
        return BreachReport(
            key=None,
            breach_kind=BreachKind.MARKER_WITHOUT_OWNERSHIP,
            observed='marker',
            expected='_daecore_owned',
            remediation_hint='delete the partial file and re-run `daecore setup`.',
        )
    key, ownership_version = ownership
    if not marker_line_present:
        return BreachReport(
            key=key,
            breach_kind=BreachKind.OWNERSHIP_WITHOUT_MARKER,
            observed='_daecore_owned',
            expected='daecore-setup-template marker',
            remediation_hint='delete the partial file and re-run `daecore setup`.',
        )
    if marker is None:
        return BreachReport(
            key=key,
            breach_kind=BreachKind.MARKER_PARSE_FAILED,
            observed='unparseable marker',
            expected='v<version> sha:<hash> content_hash:<hash>',
            remediation_hint='delete the partial file and re-run `daecore setup`.',
        )

    block = OwnedBlock(
        key=key,
        version=ownership_version,
        content=_canonical_body(text, comment_prefix=comment_prefix),
        content_hash=marker.installed_hash,
    )
    return verify_owned_block(block, registry=registry)


def verify_owned_block(
    block: OwnedBlock,
    *,
    registry: SentinelRegistry,
) -> BreachReport | None:
    """Return ``None`` when ``block`` satisfies registry and hash invariants."""
    expected_version = registry.version_for(block.key)
    if expected_version is None:
        return BreachReport(
            key=block.key,
            breach_kind=BreachKind.UNKNOWN_KEY,
            observed=str(block.key),
            expected='registered sentinel key',
            remediation_hint='delete the file and re-run `daecore setup`.',
        )

    if block.version != expected_version:
        observed_parts = _numeric_version(block.version)
        expected_parts = _numeric_version(expected_version)
        breach_kind = BreachKind.VERSION_DRIFT
        if (
            observed_parts is not None
            and expected_parts is not None
            and observed_parts > expected_parts
        ):
            breach_kind = BreachKind.VERSION_FROM_FUTURE
        return BreachReport(
            key=block.key,
            breach_kind=breach_kind,
            observed=block.version,
            expected=expected_version,
            remediation_hint=(
                'run `daecore setup --refresh-templates`.'
                if breach_kind is BreachKind.VERSION_DRIFT
                else 'upgrade this Daecore runtime before reading the file.'
            ),
        )

    expected_hash = compute_content_hash(block.content)
    if block.content_hash != expected_hash:
        return BreachReport(
            key=block.key,
            breach_kind=BreachKind.CONTENT_HASH_MISMATCH,
            observed=block.content_hash,
            expected=expected_hash,
            remediation_hint=(
                'file was edited off-template; resolve via `daecore doctor --fix` '
                'or review the file manually before reinstalling.'
            ),
        )
    return None


def _numeric_version(version: str) -> tuple[int, ...] | None:
    value = version.removeprefix('v')
    parts = value.split('.')
    if not parts or any(not part.isdigit() for part in parts):
        return None
    return tuple(int(part) for part in parts)
