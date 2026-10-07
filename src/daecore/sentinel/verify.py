"""High-level verification for comment-line sentinel-owned blocks."""
from __future__ import annotations

from daecore.sentinel.hashing import compute_content_hash, normalise_newlines
from daecore.sentinel.header import read_header
from daecore.sentinel.marker import render_marker
from daecore.sentinel.ownership import render_ownership_line
from daecore.sentinel.registry import SentinelRegistry
from daecore.sentinel.types import BreachKind, BreachReport, OwnedBlock


def parse_owned_block(text: str, *, comment_prefix: str) -> OwnedBlock | None:
    """Parse a complete ownership+marker block, or ``None`` if incomplete.

    The content hash covers everything but the header's marker line, as the
    whole-file setup engine hashes it; the ownership line is content.
    """
    header = read_header(text, comment_prefix=comment_prefix)
    if header.ownership is None or header.marker is None:
        return None
    key, ownership_version = header.ownership
    return OwnedBlock(
        key=key,
        version=ownership_version,
        content=header.body,
        content_hash=header.marker.installed_hash,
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
    header = read_header(text, comment_prefix=comment_prefix)
    ownership, marker, marker_line_present = header.ownership, header.marker, header.marker_present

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
        content=header.body,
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
                else 'update this Daecore runtime before reading the file.'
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
                'file was edited off-template; review or back it up, then run '
                '`daecore setup` to reinstall the managed block.'
            ),
        )
    return None


def _numeric_version(version: str) -> tuple[int, ...] | None:
    value = version.removeprefix('v')
    parts = value.split('.')
    if not parts or any(not part.isdigit() for part in parts):
        return None
    return tuple(int(part) for part in parts)
