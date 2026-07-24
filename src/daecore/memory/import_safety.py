"""Shared safety boundary for portable generated-memory imports."""

from __future__ import annotations

from typing import TypedDict

from daecore.memory.schema import MemoryRecord


class PortableImportError(ValueError):
    """A portable generated-memory archive cannot be admitted."""


class ImportScanResult(TypedDict):
    """Normalized result from the cross-machine content scanner."""

    flagged: bool
    matched_patterns: list[str]
    scanner_unavailable: bool


def scan_imported_content(content: str) -> ImportScanResult:
    """Scan one imported body, failing safe on scanner errors."""

    try:
        from daecore.security.scanner import scan_content
    except ImportError:
        return {
            'flagged': False,
            'matched_patterns': [],
            'scanner_unavailable': True,
        }
    try:
        result = scan_content(content)
    except Exception as exc:  # noqa: BLE001 - safer to flag than silently trust
        return {
            'flagged': True,
            'matched_patterns': [f'scanner_exception:{type(exc).__name__}'],
            'scanner_unavailable': False,
        }
    return {
        'flagged': bool(result.flagged),
        'matched_patterns': list(getattr(result, 'matched_patterns', []) or []),
        'scanner_unavailable': False,
    }


def stamp_import_scan_metadata(
    metadata: dict | None,
    scan: ImportScanResult,
) -> tuple[dict, bool, bool]:
    """Apply the shared scanner metadata contract to one imported record."""

    stamped = dict(metadata or {})
    flagged = stamped.get('scanner_flagged') is True or scan['flagged']
    if flagged:
        stamped['scanner_flagged'] = True
        matched = (
            scan['matched_patterns']
            or stamped.get('scanner_matched_patterns')
            or []
        )
        if matched:
            stamped['scanner_matched_patterns'] = list(matched)
    if scan['scanner_unavailable']:
        stamped['scanner_unavailable'] = True
    return stamped, flagged, scan['scanner_unavailable']


def scan_imported_records(
    records: list[MemoryRecord],
    *,
    allow_unscanned: bool = False,
) -> tuple[int, int]:
    """Scan and stamp records before any destination mutation."""

    flagged_count = 0
    unavailable_count = 0
    for record in records:
        scan = scan_imported_content(record.content)
        metadata, flagged, unavailable = stamp_import_scan_metadata(
            record.metadata,
            scan,
        )
        if flagged:
            flagged_count += 1
        if unavailable:
            unavailable_count += 1
        record.metadata = metadata
    if unavailable_count and not allow_unscanned:
        refuse_unscanned(unavailable_count)
    return flagged_count, unavailable_count


def refuse_unscanned(unavailable_count: int) -> None:
    """Fail closed when cross-machine content could not be scanned."""
    raise PortableImportError(
        f'content scanner unavailable: {unavailable_count} archive '
        'record(s) cannot be scanned, and unscanned cross-machine content '
        'is not admitted by default. Repair the scanner (`daecore doctor`) '
        'or re-run with --allow-unscanned to admit records stamped '
        'scanner_unavailable.'
    )


__all__ = [
    'ImportScanResult',
    'PortableImportError',
    'refuse_unscanned',
    'scan_imported_content',
    'scan_imported_records',
    'stamp_import_scan_metadata',
]
