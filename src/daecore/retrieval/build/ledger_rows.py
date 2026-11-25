"""What the file ledger records for each file the existing routes take in, and for each workspace.

The rows come from the evidence those routes already have: the parser's outcome, the passages stored for the
file, and discovery's receipt. When the parser read the original file, its outcome carries the file's size,
modified time and identity at that read, and the row keeps them with its verdict; a read from a frozen copy
carries none.
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import PurePosixPath

from daecore.chunk_identity import canonical_json
from daecore.storage.index.file_ledger import LedgerFile, LedgerWorkspace

# A file clock as coarse as two seconds can hide a same-size edit made just after a read this close to the
# file's modified time, so such a read is fingerprinted once more by the next sweep.
_RECHECK_WINDOW_NS = 2_000_000_000


def ledger_time(at: datetime) -> str:
    """How the ledger writes a time: UTC in ISO 8601, ending in Z."""
    return at.astimezone(UTC).isoformat().replace('+00:00', 'Z')


def _now() -> str:
    return ledger_time(datetime.now(UTC))


def _iso(ns: int) -> str:
    return ledger_time(datetime.fromtimestamp(ns / 1_000_000_000, UTC))


def stamped(row: LedgerFile, stamp) -> LedgerFile:
    """The row with the read's stamp: the latest look at the file, and what its verdict rests on."""
    if stamp is None:
        return row
    at = _iso(stamp.read_at_ns)
    row = replace(row, observed_size=stamp.size, observed_mtime_ns=stamp.mtime_ns, observed_identity=stamp.identity,
                  observed_locality='local', observed_at=at)
    if row.verdict is None:
        return row
    return replace(row, verdict_size=stamp.size, verdict_mtime_ns=stamp.mtime_ns, verdict_identity=stamp.identity,
                   verdict_at=at, recheck=abs(stamp.read_at_ns - stamp.mtime_ns) < _RECHECK_WINDOW_NS)


def lane_of(source) -> tuple[str, str | None]:
    if source.origin == 'discovered':
        return 'discovered', None
    return 'declared', source.name


def built_under(source, source_path: str) -> dict[str, str | None]:
    """What a file's stored passages are built under besides its bytes: reader, lane, source and parser options."""
    lane, name = lane_of(source)
    return {'stored_reader': reader_identity(source, source_path), 'stored_lane': lane, 'stored_source_name': name,
            'stored_parser_options': canonical_json(dict(source.parser_options or {}))}


def reader_identity(source, source_path: str) -> str:
    """The reader a file is read with: the parser, its contract and its options, and a native document's decoder.

    It comes from the file's format, not from a read, so a refused or failed read names the same reader as a
    successful one, and a changed reader can be told without opening the file. The options are part of it, so a
    file left out under some options is read again when they change.
    """
    from daecore.document_extraction.providers import decoder_identity, document_format
    from daecore.document_formats import DOCUMENT_EXTRACTION_SUFFIXES
    from daecore.parsers import PARSER_CONTRACT_VERSION

    suffix = PurePosixPath(source_path).suffix.lower()
    decoder = decoder_identity(document_format(suffix)) if suffix in DOCUMENT_EXTRACTION_SUFFIXES else None
    options = dict(source.parser_options or {})
    return canonical_json({
        'parser': source.parser, 'contract': PARSER_CONTRACT_VERSION, **({'decoder': decoder} if decoder else {}),
        **({'options': options} if options else {}),
    })


def _notes(outcome) -> str | None:
    """What the reader recorded beside the text it kept: omitted native content and skipped or malformed records."""
    notes = {}
    omissions = (getattr(outcome, 'extraction', None) or {}).get('omissions')
    if omissions:
        notes['omissions'] = sorted(omissions)
    for name in ('skipped_records', 'malformed_records'):
        if getattr(outcome, name, 0):
            notes[name] = int(getattr(outcome, name))
    return canonical_json(notes) if notes else None


def file_row(config, source, source_path: str, outcome, passage_count: int) -> LedgerFile:
    """The row for one file a route read, given how many distinct passages it now stores for it."""
    return stamped(_decided_row(config, source, source_path, outcome, passage_count),
                   getattr(outcome, 'input_stamp', None))


def _decided_row(config, source, source_path: str, outcome, passage_count: int) -> LedgerFile:
    workspace_id = str(config.workspace_id or '')
    lane, name = lane_of(source)
    reader = reader_identity(source, source_path)
    # Taken from the parser, which hashes the bytes it read; a file over its limit and never read has none.
    fingerprint = outcome.input_content_hash
    if passage_count:
        return LedgerFile(
            workspace_id, source_path, lane, name, stored_fingerprint=fingerprint,
            **built_under(source, source_path), passage_count=passage_count, notes=_notes(outcome),
            verdict='indexed', reason=outcome.disposition, detail=outcome.reason,
            verdict_fingerprint=fingerprint, verdict_reader=reader,
        )
    if outcome.disposition == 'unreadable':
        # A failure of the moment: no verdict, and the attempt that failed.
        return LedgerFile(
            workspace_id, source_path, lane, name, attempt_cause=outcome.reason, attempt_fingerprint=fingerprint,
            attempt_reader=reader, attempt_count=1, attempted_at=_now(),
        )
    reason = 'empty' if outcome.disposition == 'parsed' else outcome.disposition
    return LedgerFile(
        workspace_id, source_path, lane, name, verdict='left_out', reason=reason, detail=outcome.reason,
        verdict_fingerprint=fingerprint, verdict_reader=reader,
    )


def refusal_rows(config) -> list[LedgerFile]:
    """Discovery's refusals, which no parser reads: a native document whose text could not be extracted.

    They carry no fingerprint. The receipt names a document over its size limit by a hash of its size, not of
    its bytes, and does not say which refusals read the bytes.
    """
    report = getattr(config, 'admission_report', None)
    if report is None:
        return []
    workspace_id = str(config.workspace_id or '')
    return [
        LedgerFile(
            workspace_id, verdict.rel_path, 'discovered', verdict='left_out', reason='refused',
            detail=verdict.reason, verdict_reader=canonical_json({'discovery': verdict.stage}),
        )
        for verdict in report.rejected
    ]


def refusal_row(config, source_path: str) -> LedgerFile | None:
    """One path's refusal, from the receipt a per-file update patched for it, or None when it is not refused."""
    return next((row for row in refusal_rows(config) if row.source_path == source_path), None)


def workspace_row(config) -> LedgerWorkspace:
    """The policy a workspace's walk ran under, and the ignore files it read."""
    report = getattr(config, 'admission_report', None)
    inventory = getattr(config, 'discovery_inventory', None) or getattr(report, 'discovery_inventory', None)
    if inventory is None:
        return LedgerWorkspace(str(config.workspace_id or ''), getattr(config, 'policy_hash', None), '[]', True)
    return LedgerWorkspace(
        str(config.workspace_id or ''), inventory.ignore_sha256,
        ignore_files_json(getattr(inventory, 'ignore_files', ())), bool(inventory.complete), inventory.error,
    )


def ignore_files_json(ignore_files) -> str:
    """How a workspace's record keeps the ignore files a walk read: path, in-tree flag and digest, in order."""
    return json.dumps([list(item) for item in sorted(ignore_files)], separators=(',', ':'))


__all__ = ['built_under', 'file_row', 'ignore_files_json', 'lane_of', 'ledger_time', 'reader_identity',
           'refusal_row', 'refusal_rows', 'stamped', 'workspace_row']
