"""What the file ledger records for each file the existing routes take in, and for each workspace.

The rows come from the evidence those routes already have: the reader's outcome, the passages stored for the
file, and discovery's receipt. When the reader read the original file, its capture carries the file's size,
modified time and identity at that read, and the row keeps them with its verdict; a read from a frozen copy
carries none.
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import PurePosixPath

from daecore.chunk_identity import canonical_json
from daecore.storage.index.file_ledger import LedgerFile
from daecore.time_utils import utc_now

# A file clock as coarse as two seconds can hide a same-size edit made just after a read this close to the
# file's modified time, so such a read is fingerprinted once more by the next sweep.
_RECHECK_WINDOW_NS = 2_000_000_000


def ledger_time(at: datetime) -> str:
    """How the ledger writes a time: UTC in ISO 8601, ending in Z."""
    return at.astimezone(UTC).isoformat().replace('+00:00', 'Z')


def _now() -> str:
    return ledger_time(utc_now())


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


def built_under(source, source_path: str, *, operator_included=False) -> dict[str, str | None]:
    """What a file's stored passages are built under besides its bytes: reader, lane, source and parser options."""
    lane, name = lane_of(source)
    return {'stored_reader': reader_identity(source, source_path, operator_included=operator_included),
            'stored_lane': lane, 'stored_source_name': name,
            'stored_parser_options': canonical_json(dict(source.parser_options or {}))}


def reader_identity(source, source_path: str, *, operator_included=False) -> str:
    """The reader a file is read with: its document reader, the readers' contract and the options, and a native
    document's decoder.

    It comes from the file's format, not from a read, so a refused or failed read names the same reader as a
    successful one, and a changed reader can be told without opening the file. The options are part of it, so a
    file left out under some options is read again when they change.
    """
    from daecore.document_extraction.level import decoder_identity
    from daecore.document_extraction.providers import document_format
    from daecore.documents.hygiene import UNREADABLE_RULE
    from daecore.documents.readers import READER_CONTRACT_VERSION
    from daecore.retrieval.packed_files import discovered_text, reader_for

    options = dict(source.parser_options or {})
    named = {'options': options} if options else {}
    reader = reader_for(source, source_path)
    if discovered_text(source, reader):
        named.update(unreadable_rule=UNREADABLE_RULE, operator_included=operator_included)
    decoder = ({'decoder': decoder_identity(document_format(PurePosixPath(source_path).suffix))}
               if reader.decoded else {})
    return canonical_json({'reader': reader.name, 'contract': READER_CONTRACT_VERSION, **decoder, **named})


def _notes(outcome) -> str | None:
    """What the reader recorded beside the text it kept: omitted content, skipped or malformed records, damaged
    parts it kept, and characters the decoder replaced, with the first positions in its text."""
    notes = {}
    omissions = outcome.omissions
    if omissions:
        notes['omissions'] = sorted(omissions)
    for name in ('skipped_records', 'malformed_records'):
        if getattr(outcome, name, 0):
            notes[name] = int(getattr(outcome, name))
    if replaced := getattr(outcome, 'replaced_count', 0):
        notes['replaced_count'] = int(replaced)
        notes['first_replacements'] = list(outcome.first_replacements)
    if recovered := getattr(outcome, 'recovered', None):
        notes['recovered'] = recovered
    return canonical_json(notes) if notes else None


def file_row(config, source, source_path: str, outcome, passage_count: int, *, built) -> LedgerFile:
    """The row for one file a route read, given how many distinct passages it now stores for it."""
    return stamped(_decided_row(config, source, source_path, outcome, passage_count, built),
                   getattr(outcome, 'input_stamp', None))


def _decided_row(config, source, source_path: str, outcome, passage_count: int, built) -> LedgerFile:
    workspace_id = str(config.workspace_id or '')
    lane, name = lane_of(source)
    reader = built['stored_reader']
    # The completed read's digest. A refusal based only on metadata has none.
    fingerprint = outcome.input_content_hash
    if passage_count:
        return LedgerFile(
            workspace_id, source_path, lane, name, stored_fingerprint=fingerprint,
            **built, passage_count=passage_count, notes=_notes(outcome),
            verdict='indexed', reason=outcome.disposition, detail=outcome.reason,
            verdict_fingerprint=fingerprint, verdict_reader=reader,
        )
    if outcome.disposition == 'unreadable':
        # A failure of the moment: no verdict, and the attempt that failed.
        return LedgerFile(
            workspace_id, source_path, lane, name, attempt_cause=outcome.reason, attempt_fingerprint=fingerprint,
            attempt_reader=reader, attempt_count=1, attempted_at=_now(),
        )
    reason = outcome.cause or ('empty' if outcome.disposition == 'parsed' else outcome.disposition)
    return LedgerFile(
        workspace_id, source_path, lane, name, verdict='left_out', reason=reason, detail=outcome.reason,
        verdict_fingerprint=fingerprint, verdict_reader=reader,
    )


def ignore_files_json(ignore_files) -> str:
    """How a workspace's record keeps the ignore files a walk read: path, in-tree flag and digest, in order."""
    return json.dumps([list(item) for item in sorted(ignore_files)], separators=(',', ':'))


__all__ = ['built_under', 'file_row', 'ignore_files_json', 'lane_of', 'ledger_time', 'reader_identity',
           'stamped']
