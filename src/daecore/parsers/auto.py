"""The parser for native documents: a decoder's text projection, cut by section.

A PDF, HTML, Word or PowerPoint file is decoded to text upstream, and this parser cuts that text at its headings.
Text and record files are read by the document readers and never come here.
"""
from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from daecore.document_formats import DOCUMENT_EXTRACTION_SUFFIXES
from daecore.file_read import lexical_path
from daecore.input_budget import DocumentLimitExceeded, bounded_parse, charge
from daecore.source_capture import ReadStamp, capture_source, input_limit

from ._registry import register
from ._sections import parse_sections
from ._source import (
    ChunkDict,
    ParseDisposition,
    extract_source_document,
    held_source_text,
    parser_input_copy,
    resolve_source_path,
    source_text_overrides,
)


@dataclass(frozen=True)
class ParseOutcome:
    """Evidence-bearing admission result for one parser input."""

    chunks: list[ChunkDict]
    disposition: ParseDisposition
    reason: str
    input_content_hash: str | None
    input_bytes: int | None
    # Counted as a reader counts the parts it left out, so the ledger reads both results alike.
    skipped_records: int = 0
    malformed_records: int = 0
    # The text the decoder gave and the sections were cut from. Content-bearing, so it stays out of logs.
    input_text: str | None = None
    extraction: dict | None = None
    # The original file's stamp at the read that produced the fingerprint; None when the bytes came from a
    # frozen copy or a caller's capture, which cannot say when or under what identity the original was read.
    # A fact about the read, not the parse: two parses of the same bytes are equal whenever they were read.
    input_stamp: ReadStamp | None = field(default=None, compare=False)
    # What stopped an outcome that is not a parse, from the exception or result that knew it (``time_limit``,
    # ``file_limit``, ``input_changed`` ...); the disposition stays as the existing routes report it.
    cause: str | None = None


@dataclass(frozen=True)
class _InputInspection:
    sha256: str
    byte_count: int
    stamp: ReadStamp | None = None


def _inspect_input(filepath: Path, *, copy_to=None, root=None) -> _InputInspection:
    """Hash an input with bounded memory, copying it when the caller gives a destination."""
    source = resolve_source_path(filepath)
    capture = capture_source(source, root=root, destination=copy_to, max_bytes=input_limit(filepath))
    return _InputInspection(
        sha256=capture.sha256,
        byte_count=capture.size,
        # A frozen copy's own size, time and identity are not the original file's.
        stamp=capture.stamp if source == lexical_path(filepath) else None,
    )


@contextmanager
def _input_snapshot(filepath: Path, repo_root: Path):
    """One hashed input for the decoder, with bounded copy memory.

    The input is read from a leased disk copy unless the caller supplied a frozen build input. The work collector
    can remove a released copy after process death or failed immediate cleanup.
    """
    logical = lexical_path(filepath)
    if resolve_source_path(filepath) != logical:
        yield _inspect_input(filepath)
        return
    with parser_input_copy() as copy:
        with copy.open('xb') as target:
            inspection = _inspect_input(filepath, copy_to=target, root=repo_root)
        with source_text_overrides({logical: copy}):
            yield inspection


@register('auto')
@bounded_parse
def parse_auto_outcome(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
) -> ParseOutcome:
    """Decode and cut one native document with explicit zero-chunk evidence.

    A completed input read supplies its content hash. A file refused on size
    before that read is unsupported and yields neither a hash nor partial text.
    """
    if filepath.suffix.lower() not in DOCUMENT_EXTRACTION_SUFFIXES:
        raise ValueError(f'the parser reads native documents only: {filepath.name}')
    try:
        with _input_snapshot(filepath, repo_root) as inspection:
            try:
                outcome = _parse_inspected(filepath, source_name, options, repo_root, inspection)
            except DocumentLimitExceeded as exc:
                outcome = ParseOutcome([], 'unsupported', exc.reason, inspection.sha256, inspection.byte_count,
                                       cause=exc.cause)
            return replace(outcome, input_stamp=inspection.stamp)
    except DocumentLimitExceeded as exc:
        return ParseOutcome([], 'unsupported', exc.reason, None, None, cause=exc.cause)
    except UnicodeError:
        return ParseOutcome([], 'malformed', 'invalid_unicode', None, None, malformed_records=1)
    except OSError as exc:
        # A changed file says so; any other read failure (sharing, access, a device error) is unreadable.
        return ParseOutcome([], 'unreadable', 'input_unreadable', None, None,
                            cause=getattr(exc, 'cause', 'input_unreadable'))


def _parse_inspected(
    filepath: Path,
    source_name: str,
    options: dict[str, Any],
    repo_root: Path,
    inspection: _InputInspection,
) -> ParseOutcome:
    """Extract while the caller holds the bytes that supplied this fingerprint."""
    document = extract_source_document(filepath, sha256=inspection.sha256)
    if document.disposition != 'parsed':
        return ParseOutcome([], document.disposition, document.reason, inspection.sha256, inspection.byte_count,
                            extraction=document.extraction, cause=document.cause)
    data = document.text.encode('utf-8')
    charge(allocation=len(data) * 8, work=len(data))
    if inspection.byte_count == 0:
        return ParseOutcome([], 'empty', 'empty_input', inspection.sha256, inspection.byte_count)
    with held_source_text(filepath, data) as input_text:
        chunks = parse_sections(filepath, source_name, options, repo_root)

    source_locations = {'## ' + item['projection_heading']: item['location']
                        for item in document.extraction['sections']}
    for chunk in chunks:
        metadata = chunk.get('metadata')
        if not isinstance(metadata, dict):
            metadata = {}
        chunk['metadata'] = metadata
        section = chunk.get('section_path') or ''
        location = source_locations.get(section)
        if location is None:
            # Authored headings may end in the same text as a split suffix.
            location = source_locations.get(re.sub(r' \(part \d+/\d+\)$', '', section))
        if location is None:
            raise ValueError('document passage lost its source section')
        metadata['source_document'] = {
            'format': document.extraction['format'], 'class': 'native_text',
            'provider': document.extraction['provider'], 'input_sha256': inspection.sha256,
            'locations': [location], 'omissions': document.extraction['omissions'],
        }
    return ParseOutcome(
        chunks=chunks,
        disposition='parsed' if chunks else 'empty',
        reason=document.reason,
        input_content_hash=inspection.sha256,
        input_bytes=inspection.byte_count,
        input_text=input_text,
        extraction=document.extraction,
    )
