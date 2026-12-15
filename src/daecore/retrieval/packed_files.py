"""A file read through its document reader and packed: the passages and document the index stores for it.

The ingestion step reads every file here, and a proof that needs a file's document reads it the same way, so the
file's text, date, notes, passages and document all come from one reading of the captured bytes. A PDF, Word,
PowerPoint or HTML file is read by the decoder, in a process of its own, and its result is checked before use.
"""
from __future__ import annotations

import hashlib
import logging
from collections import Counter
from contextlib import closing, nullcontext
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from daecore.chunk_identity import passage_content_hash
from daecore.chunking.packer import PackedFile, pack_text
from daecore.chunking.record_packer import pack_records
from daecore.classifier.inputs import input_digest, label_inputs
from daecore.documents import source_maps as maps
from daecore.documents.hygiene import HygieneEvidence
from daecore.documents.model import ReaderResult, SourceLocation
from daecore.documents.native import REPLACED_CHARACTERS
from daecore.documents.ranges import DocumentText, Passage
from daecore.documents.readers import FileReader, file_reader
from daecore.evidence_dates import CORPUS_DATE_BASIS_KEY
from daecore.file_read import ReadFailed
from daecore.file_status import recovered_text
from daecore.input_budget import DocumentLimitExceeded, charge, parsing_budget
from daecore.retrieval.build.source import source_path_to_abs
from daecore.retrieval.corpus_date import GitState, resolve_corpus_date
from daecore.retrieval.document_projection import CorpusPass, document_for_reader
from daecore.retrieval.ingest_governor import DOCUMENT_WORKERS
from daecore.stage_timings import stage
from daecore.storage.index.document_writers import IndexedDocument
from daecore.storage.index.schema import (
    corpus_revision_identity,
    stable_atom_identity,
    stable_source_uid,
)

# The generated text a passage's frame holds; display shows a file's frame once, not on every passage.
_FRAME_ROLES = frozenset({'title lead', 'heading path'})
# Lines a JSON Lines reader leaves out, under the counts the parsers kept for the records they could not read.
_COUNTED_OMISSIONS = {'malformed JSON line': 'malformed_records', 'non-object JSON line': 'skipped_records'}
_RECOVERED_REASONS = {'duplicate key': 'duplicate key', 'Markdown nesting limit reached': 'nesting limit',
                      'PDF_damaged_structure': 'damaged PDF structure', 'HTML_markup_errors': 'markup errors'}


def reader_for(source, source_path: str) -> FileReader:
    """The reader for one file of this source."""
    return file_reader(source_path, declared=source.origin != 'discovered')


def discovered_text(source, reader: FileReader) -> bool:
    return source.origin == 'discovered' and not reader.decoded


@dataclass(frozen=True)
class ReadOutcome:
    """What the ledger records of one read through a reader."""

    disposition: str
    reason: str | None
    input_content_hash: str
    replaced_count: int = 0
    first_replacements: tuple[int, ...] = ()
    cause: str | None = None
    # Lines a reader left out, counted as the parsers counted records, and any other part it left out, by reason.
    malformed_records: int = 0
    skipped_records: int = 0
    omissions: tuple[str, ...] = ()
    # The damaged parts a reader kept, as a phrase.
    recovered: str | None = None


@dataclass(frozen=True)
class PackedRead:
    """One read of captured bytes: the reader's result, its passages when it parsed any, and its ledger outcome."""

    result: ReaderResult
    packed: PackedFile | None
    outcome: ReadOutcome
    hygiene: HygieneEvidence | None


def read_file(reader: FileReader, copy: Path, *, size: int, sha256: str, source, source_path: str,
              workspace_id: str, geometry=None, reader_identity=None, operator_included=False) -> PackedRead:
    """Read a captured copy of ``size`` bytes and, given passage geometry, pack what it gives, under one parse budget.

    The bytes are charged before they are read, and only the bytes the capture hashed (``sha256``) are read. A copy
    that cannot be read now or holds other bytes raises ``ReadFailed``; a limit, the reader's or the packer's, raises
    ``DocumentLimitExceeded`` with its cause.
    """
    options = dict(source.parser_options or {})
    with parsing_budget(source_path):
        if reader.decoded:
            from daecore.document_extraction import decode

            def validate(extracted):
                return _decoded(extracted, sha256=sha256, source_path=source_path, options=options)

            result = decode(copy, suffix=PurePosixPath(source_path).suffix, sha256=sha256,
                            reader_identity=reader_identity, validate=validate)
        else:
            raw = _captured_bytes(reader, copy, size, sha256)
            with stage('structure'):
                result = reader.read(raw, source_path, options)
        if result.disposition == 'limit':
            _raise_limit(source_path, result.cause, result.reason)
        if not reader.charges_input:
            # The units such a reader made count as the parsers' objects did, and the read so far toward the time.
            charge(objects=len(result.units))
        packed = None
        hygiene = None
        if result.disposition == 'parsed' and discovered_text(source, reader) and not operator_included:
            hygiene = HygieneEvidence.from_reader(result)
            if hygiene.almost_entirely_unreadable():
                return PackedRead(result, None, ReadOutcome('left_out', None, sha256, cause='unreadable_tokens'), hygiene)
        if result.disposition == 'parsed' and geometry is not None:
            with stage('packing'):
                packed = _pack(reader, result, source, geometry, workspace_id=workspace_id, source_path=source_path)
    if packed is not None and packed.limit is not None:
        _raise_limit(source_path, packed.limit.cause, packed.limit.reason)
    if result.disposition == 'parsed' and hygiene is None:
        hygiene = HygieneEvidence.from_reader(result)
    outcome = _outcome(result, size)
    if (outcome.disposition != 'parsed' or outcome.skipped_records or outcome.malformed_records
            or outcome.omissions):
        logging.getLogger(__name__).warning(
            'reader-outcome path=%s reader=%s disposition=%s reason=%s skipped=%d malformed=%d omissions=%s hash=%s',
            source_path, reader.name, outcome.disposition, outcome.reason, outcome.skipped_records,
            outcome.malformed_records, ','.join(outcome.omissions) or '-', outcome.input_content_hash,
            # Counted with the parsers' non-clean files under an active live region, one line per file otherwise.
            extra={'live_aggregate': 'non-clean parser outcomes',
                   'live_aggregate_hint': 'per-file detail via `daecore sources`'},
        )
    return PackedRead(result, packed, outcome, hygiene)


def _captured_bytes(reader: FileReader, copy: Path, size: int, sha256: str) -> bytes:
    """The copy's bytes, charged before they are held, and only while they are the bytes the capture hashed."""
    reader.charge_input_bytes(size)
    try:
        with copy.open('rb') as handle:
            raw = handle.read(size + 1)
    except OSError as exc:
        raise ReadFailed('input_unreadable') from exc
    if hashlib.sha256(raw).hexdigest() != sha256:
        # The private copy no longer holds the bytes the capture hashed: what the file says is not known now.
        raise ReadFailed('input_changed')
    return raw


def _decoded(extracted, *, sha256: str, source_path: str, options) -> ReaderResult:
    """A native document as its decoder read the copy, once its result passed the native form.

    A copy that changed while the decoder read it raises ``ReadFailed``; a result outside the form, or one whose
    outcome its units contradict, refuses the reply, as an answer the parent will not use. A limit, a crash or a
    decoder that cannot start raises from the decoder's session.
    """
    from daecore.document_extraction import refused_reply
    from daecore.document_extraction.providers import document_format
    from daecore.documents.native import NativeResultRefused, read_native

    path = PurePosixPath(source_path)
    digest = bytes.fromhex(sha256)
    if extracted.cause == 'input_changed':
        raise ReadFailed('input_changed')
    if extracted.document is None:
        return ReaderResult(DocumentText.native('', input_digest=digest), 'text', disposition=extracted.disposition,
                            reason=extracted.reason)
    with stage('structure'):
        try:
            result = read_native(extracted.document, format=document_format(path.suffix), input_digest=digest,
                                 options=options, stem=path.stem)
        except NativeResultRefused as exc:
            raise refused_reply(f'{source_path}: {exc}', sha256=sha256) from exc
    if result.disposition != extracted.disposition:
        # A reply that says it read text yet holds none, or the reverse, says nothing certain about the document.
        raise refused_reply(f'{source_path}: the decoder answered {extracted.disposition} for a document '
                            f'its units make {result.disposition}', sha256=sha256)
    # The decoded text is held here, charged as the parser charged it.
    text = result.document.text
    charge(allocation=len(text) * 8, work=len(text))
    return result


def _pack(reader: FileReader, result: ReaderResult, source, geometry, *, workspace_id: str,
          source_path: str) -> PackedFile:
    """Records by record, keeping a CSV source's rows per passage; any other format section by section."""
    with DOCUMENT_WORKERS.for_file(geometry.counter) as counter:
        shared = {'counter': counter, 'max_total_tokens': geometry.max_total_tokens,
                  'workspace_id': workspace_id, 'source_path': source_path}
        if reader.records:
            return pack_records(result, **shared,
                                csv_rows_per_chunk=(source.parser_options or {}).get('csv_rows_per_chunk'))
        return pack_text(result, **shared)


def _raise_limit(source_path: str, cause: str | None, reason: str | None):
    limit = DocumentLimitExceeded(source_path, reason or 'document limit exceeded')
    limit.cause = cause or DocumentLimitExceeded.cause
    raise limit


def _outcome(result: ReaderResult, size: int) -> ReadOutcome:
    reason = result.reason
    if result.disposition == 'empty' and reason is None:
        reason = 'no_indexable_content' if size else 'empty_input'
    document = result.document
    counted = Counter()
    omissions = set()
    recovered = Counter()
    replaced = document.replaced_count
    for note in result.notes:
        if note.kind == 'omission':
            if field := _COUNTED_OMISSIONS.get(note.reason):
                counted[field] += note.extent or 1
            else:
                omissions.add(note.reason)
        elif note.reason == REPLACED_CHARACTERS:
            replaced += note.extent or 0
        else:
            recovered[_recovered_reason(note.reason)] += 1
    return ReadOutcome(result.disposition, reason, document.input_digest.hex(), replaced,
                       document.first_replacements, malformed_records=counted['malformed_records'],
                       skipped_records=counted['skipped_records'], omissions=tuple(sorted(omissions)),
                       recovered=recovered_text(recovered) if recovered else None)


def _recovered_reason(reason: str) -> str:
    """The reason a kept damaged part is shown under: a CSV row's reason names its widths, which vary."""
    if reason.startswith('expected ') and ' columns, found ' in reason:
        return 'wrong width'
    return _RECOVERED_REASONS.get(reason, reason)


def file_date(config, source, source_path: str, result: ReaderResult, *, git_state=None, date_cache=None,
              captured=None) -> tuple[str | None, str | None]:
    """The file's date and its basis, read from the reader's text under the source's options, its name and the
    repository."""
    key = (str(config.repo_root), source_path)
    if date_cache is not None and key in date_cache:
        return date_cache[key]
    # The Markdown readers take a leading block, empty or not, as front matter, which they read as the file's own.
    reads_front_matter = reader_for(source, source_path).front_matter
    owned = git_state is None
    with closing(GitState(paths={source_path_to_abs(config, source_path)})) if owned else nullcontext(git_state) as state:
        dated = resolve_corpus_date(source_path, result.document.text, reads_front_matter=reads_front_matter,
                                    options=source.parser_options or {}, repo_root=config.repo_root,
                                    git_state=state, captured=captured)
    if date_cache is not None:
        date_cache[key] = dated
    return dated


def file_document(config, source, read: PackedRead, *, corpus: CorpusPass, workspace_id: str, source_path: str,
                  git_state=None, date_cache=None, captured=None) -> IndexedDocument:
    """The document one parsed read gives."""
    dated = file_date(config, source, source_path, read.result, git_state=git_state, date_cache=date_cache,
                      captured=captured)
    return _document(read, dated, corpus=corpus, workspace_id=workspace_id, source_path=source_path)


def _document(read: PackedRead, dated: tuple[str | None, str | None], *, corpus: CorpusPass, workspace_id: str,
              source_path: str) -> IndexedDocument:
    first_seen = corpus.first_indexed(workspace_id=workspace_id, source_path=source_path,
                                      input_sha256=read.outcome.input_content_hash)
    return document_for_reader(workspace_id=workspace_id, source_path=source_path, result=read.result,
                               corpus_date=dated[0], date_basis=dated[1], first_indexed_at=first_seen,
                               extraction=_extraction(read.result, source_path), hygiene=read.hygiene)


def stored_file(config, source, read: PackedRead, *, corpus: CorpusPass, workspace_id: str, source_path: str,
                git_state=None, captured=None) -> tuple[list[dict], IndexedDocument]:
    """The passage rows and document the index stores for one packed read.

    A packed passage is its own parent, so no parent rows are written. Its first-seen time is the document's: it
    stays while the file's bytes stay the same.
    """
    if read.packed is None:
        raise ValueError('only a packed read gives passages')
    corpus_date, basis = file_date(config, source, source_path, read.result, git_state=git_state, captured=captured)
    document = _document(read, (corpus_date, basis), corpus=corpus, workspace_id=workspace_id,
                         source_path=source_path)
    result = read.result
    first_seen = document.first_indexed_at
    source_uid = stable_source_uid(workspace_id, source_path)
    revision = corpus_revision_identity(workspace_id=workspace_id, source_path=source_path,
                                        normalized_source_content=result.document.text, occurrence_boundary=first_seen)
    file_fields = {
        'source': 'discovered' if source.origin == 'discovered' else source.name,
        'source_path': source_path, 'workspace_id': workspace_id, 'origin': source.origin,
        'origin_subtype': source.origin_subtype, 'corpus_state': 'live', 'correction_revision_identity': None,
        'source_uid': source_uid, 'revision_occurrence_id': revision.revision_occurrence_id,
        'content_revision_id': revision.content_revision_id, 'content_blob_id': revision.content_blob_id,
        'title': result.title, 'updated_at': first_seen,
    }
    extraction = document.extraction
    ordinals: dict[str, int] = {}
    # A heading titled ``A > B`` and a heading ``B`` under ``A`` store one path, so a section instance is numbered
    # among the instances that store its path: two sections never read as one.
    instances: dict[tuple[tuple[str, ...], int], int] = {}
    stored_instances: dict[str, int] = {}
    rows = []
    for position, packed in enumerate(read.packed.passages):
        text = packed.passage.text
        section = ' > '.join(packed.section_path) or None
        ordinal = ordinals.get(section or '', 0)
        ordinals[section or ''] = ordinal + 1
        instance = (tuple(packed.section_path), packed.section_occurrence)
        if instance not in instances:
            instances[instance] = stored_instances.get(section or '', 0)
            stored_instances[section or ''] = instances[instance] + 1
        rows.append({
            **file_fields,
            'id': packed.passage_id, 'passage_occurrence': packed.occurrence,
            'qrel_target_id': packed.relevance_target,
            'atom_identity': stable_atom_identity(source_uid, section, ordinal),
            'passage_content_hash': passage_content_hash(text),
            'section_path': section, 'section_occurrence': instances[instance], 'position': position,
            'source_map': source_map(packed.passage),
            'content': text, 'header_length': _frame_length(packed.passage),
            'corpus_date': corpus_date, CORPUS_DATE_BASIS_KEY: basis,
        })
    # Each passage carries the digest of the input it is labeled in: its section instance, or itself in a records file.
    for members, label_text in label_inputs(rows, records=document.format == 'records',
                                            document_text=result.document.text):
        digest = input_digest(label_text)
        for row in members:
            row['classifier_input_digest'] = digest
    for row, packed in zip(rows, read.packed.passages, strict=True):
        if extraction is not None:
            # Where a native passage's text lies in the original file: its pages, slides, or the blocks of a part.
            units = result.units[packed.unit_range[0]:packed.unit_range[1]]
            row['metadata'] = {'source_document': {
                'format': extraction['format'], 'class': extraction['class'], 'provider': extraction['provider'],
                **{key: extraction[key] for key in ('level', 'policy_revision') if key in extraction},
                'input_sha256': read.outcome.input_content_hash,
                'locations': _locations(unit.location for unit in units), 'omissions': extraction['omissions'],
            }}
    return rows, document


def _extraction(result: ReaderResult, source_path: str) -> dict | None:
    """A native document's decoder, the place in the file of each of its headings, and what it left out: each reason,
    and each note with its measure, extent and place. None for a file no decoder reads."""
    from daecore.document_extraction.level import decoder_identity
    from daecore.document_extraction.providers import document_format
    from daecore.document_formats import DOCUMENT_EXTRACTION_SUFFIXES

    suffix = PurePosixPath(source_path).suffix.lower()
    if suffix not in DOCUMENT_EXTRACTION_SUFFIXES:
        return None
    format = document_format(suffix)
    starts = {unit.span.start: unit for unit in result.units if unit.kind == 'heading'}
    notes = []
    for note in result.notes:
        if note.kind == 'omission':
            place = {name: value for name in ('page', 'slide', 'part', 'block')
                     if (value := getattr(note.location, name)) is not None}
            notes.append({'reason': note.reason, 'measure': note.measure, 'extent': note.extent,
                          **({'location': place} if place else {})})
    return {
        'format': format, **decoder_identity(format),
        'sections': [{'heading': section.title, 'location': _locations([starts[section.span.start].location])[0]}
                     for section in result.outline],
        'omissions': sorted({note['reason'] for note in notes}),
        'omission_notes': notes,
    }


def _locations(locations) -> list[dict]:
    """Places in a native file, in order, each page or slide once and each part's blocks as one range."""
    places: list[dict] = []
    for location in locations:
        location: SourceLocation
        if location.page is not None:
            place = {'page': location.page, 'block': 1}
        elif location.slide is not None:
            place = {'slide': location.slide}
        elif location.part is not None:
            last = places[-1] if places else None
            if last is not None and last.get('part') == location.part:
                last['block_end'] = max(last['block_end'], location.block or 1)
                continue
            place = {'part': location.part, 'block_start': location.block or 1, 'block_end': location.block or 1}
        else:
            last = places[-1] if places else None
            if last is not None and 'element_start' in last:
                last['element_end'] = max(last['element_end'], location.block or 1)
                continue
            place = {'element_start': location.block or 1, 'element_end': location.block or 1}
        if not places or places[-1] != place:
            places.append(place)
    return places


def source_map(passage: Passage) -> list[list]:
    """Where each run of a passage's text that lies in its document text lies there (``documents.source_maps``): its
    own words, and a line its decoder wrote, marked. Generated text, such as the frame, a repeated header or a
    copied cell, has no place of its own and is left out."""
    runs, at = [], 0
    for run in passage.runs:
        end = at + len(run.text)
        if run.kind != 'generated':
            entry = [at, end, run.origin.start, run.origin.end]
            mark = maps.VALUE if run.kind == 'value' else maps.GENERATED if run.role else None
            runs.append([*entry, mark] if mark else entry)
        at = end
    return runs


def _frame_length(passage: Passage) -> int:
    """The characters of the frame that opens a passage: the file's title lead and the section's heading path.

    A repeated table header, a reopened fence and a record's labels are the passage's own text, so they are shown.
    """
    length = 0
    for run in passage.runs:
        if run.kind != 'generated' or run.role not in _FRAME_ROLES:
            break
        length += len(run.text)
    return length


__all__ = ['PackedRead', 'ReadOutcome', 'discovered_text', 'file_date', 'file_document', 'read_file', 'reader_for',
           'source_map', 'stored_file']
