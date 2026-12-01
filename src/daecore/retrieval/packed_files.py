"""A file read through its document reader and packed: the passages and document the index stores for it.

The ingestion step reads every file of these formats here, and a proof that needs such a file's document reads it
the same way, so the file's text, date, notes, passages and document all come from one decoding of the captured
bytes. Other formats keep the parser path until they have a reader.
"""
from __future__ import annotations

import logging
from contextlib import closing, nullcontext
from dataclasses import dataclass

from daecore.chunk_identity import passage_content_hash
from daecore.chunking.packer import PackedFile, pack_text
from daecore.classifier.inputs import input_digest, section_input
from daecore.documents.model import ReaderResult
from daecore.documents.ranges import Passage
from daecore.documents.readers import FileReader, file_reader
from daecore.evidence_dates import CORPUS_DATE_BASIS_KEY
from daecore.input_budget import DocumentLimitExceeded, charge, parsing_budget
from daecore.retrieval.build.source import source_path_to_abs
from daecore.retrieval.corpus_date import GitState, parse_frontmatter, resolve_corpus_date
from daecore.retrieval.document_projection import CorpusPass, document_for_reader
from daecore.stage_timings import stage
from daecore.storage.index.document_writers import IndexedDocument
from daecore.storage.index.schema import (
    corpus_revision_identity,
    stable_atom_identity,
    stable_source_uid,
)

# The head the date rules read: front matter and a dated header sit near the top of a file.
_DATE_HEAD_CHARS = 4096
# The generated text a passage's frame holds; display shows a file's frame once, not on every passage.
_FRAME_ROLES = frozenset({'title lead', 'heading path'})


def reader_for(source, source_path: str) -> FileReader | None:
    """The reader for one file of this source, or None while its format keeps the parser path."""
    return file_reader(source_path, declared=source.origin != 'discovered')


@dataclass(frozen=True)
class ReadOutcome:
    """What the ledger records of one read through a reader."""

    disposition: str
    reason: str | None
    input_content_hash: str
    replaced_count: int = 0
    first_replacements: tuple[int, ...] = ()
    cause: str | None = None


@dataclass(frozen=True)
class PackedRead:
    """One read of captured bytes: the reader's result, its passages when it parsed any, and its ledger outcome."""

    result: ReaderResult
    packed: PackedFile | None
    outcome: ReadOutcome


def read_file(reader: FileReader, raw: bytes, *, source, source_path: str, workspace_id: str,
              geometry=None) -> PackedRead:
    """Read captured bytes and, given passage geometry, pack what they give, under one parse budget.

    A limit, the reader's or the packer's, raises ``DocumentLimitExceeded`` with its cause.
    """
    with parsing_budget(source_path):
        # The parsers charged as much for the text they kept.
        charge(allocation=4 * len(raw), output=len(raw))
        with stage('structure'):
            result = reader.read(raw, source_path, dict(source.parser_options or {}))
        if result.disposition == 'limit':
            _raise_limit(source_path, result.cause, result.reason)
        packed = None
        if result.disposition == 'parsed' and geometry is not None:
            with stage('packing'):
                packed = pack_text(result, counter=geometry.counter, max_total_tokens=geometry.max_total_tokens,
                                   workspace_id=workspace_id, source_path=source_path)
    if packed is not None and packed.limit is not None:
        _raise_limit(source_path, packed.limit.cause, packed.limit.reason)
    outcome = _outcome(result, raw)
    if outcome.disposition != 'parsed':
        logging.getLogger(__name__).warning(
            'reader-outcome path=%s reader=%s disposition=%s reason=%s hash=%s', source_path, reader.name,
            outcome.disposition, outcome.reason, outcome.input_content_hash,
            # Counted with the parsers' non-clean files under an active live region, one line per file otherwise.
            extra={'live_aggregate': 'non-clean parser outcomes',
                   'live_aggregate_hint': 'per-file detail via `daecore sources`'},
        )
    return PackedRead(result, packed, outcome)


def _raise_limit(source_path: str, cause: str | None, reason: str | None):
    limit = DocumentLimitExceeded(source_path, reason or 'document limit exceeded')
    limit.cause = cause or DocumentLimitExceeded.cause
    raise limit


def _outcome(result: ReaderResult, raw: bytes) -> ReadOutcome:
    reason = result.reason
    if result.disposition == 'empty' and reason is None:
        reason = 'no_indexable_content' if raw else 'empty_input'
    document = result.document
    return ReadOutcome(result.disposition, reason, document.input_digest.hex(), document.replaced_count,
                       document.first_replacements)


def file_date(config, source_path: str, result: ReaderResult, *, git_state=None, date_cache=None,
              captured=None) -> tuple[str | None, str | None]:
    """The file's date and its basis, read from the head of the reader's text and the repository."""
    key = (str(config.repo_root), source_path)
    if date_cache is not None and key in date_cache:
        return date_cache[key]
    head = result.document.text[:_DATE_HEAD_CHARS]
    owned = git_state is None
    with closing(GitState(paths={source_path_to_abs(config, source_path)})) if owned else nullcontext(git_state) as state:
        dated = resolve_corpus_date(source_path, head, parse_frontmatter(head), repo_root=config.repo_root,
                                    git_state=state, captured=captured)
    if date_cache is not None:
        date_cache[key] = dated
    return dated


def file_document(config, read: PackedRead, *, corpus: CorpusPass, workspace_id: str, source_path: str,
                  git_state=None, date_cache=None, captured=None) -> IndexedDocument:
    """The document one parsed read gives."""
    dated = file_date(config, source_path, read.result, git_state=git_state, date_cache=date_cache, captured=captured)
    return _document(read, dated, corpus=corpus, workspace_id=workspace_id, source_path=source_path)


def _document(read: PackedRead, dated: tuple[str | None, str | None], *, corpus: CorpusPass, workspace_id: str,
              source_path: str) -> IndexedDocument:
    first_seen = corpus.first_indexed(workspace_id=workspace_id, source_path=source_path,
                                      input_sha256=read.outcome.input_content_hash)
    return document_for_reader(workspace_id=workspace_id, source_path=source_path, result=read.result,
                               corpus_date=dated[0], date_basis=dated[1], first_indexed_at=first_seen)


def stored_file(config, source, read: PackedRead, *, corpus: CorpusPass, workspace_id: str, source_path: str,
                git_state=None, captured=None) -> tuple[list[dict], IndexedDocument]:
    """The passage rows and document the index stores for one packed read.

    A packed passage is its own parent, so no parent rows are written. Its first-seen time is the document's: it
    stays while the file's bytes stay the same.
    """
    if read.packed is None:
        raise ValueError('only a packed read gives passages')
    corpus_date, basis = file_date(config, source_path, read.result, git_state=git_state, captured=captured)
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
        'date': result.date, 'title': result.title, 'updated_at': first_seen,
    }
    ordinals: dict[str, int] = {}
    rows = []
    for packed in read.packed.passages:
        text = packed.passage.text
        section = ' > '.join(packed.section_path) or None
        ordinal = ordinals.get(section or '', 0)
        ordinals[section or ''] = ordinal + 1
        content_hash = passage_content_hash(text)
        rows.append({
            **file_fields,
            'id': packed.passage_id, 'passage_occurrence': packed.occurrence,
            'qrel_target_id': packed.relevance_target,
            'atom_identity': stable_atom_identity(source_uid, section, ordinal), 'passage_content_hash': content_hash,
            'parent_id': packed.passage_id, 'parent_qrel_target_id': packed.relevance_target,
            'parent_content_hash': content_hash, 'passage_ordinal': 0, 'passage_count': 1,
            'section_path': section, 'content': text, 'header_length': _frame_length(packed.passage),
            'classifier_input_digest': input_digest(section_input([{'section_path': section, 'content': text}])),
            'corpus_date': corpus_date, CORPUS_DATE_BASIS_KEY: basis,
        })
    return rows, document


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


__all__ = ['PackedRead', 'ReadOutcome', 'file_date', 'file_document', 'read_file', 'reader_for', 'stored_file']
