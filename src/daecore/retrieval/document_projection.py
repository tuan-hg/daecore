"""The document an index records for one read file, and the file dates a build inherits.

Every file whose passages the index stores gets exactly one document, built from
the same read: a text document's outline comes from the text its passages were
cut from, and every document binds the reader input's hash. Full, cold,
workspace and per-file builds each open one :class:`CorpusPass`, so each of them
records the same document for the same bytes.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime

from daecore.documents.hygiene import HygieneEvidence
from daecore.documents.identity import document_id
from daecore.documents.model import ReaderResult
from daecore.documents.outline import explicit_text_outline, outline_document
from daecore.evidence_dates import CORPUS_DATE_BASIS_KEY, source_date
from daecore.storage.index.document_writers import IndexedDocument
from daecore.time_utils import format_time


@dataclass(frozen=True)
class PreviousDocumentDate:
    input_sha256: str
    first_indexed_at: str


def read_previous_document_dates(conn, *, file: tuple[str, str] | None = None,
                                 ) -> dict[tuple[str, str], PreviousDocumentDate]:
    """Carry verified whole-file observation dates into a rebuild, independently of passages.

    The predecessor before document dates has no such evidence. Its passage
    timestamps cannot date bytes its parser did not include in those passages.
    ``file``, a workspace and a path, reads that one file's date by its document id.
    """
    columns = {str(row[1]) for row in conn.execute('PRAGMA table_xinfo(documents)')}
    if 'first_indexed_at' not in columns:
        return {}
    keyed, values = (' AND id = ?', (document_id(*file),)) if file is not None else ('', ())
    return {(row[0], row[1]): PreviousDocumentDate(bytes(row[2]).hex(), row[3])
            for row in conn.execute('SELECT workspace_id, source_path, input_sha256_bytes, first_indexed_at FROM documents '
                                    f"WHERE origin='corpus'{keyed}", values)}


def first_indexed(previous_dates: Mapping[tuple[str, str], PreviousDocumentDate] | None, *, workspace_id: str,
                  source_path: str, input_sha256: str, observed_at: str) -> str:
    """When these bytes of the file were first indexed: kept while they stay the same, else now."""
    previous = (previous_dates or {}).get((workspace_id, source_path))
    return previous.first_indexed_at if previous is not None and previous.input_sha256 == input_sha256 else observed_at


def document_for_reader(*, workspace_id: str, source_path: str, result: ReaderResult, corpus_date: str | None,
                        date_basis: str | None, first_indexed_at: str, extraction: dict | None = None
                        ) -> IndexedDocument:
    """The document a reader's result gives: stored as the reader says, as text with its outline or as records.

    Its text, outline and digest come from the reader's one decoding of the captured bytes. ``extraction`` names a
    native document's decoder, the place of each heading in the original file, and what the decoder left out.
    """
    if result.storage_kind == 'records':
        outline = None
    elif result.storage_kind == 'markdown':
        outline = outline_document(result.document.text, markdown=True)
    else:
        outline = explicit_text_outline(result)
    dates = source_date({'corpus_date': corpus_date, CORPUS_DATE_BASIS_KEY: date_basis,
                         'updated_at': first_indexed_at})
    document = IndexedDocument(
        workspace_id=workspace_id,
        source_path=source_path,
        corpus_state='live',
        input_sha256=result.document.input_digest.hex(),
        outline=outline,
        record_units=tuple(result.retained_units) if outline is None else None,
        recorded_at=dates['recorded_at'],
        time_basis=dates['time_basis'],
        first_indexed_at=first_indexed_at,
        extraction=extraction,
        hygiene=HygieneEvidence.from_reader(result),
    )
    if document.format != result.storage_kind:
        raise AssertionError('the stored document format differs from its reader storage kind')
    return document


@dataclass(frozen=True)
class CorpusPass:
    """One build's reading of its source files: when it saw them, and what it inherits."""

    observed_at: str
    previous_dates: Mapping[tuple[str, str], PreviousDocumentDate]

    @classmethod
    def without_history(cls, *, at: float) -> CorpusPass:
        """Read documents for a live dependency proof without consulting an index."""
        return cls(format_time(datetime.fromtimestamp(at, tz=UTC)), {})

    @classmethod
    def for_file(cls, conn, *, workspace_id: str, source_path: str, at: float, earlier=None) -> CorpusPass:
        """A pass over one file that inherits only that file's date, read by its key.

        Its cost does not grow with the index, so a single file's update stays as cheap in a large index as in
        a small one. ``earlier``, a connection to the generation before the one ``conn`` writes, gives the file's
        date when ``conn`` holds none, as in a build that started empty.
        """
        file = (workspace_id, source_path)
        dates = read_previous_document_dates(conn, file=file)
        if earlier is not None and not dates:
            dates = read_previous_document_dates(earlier, file=file)
        return cls(format_time(datetime.fromtimestamp(at, tz=UTC)), dates)

    def first_indexed(self, *, workspace_id: str, source_path: str, input_sha256: str) -> str:
        """When this pass's file bytes were first indexed."""
        return first_indexed(self.previous_dates, workspace_id=workspace_id, source_path=source_path,
                             input_sha256=input_sha256, observed_at=self.observed_at)


__all__ = ['CorpusPass', 'document_for_reader', 'first_indexed', 'read_previous_document_dates']
