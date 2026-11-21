"""Canonical, machine-local records of imported agent memory files; transfer never carries them.

Every imported memory is a member of one file of its source, named as an indexed
document is: its source's identity and its path within that source. Once the
importer has read the file, its record holds the accepted version: the digest of
the bytes it read and cut, when it did, and the placed members, the passages in
file order, each with the memory it is, that memory's incarnation, the passage's
digest and where the passage's own words lie in the normalized file text, as
UTF-8 byte offsets. A memory that left the file stays a member, with no place,
while it awaits withdrawal, so a refresh finds it by id however the file is
reached. A file keeps its record while it has a member.

The importer writes a file's record in the same transaction as the passages that
changed, so a reader never sees members that disagree with the stored memories.
A deleted memory leaves its file. One that had a place leaves an accepted
version that no longer says what the file holds: the record keeps no digest, and
its other members lose their places, to be claimed again only by an exact
return. Every record of a source goes when the source is disconnected.

Every change to a file's record owes the search index one publication of that
file, queued in the same transaction under the file's name, and so does each
search update owed to a memory with a place in it: only a publication puts a
memory in its file's document. A newer change replaces the queued one with a
fresh sequence number, and a publisher acknowledges only the number it read, so
a slow publication of older state never clears a newer one. A publication that
cannot read its file keeps its place, spends no retry and waits until
``retry_at``. The queue is derived work: a restore does not carry it.
"""
from dataclasses import dataclass

from daecore.evidence_identity import EvidenceKind, sql_reference_check

_RECORD_CHECK = sql_reference_check('record_id', EvidenceKind.IMPORTED)


def _digest(column):
    return f"length({column})=64 AND {column} NOT GLOB '*[^0-9a-f]*'"


def _count(column, *, least):
    return f"{column} INTEGER CHECK ({column} IS NULL OR (typeof({column})='integer' AND {column}>={least}))"


IMPORTED_FILE_TABLES = {
    'imported_files': f"""CREATE TABLE IF NOT EXISTS imported_files (
    source_id TEXT NOT NULL CHECK (length(source_id)>0),
    path TEXT NOT NULL CHECK (length(path)>0),
    digest TEXT CHECK (digest IS NULL OR ({_digest('digest')})),
    imported_at REAL NOT NULL CHECK (typeof(imported_at) IN ('integer','real')
        AND imported_at BETWEEN -62135596800 AND 253402300800),
    PRIMARY KEY (source_id, path)
) WITHOUT ROWID""",
    'imported_file_members': f"""CREATE TABLE IF NOT EXISTS imported_file_members (
    record_id TEXT PRIMARY KEY CHECK ({_RECORD_CHECK}),
    source_id TEXT NOT NULL,
    path TEXT NOT NULL,
    {_count('ordinal', least=0)},
    incarnation_id TEXT CHECK (incarnation_id IS NULL OR ({_digest('incarnation_id')})),
    passage_digest TEXT CHECK (passage_digest IS NULL OR ({_digest('passage_digest')})),
    {_count('words_start', least=0)},
    words_end INTEGER CHECK (words_end IS NULL OR (typeof(words_end)='integer' AND words_end>=words_start)),
    CHECK ((ordinal IS NULL)=(incarnation_id IS NULL) AND (ordinal IS NULL)=(passage_digest IS NULL)
        AND (ordinal IS NULL)=(words_start IS NULL) AND (ordinal IS NULL)=(words_end IS NULL)),
    UNIQUE (source_id, path, ordinal)
) WITHOUT ROWID""",
    'imported_file_publications': """CREATE TABLE IF NOT EXISTS imported_file_publications (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id TEXT NOT NULL CHECK (length(source_id)>0),
    path TEXT NOT NULL CHECK (length(path)>0),
    enqueued_at TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (typeof(attempts)='integer' AND attempts>=0),
    last_error TEXT,
    retry_at REAL,
    UNIQUE (source_id, path)
)""",
}


@dataclass(frozen=True, slots=True)
class FileMember:
    """One passage of an accepted version: the memory it is, and where its own words lie in the file."""

    record_id: str
    incarnation_id: str
    passage_digest: str
    words_start: int
    words_end: int


@dataclass(frozen=True, slots=True)
class ImportedFile:
    """An imported file's members: its accepted version, as the digest of the bytes read (None once a placed member
    was deleted), when, and the placed members in file order; and the memories awaiting withdrawal, by id."""

    digest: str | None
    imported_at: float
    members: tuple[FileMember, ...]
    awaiting: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FilePlace:
    """Where one imported memory is: its file, that file's accepted version (None once a placed member was deleted)
    and when it was imported, and where the memory's own words lie in it, as UTF-8 byte offsets of the normalized
    text (None while it awaits withdrawal)."""

    source_id: str
    path: str
    digest: str | None
    words: tuple[int, int] | None
    imported_at: float


@dataclass(frozen=True, slots=True)
class FilePublication:
    """One imported file the search index owes a publication, under the sequence number that acknowledges it."""

    seq: int
    source_id: str
    path: str
    enqueued_at: str
    attempts: int
    last_error: str | None
    retry_at: float | None
