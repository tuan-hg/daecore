"""Canonical, machine-local versions of imported agent memory files; transfer never carries them.

An imported file has one accepted version while it holds passages: the digest
of the bytes the importer read and cut, when it did, and its members, the
passages in file order, each with the memory it is, that memory's incarnation,
the passage's digest and where the passage's own words lie in the normalized
file text, as UTF-8 byte offsets. A file is named as an indexed document is: its
source's identity and its path within that source. The importer writes a
file's version in the same transaction as the passages that changed, so a
reader never sees members that disagree with the stored memories. A file that
holds no passages has no version, and a memory leaves its file's members when
it is deleted.
"""
from dataclasses import dataclass

from daecore.evidence_identity import EvidenceKind, sql_reference_check

_RECORD_CHECK = sql_reference_check('record_id', EvidenceKind.IMPORTED)


def _digest(column):
    return f"length({column})=64 AND {column} NOT GLOB '*[^0-9a-f]*'"


def _count(column, *, least):
    return f"{column} INTEGER NOT NULL CHECK (typeof({column})='integer' AND {column}>={least})"


IMPORTED_FILE_TABLES = {
    'imported_files': f"""CREATE TABLE IF NOT EXISTS imported_files (
    source_id TEXT NOT NULL CHECK (length(source_id)>0),
    path TEXT NOT NULL CHECK (length(path)>0),
    {_count('version', least=1)},
    digest TEXT NOT NULL CHECK ({_digest('digest')}),
    imported_at REAL NOT NULL CHECK (typeof(imported_at) IN ('integer','real')
        AND imported_at BETWEEN -62135596800 AND 253402300800),
    PRIMARY KEY (source_id, path)
) WITHOUT ROWID""",
    'imported_file_members': f"""CREATE TABLE IF NOT EXISTS imported_file_members (
    source_id TEXT NOT NULL,
    path TEXT NOT NULL,
    {_count('ordinal', least=0)},
    record_id TEXT NOT NULL UNIQUE CHECK ({_RECORD_CHECK}),
    incarnation_id TEXT NOT NULL CHECK ({_digest('incarnation_id')}),
    passage_digest TEXT NOT NULL CHECK ({_digest('passage_digest')}),
    {_count('words_start', least=0)},
    words_end INTEGER NOT NULL CHECK (typeof(words_end)='integer' AND words_end>=words_start),
    PRIMARY KEY (source_id, path, ordinal)
) WITHOUT ROWID""",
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
class FileVersion:
    """A file's accepted version: its number, the digest of the bytes read, when, and its members in file order."""

    version: int
    digest: str
    imported_at: float
    members: tuple[FileMember, ...]
