"""Imported file versions in the canonical store: read one, replace one, and drop deleted members.

The schema and what a version holds are in ``imported_file_schema``.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.canonical.imported_file_schema import FileMember, FileVersion


def read_version(conn, source_id: str, path: str) -> FileVersion | None:
    row = conn.execute('SELECT version,digest,imported_at FROM imported_files WHERE source_id=? AND path=?',
                       (source_id, path)).fetchone()
    if row is None:
        return None
    members = tuple(FileMember(*member) for member in conn.execute(
        'SELECT record_id,incarnation_id,passage_digest,words_start,words_end FROM imported_file_members '
        'WHERE source_id=? AND path=? ORDER BY ordinal', (source_id, path)))
    return FileVersion(row[0], row[1], row[2], members)


def write_version(conn, source_id: str, path: str, *, digest: str, imported_at: float,
                  members: Sequence[FileMember]) -> None:
    """Make ``members`` the file's accepted version, numbered after the one it replaces; a file that holds no
    passages keeps no version. Runs in the transaction that writes the passages, after them."""
    conn.execute('DELETE FROM imported_file_members WHERE source_id=? AND path=?', (source_id, path))
    if not members:
        conn.execute('DELETE FROM imported_files WHERE source_id=? AND path=?', (source_id, path))
        return
    conn.execute(
        'INSERT INTO imported_files(source_id,path,version,digest,imported_at) VALUES(?,?,1,?,?) '
        'ON CONFLICT(source_id,path) DO UPDATE SET version=version+1,digest=excluded.digest,'
        'imported_at=excluded.imported_at', (source_id, path, digest, imported_at))
    conn.executemany(
        'INSERT INTO imported_file_members(source_id,path,ordinal,record_id,incarnation_id,passage_digest,'
        'words_start,words_end) VALUES(?,?,?,?,?,?,?,?)',
        ((source_id, path, ordinal, member.record_id, member.incarnation_id, member.passage_digest,
          member.words_start, member.words_end) for ordinal, member in enumerate(members)))
    # A member names the memory as this transaction leaves it, or the version is not accepted.
    stray = conn.execute(
        'SELECT count(*) FROM imported_file_members AS m LEFT JOIN records AS r ON r.id=m.record_id '
        'WHERE m.source_id=? AND m.path=? AND (r.id IS NULL OR r.incarnation_id<>m.incarnation_id)',
        (source_id, path)).fetchone()[0]
    if stray:
        raise MemoryStoreIntegrityError('an imported file version names a memory the store does not hold as written')


def forget_records(conn, record_ids: Iterable[str]) -> None:
    """Take deleted memories out of their files' members; a file left with none keeps no version."""
    ordered = sorted(record_ids)
    for offset in range(0, len(ordered), 400):
        batch = ordered[offset:offset + 400]
        conn.execute(f'DELETE FROM imported_file_members WHERE record_id IN ({",".join("?" * len(batch))})', batch)
    conn.execute('DELETE FROM imported_files WHERE NOT EXISTS (SELECT 1 FROM imported_file_members AS m '
                 'WHERE m.source_id=imported_files.source_id AND m.path=imported_files.path)')
