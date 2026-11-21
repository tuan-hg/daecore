"""Imported file records in the canonical store: read one, replace one, and take deleted memories out.

The schema and what a record holds are in ``imported_file_schema``.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence

from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.canonical.imported_file_schema import FileMember, ImportedFile

_BATCH = 400


def _batches(values: Sequence[str]):
    for offset in range(0, len(values), _BATCH):
        batch = values[offset:offset + _BATCH]
        yield batch, ','.join('?' * len(batch))


def read_file(conn, source_id: str, path: str) -> ImportedFile | None:
    """One file's members, read in one statement so its digest and members are one state's."""
    rows = conn.execute(
        'SELECT f.digest,f.imported_at,m.record_id,m.ordinal,m.incarnation_id,m.passage_digest,m.words_start,'
        'm.words_end FROM imported_files AS f JOIN imported_file_members AS m '
        'ON m.source_id=f.source_id AND m.path=f.path WHERE f.source_id=? AND f.path=? '
        'ORDER BY m.ordinal IS NULL,m.ordinal,m.record_id',
        (source_id, path)).fetchall()
    if not rows:
        return None
    return ImportedFile(rows[0][0], rows[0][1],
                        tuple(FileMember(row[2], *row[4:]) for row in rows if row[3] is not None),
                        tuple(row[2] for row in rows if row[3] is None))


def require_transition(conn, source_id: str, path: str, *, written: Iterable[str], members: Sequence[FileMember],
                       awaiting: Sequence[str]) -> None:
    """Refuse a file's write unless every memory it writes takes a place and is the file's own or new to the store,
    and the file then holds exactly its members before plus the memories it creates: a memory leaves its file only
    when it is deleted. Runs before the write, while the store still shows what it replaces."""
    written = set(written)
    if not written <= {member.record_id for member in members}:
        raise MemoryStoreIntegrityError('an imported file writes a memory it does not place')
    for batch, marks in _batches(sorted(written)):
        taken = conn.execute(
            f'SELECT r.id FROM records AS r LEFT JOIN imported_file_members AS m ON m.record_id=r.id '
            f'WHERE r.id IN ({marks}) AND (m.record_id IS NULL OR m.source_id<>? OR m.path<>?) LIMIT 1',
            (*batch, source_id, path)).fetchone()
        if taken is not None:
            raise MemoryStoreIntegrityError(f'an imported file cannot take over {taken[0]}, which it does not hold')
    before = {row[0] for row in conn.execute(
        'SELECT record_id FROM imported_file_members WHERE source_id=? AND path=?', (source_id, path))}
    if {member.record_id for member in members} | set(awaiting) != before | written:
        raise MemoryStoreIntegrityError('an imported file would gain or lose a memory it neither writes nor deletes')


def write_file(conn, source_id: str, path: str, *, digest: str, imported_at: float,
               members: Sequence[FileMember], awaiting: Sequence[str]) -> None:
    """Make ``members`` the file's accepted version and ``awaiting`` the memories that left it; a file with neither
    keeps no record. Runs in the transaction that writes the passages, after them."""
    conn.execute('DELETE FROM imported_file_members WHERE source_id=? AND path=?', (source_id, path))
    if not members and not awaiting:
        conn.execute('DELETE FROM imported_files WHERE source_id=? AND path=?', (source_id, path))
        return
    conn.execute(
        'INSERT INTO imported_files(source_id,path,digest,imported_at) VALUES(?,?,?,?) '
        'ON CONFLICT(source_id,path) DO UPDATE SET digest=excluded.digest,imported_at=excluded.imported_at',
        (source_id, path, digest, imported_at))
    conn.executemany(
        'INSERT INTO imported_file_members(record_id,source_id,path,ordinal,incarnation_id,passage_digest,'
        'words_start,words_end) VALUES(?,?,?,?,?,?,?,?)',
        [*((member.record_id, source_id, path, ordinal, member.incarnation_id, member.passage_digest,
            member.words_start, member.words_end) for ordinal, member in enumerate(members)),
         *((record_id, source_id, path, None, None, None, None, None) for record_id in awaiting)])
    # Every member names a memory the store holds, and a placed one names it as this transaction leaves it.
    stray = conn.execute(
        'SELECT count(*) FROM imported_file_members AS m LEFT JOIN records AS r ON r.id=m.record_id '
        'WHERE m.source_id=? AND m.path=? AND (r.id IS NULL OR m.incarnation_id<>r.incarnation_id)',
        (source_id, path)).fetchone()[0]
    if stray:
        raise MemoryStoreIntegrityError('an imported file names a memory the store does not hold as written')


def forget_records(conn, record_ids: Iterable[str]) -> None:
    """Take deleted memories out of their files. One that had a place leaves an accepted version that no longer says
    what its file holds: the file keeps no digest, and its other members lose their places, to be claimed again only
    by an exact return. A file left with no member keeps no record."""
    files: set[tuple[str, str]] = set()
    placed: set[tuple[str, str]] = set()
    for batch, marks in _batches(sorted(set(record_ids))):
        for source_id, path, ordinal in conn.execute(
                f'SELECT source_id,path,ordinal FROM imported_file_members WHERE record_id IN ({marks})', batch):
            files.add((source_id, path))
            if ordinal is not None:
                placed.add((source_id, path))
        conn.execute(f'DELETE FROM imported_file_members WHERE record_id IN ({marks})', batch)
    for source_id, path in sorted(placed):
        conn.execute('UPDATE imported_files SET digest=NULL WHERE source_id=? AND path=?', (source_id, path))
        conn.execute('UPDATE imported_file_members SET ordinal=NULL,incarnation_id=NULL,passage_digest=NULL,'
                     'words_start=NULL,words_end=NULL WHERE source_id=? AND path=?', (source_id, path))
    for source_id, path in sorted(files):
        conn.execute('DELETE FROM imported_files WHERE source_id=? AND path=? AND NOT EXISTS (SELECT 1 FROM '
                     'imported_file_members AS m WHERE m.source_id=? AND m.path=?)', (source_id, path, source_id, path))


def forget_source(conn, source_id: str) -> None:
    """Drop every file record of one source."""
    conn.execute('DELETE FROM imported_file_members WHERE source_id=?', (source_id,))
    conn.execute('DELETE FROM imported_files WHERE source_id=?', (source_id,))
