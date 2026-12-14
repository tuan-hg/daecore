"""Imported file records in the canonical store: read one, replace one, take deleted memories out, and queue each
change's publication to search.

The schema and what a record holds are in ``imported_file_schema``.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence

from daecore.memory.canonical.errors import MemoryStoreIntegrityError
from daecore.memory.canonical.imported_file_schema import (
    FileMember,
    FilePlace,
    FilePublication,
    ImportedFile,
)
from daecore.memory.records.schema import format_time, utc_now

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


_PLACE = ('SELECT m.record_id,f.source_id,f.path,f.digest,m.words_start,m.words_end,f.imported_at '
          'FROM imported_file_members AS m JOIN imported_files AS f ON f.source_id=m.source_id AND f.path=m.path ')


def _place(row) -> FilePlace:
    return FilePlace(row[1], row[2], row[3], (row[4], row[5]) if row[4] is not None else None, row[6])


def read_place(conn, record_id: str) -> FilePlace | None:
    """Where one imported memory is in its file, read in one statement; None for a memory of no file."""
    row = conn.execute(_PLACE + 'WHERE m.record_id=?', (record_id,)).fetchone()
    return _place(row) if row is not None else None


def read_placed(conn) -> dict[str, FilePlace]:
    """Every imported memory with a place in its file's accepted version, by id, read in one statement."""
    return {row[0]: _place(row) for row in conn.execute(_PLACE + 'WHERE m.ordinal IS NOT NULL')}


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


def _packing_key(source_id: str, path: str) -> str:
    identity = json.dumps([source_id, path], separators=(',', ':')).encode()
    return 'native_packing:' + hashlib.sha256(identity).hexdigest()


def packing_receipt(conn, source_id: str, path: str) -> str | None:
    """Optional proof of the last complete parse. A missing or damaged value is a cache miss."""
    row = conn.execute(
        "SELECT CAST(value AS BLOB) FROM runtime_state WHERE key=? AND typeof(value)='text' "
        "AND length(CAST(value AS BLOB))=64", (_packing_key(source_id, path),),
    ).fetchone()
    return row[0].decode('ascii', errors='replace') if row else None


def set_packing_receipt(conn, source_id: str, path: str, receipt: str | None) -> None:
    """Keep at most one digest per accepted file, in the same transaction as its membership."""
    key = _packing_key(source_id, path)
    if receipt is None:
        conn.execute('DELETE FROM runtime_state WHERE key=?', (key,))
    else:
        conn.execute('INSERT INTO runtime_state(key,value) VALUES(?,?) '
                     'ON CONFLICT(key) DO UPDATE SET value=excluded.value', (key, receipt))


def write_file(conn, source_id: str, path: str, *, digest: str, imported_at: float,
               members: Sequence[FileMember], awaiting: Sequence[str], packing_receipt: str | None = None) -> None:
    """Make ``members`` the file's accepted version and ``awaiting`` the memories that left it; a file with neither
    keeps no record. Runs in the transaction that writes the passages, after them."""
    _owe_publication(conn, source_id, path)
    set_packing_receipt(conn, source_id, path, packing_receipt if members and not awaiting else None)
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
        # A waiting memory is in no search document; one that had a place changes its file's.
        _owe_publication(conn, source_id, path)
        conn.execute('UPDATE imported_files SET digest=NULL WHERE source_id=? AND path=?', (source_id, path))
        conn.execute('UPDATE imported_file_members SET ordinal=NULL,incarnation_id=NULL,passage_digest=NULL,'
                     'words_start=NULL,words_end=NULL WHERE source_id=? AND path=?', (source_id, path))
    for source_id, path in sorted(files):
        set_packing_receipt(conn, source_id, path, None)
        conn.execute('DELETE FROM imported_files WHERE source_id=? AND path=? AND NOT EXISTS (SELECT 1 FROM '
                     'imported_file_members AS m WHERE m.source_id=? AND m.path=?)', (source_id, path, source_id, path))


def move_source(conn, from_id: str, to_id: str, *, moving: set[str]) -> None:
    """Give every file record of ``from_id`` to ``to_id``. A file both hold keeps the later accepted version, and
    the other version's memories leave it to await withdrawal. Search drops each file under ``from_id`` and takes it
    under ``to_id``. Runs in the transaction that rewrites the memories' source identity, after them; refuses when
    a memory of a moving file, such as a held one, is not among the ``moving`` record ids, so none moves."""
    paths = [path for (path,) in conn.execute('SELECT path FROM imported_files WHERE source_id=?', (from_id,))]
    files = {path: read_file(conn, from_id, path) for path in paths}
    left = {member.record_id for moved in files.values() if moved for member in moved.members} - moving
    if left:
        raise ValueError(f'{len(left)} of its memories could not move with their files, such as a held one')
    forget_source(conn, from_id)
    for path, moved in files.items():
        if moved is None:
            continue  # A file with no memory keeps no record.
        kept = read_file(conn, to_id, path)
        newer, older = (moved, kept) if kept is None or moved.imported_at > kept.imported_at else (kept, moved)
        departed = () if older is None else (*older.awaiting, *(member.record_id for member in older.members))
        write_file(conn, to_id, path, digest=newer.digest, imported_at=newer.imported_at, members=newer.members,
                   awaiting=sorted({*newer.awaiting, *departed}))


def forget_source(conn, source_id: str) -> None:
    """Drop every file record of one source, each owing the publication that takes its document out of search."""
    for (path,) in conn.execute('SELECT path FROM imported_files WHERE source_id=?', (source_id,)).fetchall():
        set_packing_receipt(conn, source_id, path, None)
        _owe_publication(conn, source_id, path)
    conn.execute('DELETE FROM imported_file_members WHERE source_id=?', (source_id,))
    conn.execute('DELETE FROM imported_files WHERE source_id=?', (source_id,))


def owe_member_publication(conn, record_id: str) -> None:
    """Queue the publication of the file in which ``record_id`` holds a place, if it holds one."""
    row = conn.execute('SELECT source_id,path FROM imported_file_members WHERE record_id=? AND ordinal IS NOT NULL',
                       (record_id,)).fetchone()
    if row is not None:
        _owe_publication(conn, row[0], row[1])


def owe_every_publication(conn) -> None:
    """Queue every recorded file's publication, as an update does to publish each file again."""
    for source_id, path in conn.execute('SELECT source_id,path FROM imported_files').fetchall():
        _owe_publication(conn, source_id, path)


def _owe_publication(conn, source_id: str, path: str) -> None:
    """Queue the file's publication to search, replacing any queued before it with a fresh sequence number."""
    conn.execute('DELETE FROM imported_file_publications WHERE source_id=? AND path=?', (source_id, path))
    conn.execute('INSERT INTO imported_file_publications(source_id,path,enqueued_at) VALUES(?,?,?)',
                 (source_id, path, format_time(utc_now())))


def pending_publications(conn, *, limit: int | None = None, max_attempts: int | None = None,
                         due_at: float | None = None) -> list[FilePublication]:
    """Queued file publications, oldest first; ``max_attempts`` leaves out those that failed that often, and
    ``due_at`` those waiting to read their file again until a later time."""
    sql = 'SELECT seq,source_id,path,enqueued_at,attempts,last_error,retry_at FROM imported_file_publications WHERE 1'
    parameters: list = []
    if max_attempts is not None:
        sql += ' AND attempts < ?'
        parameters.append(int(max_attempts))
    if due_at is not None:
        sql += ' AND (retry_at IS NULL OR retry_at <= ?)'
        parameters.append(float(due_at))
    # Work never paused comes first, then paused work by when it is due, so files that keep failing to read never
    # hold the rest back.
    sql += ' ORDER BY retry_at IS NOT NULL, retry_at, seq'
    if limit is not None:
        sql += ' LIMIT ?'
        parameters.append(max(0, int(limit)))
    return [FilePublication(*row) for row in conn.execute(sql, parameters).fetchall()]


def publication_current(conn, seq: int) -> bool:
    """Whether ``seq`` is still its file's queued publication: a newer change replaces it."""
    return conn.execute('SELECT 1 FROM imported_file_publications WHERE seq=?', (seq,)).fetchone() is not None


def complete_publication(conn, seq: int) -> None:
    """Acknowledge one publication by its own number, so a newer one queued meanwhile stays."""
    conn.execute('DELETE FROM imported_file_publications WHERE seq=?', (seq,))


def publication_failure(conn, seq: int, error: str, *, spend_attempt: bool, retry_at: float | None = None) -> None:
    """Note a failed publication; an attempt is spent unless the failure was the environment's, and ``retry_at``
    holds one that could not read its file until then."""
    message = error[:2000]
    if spend_attempt:
        conn.execute('UPDATE imported_file_publications SET attempts=attempts+1,last_error=? WHERE seq=?',
                     (message, seq))
    elif retry_at is not None:
        conn.execute('UPDATE imported_file_publications SET last_error=?,retry_at=? WHERE seq=?',
                     (message, float(retry_at), seq))
    else:
        conn.execute('UPDATE imported_file_publications SET last_error=? WHERE seq=? AND '
                     '(last_error IS NULL OR last_error<>?)', (message, seq, message))
