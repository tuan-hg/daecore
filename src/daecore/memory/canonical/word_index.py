"""Whether the word indexes agree with the records they were built from, and their rebuild.

Exact-word reads search two FTS5 tables: one over record bodies and one over
the words of each memory's notes. The body index holds no text of its own:
triggers on ``records`` keep it in step. The note index keeps one row per
memory with notes, written with the memory's query row. A writer that
bypasses either leaves a memory that exact-word reads cannot find, or find
by words it no longer holds, with nothing else noticing.

Three comparisons exist because they need different access. ``entry_faults``
reads only, so Doctor can run it: it finds a record without an entry and an
entry without a record, in both indexes, decoding only noted records to learn
which owe a note entry. ``note_faults`` decodes each noted record to compare
its note entry with its notes, so only the full inspection and the repair run
it. ``text_error`` is FTS5's own comparison of every
indexed word with the text it was built from, then the note comparison;
SQLite runs FTS5's only inside a write transaction, so it belongs to the
callers that hold the store's write lock.
"""
from __future__ import annotations

import json

from daecore.storage.database import DB_ERRORS


def entry_faults(conn) -> int:
    """Records an index does not list, plus entries whose record is gone or has no notes.

    A noted record owes a note entry only when its stored payload still gives note words, read by
    the same function the rebuild writes them with, so a damaged or held record whose notes no
    longer read owes none.
    """
    body = int(conn.execute(
        'SELECT (SELECT COUNT(*) FROM (SELECT rowid FROM records EXCEPT SELECT id FROM records_fts_docsize))'
        ' + (SELECT COUNT(*) FROM (SELECT id FROM records_fts_docsize EXCEPT SELECT rowid FROM records))',
    ).fetchone()[0])
    noted = {rowid: payload for rowid, payload in conn.execute(
        'SELECT q.rowid, r.payload FROM record_queries q JOIN records r ON r.rowid = q.rowid'
        ' WHERE q.noted_at IS NOT NULL')}
    owed = {rowid for rowid, payload in noted.items() if _note_words(payload) is not None}
    entries = {rowid for (rowid,) in conn.execute('SELECT id FROM notes_fts_docsize')}
    return body + len(owed - entries) + len(entries - noted.keys())


def _note_words(payload) -> str | None:
    """A stored payload's note words as the note index holds them, or None when it gives none."""
    from daecore.memory.canonical.query_projection import notes_text

    try:
        values = json.loads(payload)
        return notes_text(values) if isinstance(values, dict) else None
    except (ValueError, KeyError, TypeError):
        return None


def note_faults(conn) -> int:
    """Note entries whose words differ from the notes stored on their record."""
    return sum(_note_words(payload) != content for payload, content in conn.execute(
        'SELECT r.payload, n.content FROM notes_fts n JOIN records r ON r.rowid = n.rowid'))


def text_error(conn) -> str | None:
    """SQLite's reason the indexed words differ from the text they were built from, else None.

    The caller holds a write transaction; the comparison itself changes nothing.
    """
    for table in ('records_fts', 'notes_fts'):
        try:
            conn.execute(f"INSERT INTO {table}({table}, rank) VALUES('integrity-check', 1)")
        except DB_ERRORS as error:
            return str(error) or 'the comparison failed without a reason'
    changed = note_faults(conn)
    return f'{changed} note entries differ from the notes they were built from' if changed else None


def rebuild(conn) -> None:
    """Replace every entry with one built from the stored text and notes, inside the caller's write transaction."""
    from daecore.memory.canonical.query_projection import write_record_notes

    conn.execute("INSERT INTO records_fts(records_fts) VALUES('rebuild')")
    conn.execute('DELETE FROM notes_fts')
    for rowid, payload in conn.execute('SELECT rowid, payload FROM records').fetchall():
        try:
            values = json.loads(payload)
        except ValueError:
            continue  # An unreadable payload is held; it has no notes to search.
        if isinstance(values, dict):
            write_record_notes(conn, rowid, values)


__all__ = ['entry_faults', 'note_faults', 'rebuild', 'text_error']
