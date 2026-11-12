"""Whether the word index agrees with the records it was built from, and its rebuild.

The word index is the FTS5 table over record bodies that exact-word reads
search. It holds no text of its own: triggers on ``records`` keep it in step,
so a writer that bypasses them leaves a memory that exact-word reads cannot
find, or find by words it no longer holds, with nothing else noticing.

Two comparisons exist because they need different access. ``entry_faults``
reads only, so Doctor can run it: it finds a record without an entry and an
entry without a record. ``text_error`` is FTS5's own comparison of every
indexed word with the stored text; SQLite runs it only inside a write
transaction, so it belongs to the callers that hold the store's write lock.
"""
from __future__ import annotations

from daecore.storage.database import DB_ERRORS


def entry_faults(conn) -> int:
    """Records the word index does not list, plus entries whose record is gone."""
    return int(conn.execute(
        'SELECT (SELECT COUNT(*) FROM (SELECT rowid FROM records EXCEPT SELECT id FROM records_fts_docsize))'
        ' + (SELECT COUNT(*) FROM (SELECT id FROM records_fts_docsize EXCEPT SELECT rowid FROM records))',
    ).fetchone()[0])


def text_error(conn) -> str | None:
    """SQLite's reason the indexed words differ from the stored text, else None.

    The caller holds a write transaction; the comparison itself changes nothing.
    """
    try:
        conn.execute("INSERT INTO records_fts(records_fts, rank) VALUES('integrity-check', 1)")
    except DB_ERRORS as error:
        return str(error) or 'the comparison failed without a reason'
    return None


def rebuild(conn) -> None:
    """Replace every entry with one built from the stored text, inside the caller's write transaction."""
    conn.execute("INSERT INTO records_fts(records_fts) VALUES('rebuild')")


__all__ = ['entry_faults', 'rebuild', 'text_error']
