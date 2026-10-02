"""open_db configures a WAL writer and never leaks a connection it opened."""
from __future__ import annotations

import pytest


class WalModeTests:
    def test_open_db_sets_wal_journal_mode(self, tmp_path):
        from daecore.storage.index import connections
        db_path = tmp_path / 'test.db'
        conn = connections.open_db(db_path)
        try:
            row = conn.execute('PRAGMA journal_mode').fetchone()
            assert row[0] == 'wal', f"expected 'wal', got {row[0]!r}"
        finally:
            conn.close()

    def test_open_db_wal_mode_persists_on_reopen(self, tmp_path):
        from daecore.storage.index import connections
        db_path = tmp_path / 'persist.db'
        conn = connections.open_db(db_path)
        conn.close()
        # WAL is a database-level setting; a second open without pragmas
        # should still report 'wal'.
        conn2 = connections.open_db(db_path)
        try:
            row = conn2.execute('PRAGMA journal_mode').fetchone()
            assert row[0] == 'wal'
        finally:
            conn2.close()


class _PragmaInterrupt(BaseException):
    """Interrupt-class, like KeyboardInterrupt: cleanup must cover it too."""


def test_open_db_closes_its_connection_when_a_writer_pragma_fails(tmp_path, monkeypatch):
    from daecore_core import sqlcipher

    from daecore.storage.index import connections, lexical

    opened = []
    index_connection_class = lexical.connection_factory

    def failing_busy_timeout(connection_class, cursor_class):
        class FailingConnection(index_connection_class(connection_class, cursor_class)):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                opened.append(self)

            def execute(self, sql, *args):
                if sql.startswith('PRAGMA busy_timeout'):
                    raise _PragmaInterrupt(sql)
                return super().execute(sql, *args)

        return FailingConnection

    monkeypatch.setattr(lexical, 'connection_factory', failing_busy_timeout)
    with pytest.raises(_PragmaInterrupt):
        connections.open_db(tmp_path / 'index.db')
    [conn] = opened
    with pytest.raises(sqlcipher.ProgrammingError, match='closed'):
        conn.execute('SELECT 1')
