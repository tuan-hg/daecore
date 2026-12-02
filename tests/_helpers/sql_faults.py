"""Inject a failure after an actual SQL write, leaving rollback to the product."""
from __future__ import annotations

from contextlib import closing, contextmanager


@contextmanager
def exclusive_database(path, key):
    """Hold a native first-page lock until the connection itself closes."""
    from daecore_core import sqlcipher

    from daecore.storage.database import format_key_pragma

    with closing(sqlcipher.connect(str(path))) as connection:
        connection.execute(f'PRAGMA key = "{format_key_pragma(key)}"')
        connection.execute('PRAGMA cipher_compatibility=4')
        connection.execute('PRAGMA locking_mode=EXCLUSIVE')
        connection.execute('BEGIN EXCLUSIVE')
        try:
            yield
        finally:
            connection.rollback()


def fail_after_write(monkeypatch, database, *, matches, error, occurrence=1):
    connection = database._connection()

    class Connection:
        def __init__(self):
            self.matches = 0

        def __getattr__(self, name):
            return getattr(connection, name)

        def execute(self, sql, parameters=()):
            result = connection.execute(sql, parameters)
            if matches(sql, parameters):
                self.matches += 1
                if self.matches == occurrence:
                    raise error
            return result

        def executemany(self, sql, rows):
            rows = list(rows)
            result = connection.executemany(sql, rows)
            if matches(sql, rows):
                self.matches += 1
                if self.matches == occurrence:
                    raise error
            return result

    proxy = Connection()
    monkeypatch.setattr(database, '_connection', lambda: proxy)
    return proxy
