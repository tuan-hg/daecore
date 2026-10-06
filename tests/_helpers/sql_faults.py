"""Inject a failure after an actual SQL write, leaving rollback to the product."""
from __future__ import annotations


def fail_after_write(monkeypatch, backend, *, matches, error, occurrence=1):
    connection = backend._connection()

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

    proxy = Connection()
    monkeypatch.setattr(backend, '_connection', lambda: proxy)
    return proxy
