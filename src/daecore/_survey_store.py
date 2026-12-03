"""Ordered survey evidence. A runtime can supply encrypted scratch for a large walk."""
from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from itertools import groupby
from operator import itemgetter
from weakref import finalize

# The runtime supplies encrypted scratch for large walks. Install-time approval has only the standard library.
WINDOW = 1024
_spill = ContextVar('survey_spill', default=None)


@contextmanager
def spill_surveys_with(factory):
    token = _spill.set(factory)
    try:
        yield
    finally:
        _spill.reset(token)


def _memory_database(scope):
    conn = sqlite3.connect(':memory:', check_same_thread=False)
    scope.callback(conn.close)
    conn.execute('PRAGMA temp_store=MEMORY')
    return conn


def scratch_database(scope):
    return (_spill.get() or _memory_database)(scope)


class SurveyStore:
    def __init__(self, declarations, observation):
        self.observation = observation
        self.names = tuple(declarations)
        self.scope = ExitStack()
        self.conn = _memory_database(self.scope)
        self.cleanup = finalize(self, self.scope.close)
        self._schema(self.conn)
        self.buffer = []
        self.large = False

    def _schema(self, conn):
        conn.execute('CREATE TABLE facts(key TEXT, lane INTEGER, seq INTEGER, spelling TEXT, size INTEGER, '
                     'mtime INTEGER, identity TEXT, locality TEXT, PRIMARY KEY(key,lane,seq)) WITHOUT ROWID')
        if self.names:
            conn.execute('CREATE TABLE paths(folder TEXT, name TEXT, lane INTEGER, spelling TEXT)')
            conn.execute('CREATE INDEX path_order ON paths(folder,name)')
            conn.execute('CREATE INDEX lane_keys ON facts(lane,key)')
        else:
            # Discovery-only walks encounter each folder together. Store the common directory
            # and workspace prefix once per window instead of twice per file.
            conn.execute('CREATE TABLE paths(folder TEXT, prefix TEXT, names TEXT)')

    def list(self, folder, name, lane, spelling):
        self.buffer.append((folder, name, lane, spelling))
        if len(self.buffer) == WINDOW:
            if not self.large:
                if factory := _spill.get():
                    self.conn = factory(self.scope)
                    self._schema(self.conn)
                self.large = True
            self._flush()

    def _flush(self):
        if self.names:
            self.conn.executemany('INSERT INTO paths VALUES(?,?,?,?)', self.buffer)
        else:
            for folder, siblings in groupby(self.buffer, itemgetter(0)):
                siblings = list(siblings)  # At most WINDOW entries.
                _, name, _, spelling = siblings[0]
                names = [entry[1] for entry in siblings]
                self.conn.execute('INSERT INTO paths VALUES(?,?,?)',
                                  (folder, spelling[:-len(name)], json.dumps(names, ensure_ascii=False)))
        self.buffer.clear()

    def _discovery_paths(self):
        seq = 0
        for folder, prefix, names in self.conn.execute('SELECT folder,prefix,names FROM paths ORDER BY rowid'):
            for name in json.loads(names):
                seq += 1
                yield folder, name, 0, prefix + name, seq

    def folders(self):
        self._flush()
        if self.names:
            paths = self.conn.execute('SELECT folder,name,lane,spelling,rowid FROM paths ORDER BY folder,name')
        else:
            paths = self._discovery_paths()
        yield from groupby(paths, itemgetter(0))

    def facts(self, batch):
        self.conn.executemany('INSERT INTO facts VALUES(?,?,?,?,?,?,?,?)', batch)

    def reject(self, lane):
        self.conn.execute('DELETE FROM facts WHERE lane=?', (lane,))

    def counts(self):
        if not self.names:
            return {}
        return dict(self.conn.execute('SELECT lane,count(DISTINCT key) FROM facts WHERE lane < ? GROUP BY lane',
                                      (len(self.names),)))

    def records(self, key=None):
        where = '' if key is None else 'WHERE key=?'
        rows = self.conn.execute('SELECT key,lane,spelling,size,mtime,identity,locality FROM facts '
                                 f'{where} ORDER BY key,lane,seq', () if key is None else (key,))
        for path, group in groupby(rows, itemgetter(0)):
            selectors, facts = [], []
            for _, lane, spelling, size, mtime, identity, locality in group:
                name = self.names[lane] if lane < len(self.names) else None
                if name is not None and (not selectors or selectors[-1] != name):
                    selectors.append(name)
                if size is not None:
                    facts.append(self.observation('declared' if name is not None else 'discovered', name,
                                                  size, mtime, identity, locality, spelling))
            yield path, facts, tuple(selectors)

    def views(self):
        if self.large:
            self.conn.execute('DROP TABLE paths')
            self.conn.commit()
            return _Facts(self, 1), _Facts(self, 2)
        observations, selectors = {}, {}
        for key, facts, names in self.records():
            if facts:
                observations[key] = facts
            if names:
                selectors[key] = names
        self.cleanup()
        return observations, selectors


class _Facts(Mapping):
    """Random access for proof callers; the sweep consumes the same facts in a single ordered scan."""

    def __init__(self, store, column):
        self.store, self.column = store, column

    def __iter__(self):
        return (row[0] for row in self.store.records() if row[self.column])

    def __len__(self):
        return sum(1 for _ in self)

    def __getitem__(self, key):
        row = next(self.store.records(key), None)
        if row is None or not row[self.column]:
            raise KeyError(key)
        return row[self.column]
