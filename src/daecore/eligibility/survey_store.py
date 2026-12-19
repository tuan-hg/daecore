"""Ordered survey evidence, which moves to scratch storage when a walk outgrows memory."""
from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import ExitStack
from itertools import count, groupby
from operator import itemgetter
from weakref import finalize

from daecore._walk_scratch import WINDOW, memory_database, spill_factory

# One lane's view of one file: the file's key, the lane's number, the claim's place and spelling, then the file's size,
# modification time, identity and locality. The last four are blank for what is not a readable file.
Fact = tuple[str, int, int, str | None, int | None, int | None, str | None, str | None]


class SurveyStore:
    def __init__(self, declarations, observation):
        self.observation = observation
        self.names = tuple(declarations)
        self.scope = ExitStack()
        self.conn = memory_database(self.scope)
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
                if factory := spill_factory():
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

    def folders(self):
        """Each listed folder with its names, and the claims on each name: the lane, its spelling and its place."""
        self._flush()
        if self.names:
            paths = self.conn.execute('SELECT folder,name,lane,spelling,rowid FROM paths ORDER BY folder,name')
            for folder, entries in groupby(paths, itemgetter(0)):
                yield folder, ((name, [claim[2:] for claim in claims]) for name, claims in groupby(entries, itemgetter(1)))
        else:
            # One walk reaches each name once, so only discovery claims it.
            place = count(1)
            windows = self.conn.execute('SELECT folder,prefix,names FROM paths ORDER BY rowid')
            for folder, window in groupby(windows, itemgetter(0)):
                yield folder, ((name, ((0, prefix + name, next(place)),))
                               for _, prefix, names in window for name in json.loads(names))

    def add_facts(self, batch: list[Fact]):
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


__all__ = ['Fact', 'SurveyStore']
