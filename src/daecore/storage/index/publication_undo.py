"""Encrypted before-images of the descriptor rows changed by one fenced publication."""
from __future__ import annotations

import hashlib
import json
from contextlib import closing, contextmanager
from pathlib import Path

from daecore import file_probe
from daecore.storage import database


def _quote(name):
    return '"' + name.replace('"', '""') + '"'


def _packed(values):
    return json.dumps([{'hex': v.hex()} if isinstance(v, bytes) else v for v in values],
                      ensure_ascii=True, separators=(',', ':'))


def _unpacked(value):
    return [bytes.fromhex(v['hex']) if isinstance(v, dict) else v for v in json.loads(value)]


def _tables(conn):
    """Keep implicit rowids as well as natural composite keys."""
    for name, without_rowid in conn.execute(
        "SELECT name,wr FROM pragma_table_list WHERE schema='main' AND type='table' AND name NOT GLOB 'sqlite_*'"
    ):
        info = list(conn.execute('SELECT name,pk FROM pragma_table_info(?) ORDER BY cid', (name,)))
        columns = [r[0] for r in info]
        if without_rowid:
            keys = [r[0] for r in sorted(info, key=lambda r: r[1]) if r[1]]
        else:
            keys = ['_rowid_']
            columns.insert(0, '_rowid_')
        yield name, columns, keys


class ProjectionUndo:
    """Publish encrypted before-images from disposable work; open only a sealed image for recovery."""

    @classmethod
    @contextmanager
    def create(cls, group, key: bytes, operation: str):
        from daecore.testing.crashpoints import crashpoint

        directory = group.payload
        directory.mkdir(exist_ok=True)
        if file_probe.path_exists(directory / 'projection.sha256'):
            raise RuntimeError('unexpected index rollback journal')
        with group.area.allocate('index-rollback', reason='preparing the index rollback evidence') as scratch:
            path = scratch.payload / 'projection.enc'
            with closing(database.open_encrypted_db(path, key, durability='full')) as conn:
                # The publisher copies only a committed standalone database. A kill
                # during a write can leave a hot journal only in the disposable group.
                if conn.execute('PRAGMA journal_mode=DELETE').fetchone()[0] != 'delete':
                    raise RuntimeError('the index rollback database could not settle its journal')
                conn.execute('CREATE TABLE binding(operation TEXT PRIMARY KEY,target TEXT,first INTEGER,'
                             'catalog TEXT,catalog_id TEXT,root TEXT)')
                conn.execute('INSERT INTO binding(operation) VALUES (?)', (operation,))
                conn.execute('CREATE TABLE changes(relation TEXT,identity TEXT,original TEXT,'
                             'PRIMARY KEY(relation,identity)) WITHOUT ROWID')
                writer = _ProjectionCapture(conn, operation, group, path)
                writer.publish_image()
                crashpoint('import-initial-projection-image-sealed')
                yield writer

    @classmethod
    @contextmanager
    def read(cls, directory: Path, key: bytes, operation: str):
        from daecore.digests import is_sha256
        from daecore.file_hash import sha256_file
        from daecore.file_read import read_bounded_regular

        digest = read_bounded_regular(directory / 'projection.sha256', max_bytes=64).decode('ascii')
        if not is_sha256(digest):
            raise ValueError('invalid index rollback digest')
        path = directory / f'projection-{digest}.enc'
        if sha256_file(path) != digest:
            raise ValueError('index rollback evidence differs from its recorded digest')
        with closing(database.open_encrypted_db(path, key, mode='snapshot-ro')) as conn:
            if conn.execute('SELECT operation FROM binding').fetchone()[0] != operation:
                raise ValueError('index rollback journal belongs to a different operation')
            yield _ProjectionRestore(conn, operation)


class _ProjectionCapture:
    def __init__(self, conn, operation, group, path):
        self.conn = conn
        self.operation = operation
        self.group = group
        self.path = path

    def publish_image(self):
        # Publish the file first. Until its digest is selected, recovery still
        # owns the previous immutable image. Only the last image contains rows.
        from daecore.file_hash import sha256_file
        from daecore.operation_files.publication import publish_bytes, staged_file

        self.conn.commit()
        digest = hashlib.sha256()
        with staged_file(self.group.area) as staged, self.path.open('rb') as source:
            while block := source.read(1 << 20):
                digest.update(block)
                staged.handle.write(block)
            name = digest.hexdigest()
            destination = self.group.payload / f'projection-{name}.enc'
            if staged.publish_new((destination,)) is None and sha256_file(destination) != name:
                raise ValueError('the existing index rollback image differs from its content identity')
        publish_bytes(self.group.area, self.group.payload / 'projection.sha256', name.encode('ascii'))

    def select_target(self, target, *, first):
        changed = self.conn.execute('UPDATE binding SET target=?,first=? WHERE target IS NULL',
                                    (str(target), int(first))).rowcount
        if changed != 1:
            raise ValueError('this publication already selected an index')
        self.publish_image()

    def bind_catalog(self, path, identity, root):
        self.conn.execute('UPDATE binding SET catalog=?,catalog_id=?,root=?', (str(path), identity, root))
        self.publish_image()

    @contextmanager
    def track_catalog(self, descriptor):
        # A new catalog commits its registered root before the descriptor can
        # point to it. Bind that ownership before creating the catalog.
        payloads = descriptor.initialize_payloads(before_create=self.bind_catalog)
        binding = (str(payloads.catalog.path), payloads.catalog.identity, payloads.root.identity)
        saved = self.conn.execute('SELECT catalog,catalog_id,root FROM binding').fetchone()
        if saved[0] is None:
            self.bind_catalog(*binding)
        elif tuple(saved) != binding:
            raise ValueError('the private catalog differs from its reserved identity')
        with payloads.root.track_acquisitions(self.operation):
            yield

    def capture(self, descriptor):
        """Temporary triggers also observe the lexical writer's final pre-commit changes."""
        def before(name, key, old):
            self.conn.execute('INSERT INTO changes VALUES(?,?,?) ON CONFLICT DO NOTHING', (name, key, old))

        descriptor.create_function('publication_pack', -1, lambda *args: _packed(args))
        descriptor.create_function('publication_before', 3, before)
        descriptor.execute('PRAGMA recursive_triggers=ON')
        for name, columns, keys in _tables(descriptor):
            def pack(prefix, fields):
                return 'publication_pack(' + ','.join(prefix + '.' + _quote(c) for c in fields) + ')'

            literal = "'" + name.replace("'", "''") + "'"
            old_key, new_key = pack('OLD', keys), pack('NEW', keys)
            saved = f'SELECT publication_before({literal},{old_key},{pack("OLD", columns)});'
            added = f'SELECT publication_before({literal},{new_key},NULL)'
            for op, sql in (('INSERT', added + ';'), ('DELETE', saved),
                            ('UPDATE', saved + added + f' WHERE {old_key}<>{new_key};')):
                trigger = _quote('publication_' + name + '_' + op)
                descriptor.execute(f'CREATE TEMP TRIGGER {trigger} AFTER {op} ON main.{_quote(name)} BEGIN {sql} END')

    def seal_rows(self):
        self.publish_image()


class _ProjectionRestore:
    def __init__(self, conn, operation):
        self.conn = conn
        self.operation = operation

    def _restore_rows(self, target, key):
        if not self.conn.execute('SELECT 1 FROM changes LIMIT 1').fetchone():
            return
        with closing(database.open_encrypted_db(target, key, durability='full')) as db:
            db.execute('PRAGMA foreign_keys=OFF')
            db.execute('BEGIN IMMEDIATE')
            # Restore the trigger effects alongside their source rows. Re-running the
            # live triggers would advance revisions and enqueue withdrawals twice.
            triggers = list(db.execute("SELECT name,sql FROM sqlite_schema WHERE type='trigger'"))
            for name, _ in triggers:
                db.execute('DROP TRIGGER ' + _quote(name))
            tables = {name: (columns, keys) for name, columns, keys in _tables(db)}
            for name, (_, keys) in tables.items():
                rows = self.conn.execute('SELECT identity FROM changes WHERE relation=?', (name,))
                where = ' AND '.join(_quote(k) + ' IS ?' for k in keys)
                db.executemany('DELETE FROM ' + _quote(name) + ' WHERE ' + where, (_unpacked(row[0]) for row in rows))
            for name, (columns, _) in tables.items():
                rows = self.conn.execute('SELECT original FROM changes WHERE relation=? AND original IS NOT NULL', (name,))
                insert = f'INSERT INTO {_quote(name)} (' + ','.join(map(_quote, columns)) + ') VALUES('
                db.executemany(insert + ','.join('?' for _ in columns) + ')', (_unpacked(row[0]) for row in rows))
            for _, sql in triggers:
                db.execute(sql)
            db.commit()

    def settle(self, base, key, *, undo):
        from daecore.storage.index.generations.retention import remove_generation_family
        from daecore.storage.index.pointer import logical_index_base
        from daecore.storage.index.shared_cleanup import remove_empty_catalog
        from daecore.storage.index.shared_collection import collect, retire_orphan_witness
        from daecore.storage.index.shared_objects import SharedObjects
        from daecore.testing.crashpoints import crashpoint

        target, first, catalog, identity, root = self.conn.execute(
            'SELECT target,first,catalog,catalog_id,root FROM binding').fetchone()
        if target is None:
            return
        target = Path(target)
        if logical_index_base(target) != Path(base):
            raise ValueError('the rollback generation belongs to another index')
        if first and undo and catalog:
            # A kill can precede both the catalog schema and the first root.
            directory = Path(catalog).with_name(Path(catalog).name + '.roots')
            if file_probe.path_is_dir(directory):
                remove_empty_catalog(Path(catalog), key, expected_identity=identity)
        if undo:
            if first:
                for result in remove_generation_family(Path(base), target):
                    if result.status not in {'absent', 'removed'}:
                        raise RuntimeError(f'the private search generation could not be removed: {result.reason}')
            else:
                if not file_probe.path_is_file(target):
                    raise RuntimeError('the index generation required for rollback is missing')
                self._restore_rows(target, key)
            crashpoint('import-rollback-descriptor-restored')
        if catalog and file_probe.path_exists(catalog):
            with SharedObjects(Path(catalog), key) as shared:
                if shared.identity != identity:
                    raise RuntimeError('shared search storage changed identity during publication')
                shared.settle_acquisitions(self.operation, root, undo=undo)
                if first and undo and shared.root_retired(root) is None:
                    retire_orphan_witness(shared, root)
                if first and undo and shared.root_retired(root) is not None:
                    if not shared.root_retired(root):
                        with shared.root(root, exclusive=True) as held:
                            for locator, path in held.protected_files():
                                if path.resolve() == target.resolve():
                                    held.release_file(locator)
                            held.retire()
                    while shared.root_retired(root):
                        step = collect(shared, root)
                        if step is None or step.error:
                            raise RuntimeError('shared search storage could not release the private generation')
            if first and undo and not remove_empty_catalog(Path(catalog), key, expected_identity=identity):
                raise RuntimeError('shared search storage could not release the private catalog')
