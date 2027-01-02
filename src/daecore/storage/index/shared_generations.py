"""Protection of an index file's shared payloads while the file is moved or removed."""
from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager
from pathlib import Path

from daecore import file_probe
from daecore.storage.index import pointer
from daecore.storage.index.errors import SchemaMismatchError
from daecore.storage.index.shared_layout import path_locator
from daecore.storage.index.shared_objects import SharedObjects


@contextmanager
def protect_index_removal(base: Path, descriptor: Path):
    """Exclude actual descriptor users while its file family is removed.

    Snapshot paths keep their own root references. Removing one registered
    filename never retires those other roots or their shared payloads.
    """
    from daecore.storage.index.key import key_for_open

    with ExitStack() as held:
        key = None
        for path in pointer.catalog_paths(base):
            if key is None:
                key = key_for_open(logical_base=base, resolved_path=base)
            catalog = held.enter_context(SharedObjects(path, key))
            for identity in catalog.roots_protecting(descriptor):
                held.enter_context(catalog.root(identity, exclusive=True))
        yield


@contextmanager
def protect_index_move(source: Path, target: Path):
    """Keep a renamed descriptor's root before the old pathname disappears."""
    from daecore.storage.database import DB_ERRORS, EncryptedDbUnavailable
    from daecore.storage.index.key import key_for_open

    with ExitStack() as lifetime:
        if file_probe.path_is_file(source):
            key = key_for_open(logical_base=source, resolved_path=source)
            try:
                binding = _read_binding(source, key)
            except (EncryptedDbUnavailable, *DB_ERRORS):
                _protect_registered(lifetime, source, target, key)
            else:
                if binding is not None:
                    _protect_bound(lifetime, binding, source, target, key)
        yield


def _read_binding(source: Path, key: bytes) -> tuple[str, str, str] | None:
    from daecore.storage.index.connections import open_db_readonly

    with closing(open_db_readonly(source, encryption_key=key, allow_wal=True, metadata_only=True)) as conn:
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='shared_payloads'").fetchone() is None:
            return None
        return conn.execute('SELECT catalog,catalog_identity,root FROM shared_payloads WHERE id=1').fetchone()


def _protect_registered(lifetime: ExitStack, source: Path, target: Path, key: bytes) -> None:
    """A damaged descriptor still needs its roots protected during a move.

    Registered owners protect the new filename without trusting the damaged
    header or its payload-binding table.
    """
    for catalog_path in pointer.catalog_paths(source):
        if not file_probe.path_is_file(catalog_path):
            continue
        catalog = lifetime.enter_context(SharedObjects(catalog_path, key))
        for identity in catalog.roots_protecting(source):
            lifetime.enter_context(catalog.root(identity)).protect_file(target)


def _protect_bound(lifetime: ExitStack, binding, source: Path, target: Path, key: bytes) -> None:
    locator, identity, root = binding
    catalog = lifetime.enter_context(SharedObjects(source.parent / locator, key))
    if catalog.identity != identity:
        raise SchemaMismatchError('Moved index refers to a different shared retrieval catalog.')
    lifetime.enter_context(catalog.root(root)).protect_file(target)
    moved_locator = path_locator(catalog.path, target.parent)
    if moved_locator != locator:
        # The unserved descriptor is prepared for its final directory while its root
        # remains leased. The old locator is restored if the move fails.
        _write_locator(source, key, moved_locator, settle=True)
        lifetime.callback(_restore_locator, source, key, locator)


def _restore_locator(source: Path, key: bytes, locator: str) -> None:
    if file_probe.path_exists(source):
        _write_locator(source, key, locator, settle=False)


def _write_locator(path: Path, key: bytes, locator: str, *, settle: bool) -> None:
    from daecore.storage.database import open_encrypted_db

    with closing(open_encrypted_db(path, key, durability='full')) as conn:
        conn.execute('UPDATE shared_payloads SET catalog=? WHERE id=1', (locator,))
        conn.commit()
        if settle:
            conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
