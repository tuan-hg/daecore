"""A copied index holds exactly one state, and no payload is released early or kept for ever."""
from __future__ import annotations

import hashlib
from contextlib import closing, contextmanager

import pytest

from daecore.sqlite_identity import semantic_database_digest
from daecore.storage.database import DB_DATABASE_ERRORS, open_encrypted_db
from daecore.storage.index import (
    chunk_projection,
    connections,
    exact_copy,
    index_copy,
    metadata,
    snapshots,
)
from daecore.storage.index import key as index_key
from daecore.storage.index.payloads import verify_payloads
from daecore.storage.index.shared_cleanup import collect_roots
from daecore.storage.index.shared_objects import SharedObjects
from daecore.storage.index.shared_root import Root
from tests._helpers.payload_references import payload_references
from tests.storage.test_search_atoms import _put

KEY = b'c' * 32
OLD, KEPT, NEW = b'the old words', b'words that stay', b'words of the new version'


@pytest.fixture
def index(tmp_path, monkeypatch):
    """An index as a running service has it: a writer and a reader are open, and its write log holds pages."""
    monkeypatch.setattr(index_key, 'key_for_open', lambda **_: KEY)
    path = tmp_path / 'index.db'
    with closing(connections.open_db(path, encryption_key=KEY)) as conn:
        chunk_projection.init_schema(conn, embed_dim=3)
        _put(conn, 'docs/kept.md', KEPT.decode(), vector=(1., 0., 0.))
        _put(conn, 'docs/old.md', OLD.decode(), vector=(0., 1., 0.))
        conn.commit()
    return path


def _catalog(path) -> SharedObjects:
    with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True)) as conn:
        return SharedObjects(conn.payloads.catalog.path, KEY)


def _clean_up(catalog) -> None:
    for _ in range(8):
        collect_roots(catalog, KEY)


def _stored(catalog) -> set[bytes]:
    return {bytes(row[0]) for row in catalog._conn.execute('SELECT digest FROM objects')}


def _replace_old_words(path) -> None:
    with closing(connections.open_db(path, encryption_key=KEY)) as conn:
        conn.execute("DELETE FROM chunks WHERE source_path='docs/old.md'")
        _put(conn, 'docs/new.md', NEW.decode(), vector=(0., 0., 1.))
        conn.commit()


def _digest(path) -> str:
    with closing(connections.open_db_readonly(path, encryption_key=KEY, allow_wal=True)) as conn:
        return semantic_database_digest(conn, exclude_tables=('shared_payloads', 'payload_withdrawals'))


def _key(words: bytes) -> bytes:
    return hashlib.sha256(words).digest()


@contextmanager
def _log_in_use(path, monkeypatch, wanted: bool = True):
    """Another user keeps pages in the write log, so the file alone never holds the whole index."""
    if not wanted:
        yield
        return
    monkeypatch.setattr(index_copy, '_SETTLE_SECONDS', 0)
    with closing(connections.open_db(path, encryption_key=KEY)) as writer:
        metadata.set_meta(writer, 'note', 'in the log')
        writer.commit()
        yield


def test_a_rollback_copy_has_the_same_bytes_and_writes_no_protection_entry(index, tmp_path):
    with closing(connections.open_db(index, encryption_key=KEY)) as writer, closing(
            connections.open_db_readonly(index, encryption_key=KEY, allow_wal=True)) as reader:
        assert reader.execute('SELECT count(*) FROM chunks').fetchone()[0] == 2
        metadata.set_meta(writer, 'note', 'in the log')
        writer.commit()
        assert index.with_name('index.db-wal').stat().st_size
        with _catalog(index) as catalog:
            entries = catalog._conn.execute('SELECT count(*) FROM root_objects').fetchone()[0]
        copy = tmp_path / 'rollback' / 'index.db'
        assert index_copy.save_exact_copy(index, copy)
        assert copy.read_bytes() == index.read_bytes()
        assert [path.name for path in copy.parent.iterdir()] == ['index.db'], 'no side files'
        with _catalog(index) as catalog:
            assert catalog._conn.execute('SELECT count(*) FROM root_objects').fetchone()[0] == entries
            assert catalog._conn.execute('SELECT count(*) FROM roots').fetchone()[0] == 1
            assert len(catalog._conn.execute('SELECT path FROM root_files').fetchall()) == 2


def test_a_text_is_released_once_no_copy_uses_it(index, tmp_path):
    [item, *_] = snapshots.snapshot_family(index, tmp_path / 'rollback')
    assert item['format'] == 'exact'
    _replace_old_words(index)
    with _catalog(index) as catalog:
        _clean_up(catalog)
        assert {_key(OLD), _key(KEPT), _key(NEW)} <= _stored(catalog), 'the copy still uses the old words'
        (tmp_path / 'rollback' / 'index.db').unlink()
        _clean_up(catalog)
        with closing(connections.open_db_readonly(index, encryption_key=KEY, allow_wal=True)) as conn:
            assert _stored(catalog) == payload_references(conn), 'and nothing else stays behind'


@pytest.mark.parametrize('pages', [False, True])
def test_a_rollback_restores_the_saved_state_and_leaves_nothing_behind(index, tmp_path, monkeypatch, pages):
    with _log_in_use(index, monkeypatch, wanted=pages):
        before, digest = index.read_bytes(), _digest(index)
        items = snapshots.snapshot_family(index, tmp_path / 'rollback')
    assert items[0]['format'] == ('metadata' if pages else 'exact')
    _replace_old_words(index)
    with _catalog(index) as catalog:
        _clean_up(catalog)
    snapshots.restore_families(items, tmp_path / 'rollback')
    assert _digest(index) == digest
    assert pages or index.read_bytes() == before
    with closing(connections.open_db_readonly(index, encryption_key=KEY, allow_wal=True)) as conn:
        verify_payloads(conn)
    (tmp_path / 'rollback' / 'index.db').unlink()
    with _catalog(index) as catalog:
        _clean_up(catalog)
        with closing(connections.open_db_readonly(index, encryption_key=KEY, allow_wal=True)) as conn:
            verify_payloads(conn)
            assert _stored(catalog) == payload_references(conn), 'what the failed version added is released'


def test_a_copy_outlives_the_index_it_was_made_from(index, tmp_path):
    """The failed version can publish another index and remove the old one before the rollback."""
    digest = _digest(index)
    with _catalog(index) as catalog:
        items = snapshots.snapshot_family(index, tmp_path / 'rollback')
        index.unlink()
        _clean_up(catalog)
    snapshots.restore_families(items, tmp_path / 'rollback')
    assert _digest(index) == digest
    with closing(connections.open_db_readonly(index, encryption_key=KEY, allow_wal=True)) as conn:
        verify_payloads(conn)


def test_a_copy_can_be_deleted_while_the_index_is_in_use(index, tmp_path):
    copy = tmp_path / 'rollback' / 'index.db'
    assert index_copy.save_exact_copy(index, copy)
    _replace_old_words(index)
    with closing(connections.open_db(index, encryption_key=KEY)) as writer, closing(
            connections.open_db_readonly(index, encryption_key=KEY, allow_wal=True)) as reader:
        reader.execute('BEGIN')
        reader.execute('SELECT 1 FROM chunks').fetchone()
        writer.execute('SELECT 1 FROM chunks').fetchone()
        copy.unlink()
    with _catalog(index) as catalog:
        _clean_up(catalog)
        assert _key(OLD) not in _stored(catalog)


def test_an_index_in_use_is_copied_page_by_page(index, tmp_path, monkeypatch):
    """A reader of an older state keeps the log from being folded in, and the copy must not miss what is in there."""
    monkeypatch.setattr(index_copy, '_SETTLE_SECONDS', .2)
    monkeypatch.setattr(index_copy, '_SETTLE_WAIT_MS', 20)
    with closing(connections.open_db(index, encryption_key=KEY)) as writer, closing(
            connections.open_db_readonly(index, encryption_key=KEY, allow_wal=True)) as reader:
        metadata.set_meta(writer, 'note', 'earlier')
        writer.commit()
        reader.execute('BEGIN')
        reader.execute('SELECT 1 FROM chunks').fetchone()
        metadata.set_meta(writer, 'note', 'latest')
        writer.commit()
        assert not index_copy.save_exact_copy(index, tmp_path / 'never.db')
        assert not (tmp_path / 'never.db').exists()
        items = snapshots.snapshot_family(index, tmp_path / 'rollback')
    assert items[0]['format'] == 'metadata'
    with closing(connections.open_db_readonly(tmp_path / 'rollback' / 'index.db', encryption_key=KEY)) as copied:
        assert metadata.get_meta(copied, 'note') == 'latest'
        verify_payloads(copied)


def test_a_service_that_saves_and_searches_all_the_time_still_allows_an_exact_copy(index, tmp_path):
    """For a large index, the copy by pages takes minutes instead of half a minute."""
    import threading

    stop, saved, failed = threading.Event(), [], []

    def save():
        with closing(connections.open_db(index, encryption_key=KEY)) as writer:
            while not stop.is_set():
                try:
                    metadata.set_meta(writer, 'note', f'save {len(saved)}')
                    writer.commit()
                    saved.append(1)
                except DB_DATABASE_ERRORS as exc:
                    failed.append(exc)

    def search():
        with closing(connections.open_db_readonly(index, encryption_key=KEY, allow_wal=True)) as reader:
            while not stop.is_set():
                reader.execute('BEGIN')
                reader.execute('SELECT count(*) FROM chunks').fetchone()
                stop.wait(.02)
                reader.rollback()

    users = [threading.Thread(target=use) for use in (save, search, search)]
    for user in users:
        user.start()
    try:
        assert index_copy.save_exact_copy(index, tmp_path / 'copy.db')
    finally:
        stop.set()
        for user in users:
            user.join()
    assert saved and not failed
    with closing(open_encrypted_db(tmp_path / 'copy.db', KEY, mode='snapshot-ro')) as copied:
        assert copied.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'


@pytest.mark.parametrize('pages', [False, True])
def test_a_new_index_holds_one_state_while_others_write(index, tmp_path, monkeypatch, pages):
    """Passages that are deleted during the copy stay in it with their texts, and clean-up cannot take them away."""
    with _log_in_use(index, monkeypatch, wanted=pages):
        digest = _digest(index)
        with closing(connections.open_db_readonly(index, encryption_key=KEY, allow_wal=True)) as conn:
            references = payload_references(conn)
        kept = []

        def write_first():
            _replace_old_words(index)
            with _catalog(index) as catalog:
                _clean_up(catalog)
                kept.append(_key(OLD) in _stored(catalog))

        copy, share = index_copy.copy_open_database, Root.share_protection
        monkeypatch.setattr(index_copy, 'copy_open_database', lambda *paths: (write_first(), copy(*paths)))
        # A copy by pages reads from the view that it opened first, so there the other write comes after it.
        monkeypatch.setattr(Root, 'share_protection', lambda root, source: (kept or write_first(), share(root, source)))
        target = index_copy.copy_index(index, tmp_path / 'next.db')
    assert kept == [True]
    assert _digest(target) == digest != _digest(index)
    with _catalog(index) as catalog:
        _clean_up(catalog)
    with closing(connections.open_db_readonly(target, encryption_key=KEY, allow_wal=True)) as copied:
        assert payload_references(copied) == references
        verify_payloads(copied)


@pytest.mark.parametrize('first', ['index', 'copy'])
def test_either_index_can_be_removed_without_the_other(index, tmp_path, first):
    target = index_copy.copy_index(index, tmp_path / 'next.db')
    removed, left = (index, target) if first == 'index' else (target, index)
    with _catalog(index) as catalog:
        removed.unlink()
        _clean_up(catalog)
        assert catalog._conn.execute('SELECT count(*) FROM roots').fetchone()[0] == 1
    with closing(connections.open_db_readonly(left, encryption_key=KEY, allow_wal=True)) as conn:
        verify_payloads(conn)


def test_a_stopped_copy_is_cleaned_up_and_the_source_keeps_its_texts(index, tmp_path, monkeypatch):
    """The process dies after the bytes are copied and before the new index names its own protection."""
    def stopped(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(Root, 'share_protection', stopped)
    target = tmp_path / 'next.db'
    with pytest.raises(KeyboardInterrupt):
        index_copy.copy_index(index, target)
    target.unlink()
    with _catalog(index) as catalog:
        _clean_up(catalog)
        assert catalog._conn.execute('SELECT count(*) FROM roots').fetchone()[0] == 1
    with closing(connections.open_db_readonly(index, encryption_key=KEY, allow_wal=True)) as conn:
        verify_payloads(conn)


def test_a_damaged_copy_is_refused_before_the_index_is_touched(index, tmp_path):
    items = snapshots.snapshot_family(index, tmp_path / 'rollback')
    copy = tmp_path / 'rollback' / 'index.db'
    damaged = bytearray(copy.read_bytes())
    damaged[-2000] ^= 1  # In the last page, which opening the index does not read.
    copy.write_bytes(damaged)
    before = index.read_bytes()
    with pytest.raises(RuntimeError, match='cipher integrity'):
        snapshots.restore_families(items, tmp_path / 'rollback')
    assert index.read_bytes() == before


@pytest.mark.parametrize('copy', [exact_copy.copy_exactly, exact_copy.copy_in_child])
def test_both_ways_to_copy_write_the_same_bytes_and_report_a_failure(tmp_path, copy):
    source = tmp_path / 'source'
    source.write_bytes(bytes(range(256)) * 40000)
    copy(source, tmp_path / 'target')
    assert (tmp_path / 'target').read_bytes() == source.read_bytes()
    with pytest.raises(OSError, match='target'):
        copy(source, tmp_path / 'target')
    with pytest.raises(OSError, match='missing'):
        copy(tmp_path / 'missing', tmp_path / 'other')
    assert not (tmp_path / 'other').exists()


@pytest.mark.parametrize('fault', ['full disk', 'wrong bytes'])
def test_a_failed_copy_leaves_no_file(tmp_path, monkeypatch, fault):
    source, target = tmp_path / 'source', tmp_path / 'target'
    source.write_bytes(b'x' * 1000)
    if fault == 'full disk':
        monkeypatch.setattr(exact_copy.os, 'fsync', lambda _: (_ for _ in ()).throw(OSError('no space left')))
    else:
        monkeypatch.setattr(exact_copy, 'sha256_file', lambda _: 'another digest')
    with pytest.raises(OSError, match='no space left|reads back differently'):
        exact_copy.copy_exactly(source, target)
    assert not target.exists()


def test_a_frozen_copy_is_exported_without_changing_it(index, tmp_path):
    saved = tmp_path / 'saved.db'
    index_copy.export_index(index, saved)
    with closing(open_encrypted_db(saved, KEY)) as conn:
        conn.execute('PRAGMA journal_mode=WAL')
    before = saved.read_bytes()
    exported = index_copy.export_index(saved, tmp_path / 'exported.db', frozen=True)
    assert saved.read_bytes() == before
    assert _digest(exported) == _digest(index)
