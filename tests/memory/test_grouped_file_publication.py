"""An update publishes imported files in groups, and a file its group cannot settle still answers for itself."""
from __future__ import annotations

from collections import Counter
from contextlib import closing

import pytest

from daecore.memory import mirrored_documents
from daecore.memory.canonical.database import CanonicalDatabase
from daecore.storage.index import connections
from daecore.storage.index.document_writers import delete_document_by_id
from tests.memory.test_imported_file_publication import _documents, _Folder, _locked

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _session(number: int) -> str:
    return f'memories_v2/rollout_summaries/{number}.md'


@pytest.fixture
def sessions(tmp_path, monkeypatch) -> _Folder:
    """A folder of many small files, every one already in search."""
    folder = _Folder(tmp_path, monkeypatch, store='memories_v2', note='memory_summary.md')
    for number in range(5):
        folder.write(f'rollout_summaries/{number}.md', f'## Session {number}\n\nService {number} restarts nightly.\n')
    folder.sync()
    folder.drain()
    assert len(_documents(folder.index)) == 6
    return folder


def _lose_document(folder: _Folder, path: str) -> None:
    with closing(connections.open_db(folder.index)) as conn:
        (doc_id,) = conn.execute('SELECT id FROM documents WHERE source_path = ?', (path,)).fetchone()
        delete_document_by_id(conn, doc_id)
        conn.commit()


def _faulty_write(monkeypatch, path: str) -> Counter:
    """Fail every write of one file, and count the writes of each."""
    write, calls = mirrored_documents.write_mirrored_document, Counter()

    def observed(conn, document, members):
        calls[document.source_path] += 1
        if document.source_path == path:
            raise ValueError(f'{path} breaks the writer')
        return write(conn, document, members)

    monkeypatch.setattr(mirrored_documents, 'write_mirrored_document', observed)
    return calls


def test_an_update_opens_the_index_once_for_many_files(sessions, monkeypatch):
    before, opened, open_db = _documents(sessions.index), [], connections.open_db
    monkeypatch.setattr(connections, 'open_db', lambda *args, **options: opened.append(1) or open_db(*args, **options))

    sessions.converge()

    # The harness opens the index once itself, to stamp the model the update expects.
    assert len(opened) == 2
    assert _documents(sessions.index) == before and sessions.queued() == {}


def test_an_update_counts_the_files_it_changed_not_the_files_it_checked(sessions):
    before, counts = _documents(sessions.index), []
    sessions.converge(counts.append)
    assert set(counts) == {0}

    _lose_document(sessions, _session(3))
    sessions.converge(counts.append)

    assert counts[-1] == 1 and _documents(sessions.index) == before


def test_one_failing_file_fails_the_update_by_name_after_the_others_publish(sessions, monkeypatch):
    before = _documents(sessions.index)
    for number in range(5):
        _lose_document(sessions, _session(number))
    _faulty_write(monkeypatch, _session(2))
    record, blamed = CanonicalDatabase.record_file_publication_failure, set()

    def recorded(database, seq, error, **options):
        blamed.add(seq)
        return record(database, seq, error, **options)

    monkeypatch.setattr(CanonicalDatabase, 'record_file_publication_failure', recorded)

    with pytest.raises(RuntimeError, match='did not converge: .*/2.md breaks the writer'):
        sessions.converge()

    del before[_session(2)]
    assert _documents(sessions.index) == before
    (failed,) = sessions.pending()
    assert failed.path == _session(2) and failed.attempts > 0 and blamed == {failed.seq}


def test_an_unreadable_file_leaves_its_group_saved(sessions, monkeypatch):
    before = _documents(sessions.index)
    for number in range(5):
        _lose_document(sessions, _session(number))
    _locked(monkeypatch, '2.md')
    calls = _faulty_write(monkeypatch, 'no such file')

    sessions.converge()

    del before[_session(2)]
    assert _documents(sessions.index) == before
    (paused,) = sessions.pending()
    assert (paused.path, paused.attempts) == (_session(2), 0)
    # Written once each: the locked file did not undo or repeat the rest of its group.
    assert calls.keys() == before.keys() and set(calls.values()) == {1}


def test_an_update_stopped_before_it_acknowledges_a_saved_group_repeats_it_safely(sessions, monkeypatch):
    before = _documents(sessions.index)
    _lose_document(sessions, _session(1))

    class Stopped(BaseException):
        """The process dies here."""

    def stop(*_args):
        raise Stopped

    with monkeypatch.context() as dying:
        dying.setattr(CanonicalDatabase, 'complete_file_publication', stop)
        with pytest.raises(Stopped):
            sessions.converge()
    assert _documents(sessions.index) == before and len(sessions.queued()) == 6

    sessions.converge()

    assert _documents(sessions.index) == before and sessions.queued() == {}
