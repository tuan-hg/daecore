"""Private builds can prepare the next file and commit the previous one while preserving ordered, atomic file
turns."""
import time
from contextlib import closing
from functools import partial
from threading import Event, current_thread, get_ident
from threading import enumerate as threads

import pytest

from daecore import input_budget
from daecore.file_read import ReadFailed
from daecore.retrieval import embedders, file_ingest, ingest_governor
from daecore.retrieval.build import cancellation
from daecore.retrieval.build.ledger_candidate import LossNotProven
from daecore.retrieval.build.vectors import BuildCancelled
from daecore.storage.index import chunk_projection, connections, file_ledger, vector_encoding
from daecore.testing import crashpoints
from tests._authority_fixtures import sync_authority_with_registry
from tests.indexing.test_ledger_approval import _approve, _listed_without
from tests.indexing.test_ledger_candidate import _note, _texts, _vector, _Workspaces

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def _ram(monkeypatch, pct):
    monkeypatch.setattr(ingest_governor, 'IngestRamGovernor',
                        partial(ingest_governor.IngestRamGovernor, ram_pct_fn=lambda: pct))


def _observe_reads(monkeypatch, observe):
    """Each document starts its own parse budget on the thread doing the reading."""
    budget = input_budget.ParseBudget

    def start(source):
        observe(source)
        return budget(source)

    monkeypatch.setattr(input_budget, 'ParseBudget', start)


@pytest.fixture
def project(tmp_path, monkeypatch):
    _ram(monkeypatch, 30)
    return _Workspaces(tmp_path, {'ws-a': {'a.md': _note('one'), 'b.md': _note('two'), 'c.md': _note('three')}})


@pytest.mark.parametrize('approved', [False, True])
def test_one_prepare_overlaps_only_the_current_embedding(project, monkeypatch, approved):
    main = get_ident()
    second_started, release_second = Event(), Event()
    embed = project.embed
    seen = []
    writes = []
    write = file_ledger.write_files

    def observed(key):
        seen.append(key)
        if key == 'docs/b.md':
            assert get_ident() != main
            second_started.set()
            assert release_second.wait(15)

    def observe_writes(conn, rows):
        assert get_ident() == main
        rows = list(rows)
        writes.extend(row.source_path for row in rows if row.verdict == 'indexed')
        return write(conn, rows)

    def embedding(chunks):
        # The model works on the run's model thread. Database writes stay on the writer.
        assert get_ident() != main
        if not project.embedded:
            try:
                assert second_started.wait(5)
                assert seen == ['docs/a.md', 'docs/b.md'] and not writes
            finally:
                release_second.set()
        return embed(chunks)

    _observe_reads(monkeypatch, observed)
    monkeypatch.setattr(file_ledger, 'write_files', observe_writes)
    monkeypatch.setattr(project, 'embed', embedding)
    approvals = {'ws-a': _approve(project)} if approved else None
    path, _ = project.candidate('ws-a', cold=True, approvals=approvals)
    assert seen == writes == ['docs/a.md', 'docs/b.md', 'docs/c.md']
    assert len(project.embedded) == 3
    assert sorted(project.embedded) == sorted(_texts(path))


def test_discovery_first_checks_a_new_folder_on_its_own_turn(tmp_path, monkeypatch):
    _ram(monkeypatch, 30)
    files = {'a.md': _note('one'), 'sub/b.md': _note('two'), 'sub/c.md': _note('three')}
    project = _Workspaces(tmp_path, {'ws-a': files})
    sync_authority_with_registry({})
    main = get_ident()
    reads = []
    _observe_reads(monkeypatch, lambda key: reads.append((key, get_ident() == main)))
    path, _ = project.candidate('ws-a', cold=True)
    assert reads == [('docs/a.md', True), ('docs/sub/b.md', True), ('docs/sub/c.md', False)]
    assert len(_texts(path)) == 3


def test_a_file_edited_after_capture_uses_the_new_input(project, monkeypatch):
    embed = project.embed
    prepared = Event()

    def observed(key):
        if key == 'docs/b.md':
            prepared.set()

    def replace_input(chunks):
        if not project.embedded:
            assert prepared.wait(5)
            (project.roots['ws-a'] / 'docs/b.md').write_bytes(_note('changed while embedding'))
        return embed(chunks)

    _observe_reads(monkeypatch, observed)
    monkeypatch.setattr(project, 'embed', replace_input)
    path, _ = project.candidate('ws-a', cold=True)
    assert len(project.embedded) == 3
    assert 'changed while embedding' in project.embedded[1]
    assert _texts(path, 'docs/b.md') == [project.embedded[1]]


@pytest.mark.parametrize('pct', [None, 94])
def test_low_or_unknown_headroom_keeps_preparation_on_the_writer(project, monkeypatch, pct):
    _ram(monkeypatch, pct)
    main = get_ident()
    readers = []

    _observe_reads(monkeypatch, lambda key: readers.append(get_ident()))
    path, _ = project.candidate('ws-a', cold=True)
    assert readers == [main] * 3
    assert len(_texts(path)) == 3
    with closing(connections.open_db_readonly(path, allow_wal=True)) as conn:
        assert all(not row.pending for row in file_ledger.read_files(conn, 'ws-a').values())


@pytest.mark.parametrize('cap', [75, 95])
def test_preparation_needs_two_good_readings_after_pressure_without_changing_model_batches(cap):
    def probe():
        if used is None:
            raise OSError('sample unavailable')
        return used

    used = cap - 6
    governor = ingest_governor.IngestRamGovernor(8, cap_pct=cap, ram_pct_fn=probe, sleep_s=0)
    assert governor.can_prepare_next()
    for unavailable in (cap - 5, None, -1, float('nan'), cap + 1):
        used = unavailable
        assert not governor.can_prepare_next()
        used = cap - 6
        assert not governor.can_prepare_next()
        assert governor.enabled and governor.batch_size == governor.max_batch == 8
    assert governor.can_prepare_next()
    # A batch reading at the recovery boundary also suspends the extra reader.
    used = cap - 5
    assert governor.before_batch() == 8
    used = cap - 6
    assert not governor.can_prepare_next()
    assert governor.before_batch() == 8
    assert governor.can_prepare_next()


def test_preparation_waits_for_batch_recovery_and_never_grows_the_batch():
    used = 95
    governor = ingest_governor.IngestRamGovernor(8, cap_pct=95, ram_pct_fn=lambda: used, max_waits=1, sleep_s=0)
    assert not governor.can_prepare_next()
    assert governor.before_batch() == 4
    used = 40
    assert not governor.can_prepare_next()
    assert governor.batch_size == 4
    assert governor.before_batch() == 8
    assert governor.can_prepare_next()
    used = 90
    assert not governor.can_prepare_next()
    assert governor.before_batch() == 8


def test_a_prepared_reader_failure_belongs_only_to_its_file(project, monkeypatch):
    main = get_ident()

    def locked(key):
        if key == 'docs/b.md':
            assert get_ident() != main
            raise ReadFailed('input_unreadable')

    _observe_reads(monkeypatch, locked)
    with pytest.raises(LossNotProven, match='docs/b.md'):
        project.candidate('ws-a', cold=True)
    path = project.target
    assert len(project.embedded) == len(_texts(path)) == 2
    with closing(connections.open_db_readonly(path, allow_wal=True)) as conn:
        rows = file_ledger.read_files(conn, 'ws-a')
        assert rows['docs/a.md'].verdict == rows['docs/c.md'].verdict == 'indexed'
        assert rows['docs/b.md'].attempt_cause == 'input_unreadable'


def test_preparation_setup_error_does_not_fail_the_wrong_file(project, monkeypatch):
    def failed(*args):
        raise RuntimeError('cannot start preparation')

    monkeypatch.setattr(file_ingest.FileRun, 'prepare_text', failed)
    with pytest.raises(RuntimeError, match='cannot start preparation'):
        project.candidate('ws-a', cold=True)
    assert _texts(project.target) == project.embedded
    assert len(project.embedded) == 1 and 'one' in project.embedded[0]


def test_model_failure_joins_and_discards_prepared_work_before_resume(project, monkeypatch):
    project.add('ws-b', {'a.md': _note('added'), 'b.md': _note('uncommitted')})
    started, finish = Event(), Event()
    workers = []

    def observed(key):
        if key == 'docs/b.md':
            workers.append(current_thread())
            started.set()
            assert finish.wait(15)

    def stopped(chunks):
        try:
            assert started.wait(5)
            raise OSError('model failed')
        finally:
            finish.set()

    with monkeypatch.context() as patch:
        _observe_reads(patch, observed)
        patch.setattr(project, 'embed', stopped)
        with pytest.raises(OSError, match='model failed'):
            project.candidate('ws-a', 'ws-b')
    assert len(workers) == 1 and not workers[0].is_alive()
    assert _texts(project.target) == _texts(project.served_path())
    (project.roots['ws-b'] / 'docs/b.md').write_bytes(_note('replaced during interruption'))
    path, _ = project.resume('ws-a', 'ws-b')
    assert len(_texts(path)) == 5
    assert 'replaced during interruption' in project.embedded[1]


def test_only_approved_files_are_opened_and_shared_text_embeds_once(project, monkeypatch):
    project.write('ws-a', 'c.md', _note('one'))
    approval = _listed_without(project, 'b.md')
    capture = file_ingest.capture_source
    opened = []

    def observed(path, **kwargs):
        opened.append(path.name)
        return capture(path, **kwargs)

    monkeypatch.setattr(file_ingest, 'capture_source', observed)
    path, _ = project.candidate('ws-a', cold=True, approvals={'ws-a': approval})
    assert opened == ['a.md', 'c.md']
    assert len(project.embedded) == 1
    assert _texts(path) == project.embedded * 2


def test_growing_past_preparation_limit_still_gets_an_ordinary_read(project, monkeypatch):
    capture = file_ingest.capture_source
    main = get_ident()
    attempts, parsed = [], []

    def growing(path, **kwargs):
        if path.name == 'b.md':
            attempts.append(kwargs.get('max_bytes'))
            if len(attempts) == 1:
                project.write('ws-a', 'b.md', _note('large') + b'\n' * (256 * 1024))
        return capture(path, **kwargs)

    def observed(key):
        if key == 'docs/b.md':
            parsed.append(get_ident())

    monkeypatch.setattr(file_ingest, 'capture_source', growing)
    _observe_reads(monkeypatch, observed)
    path, _ = project.candidate('ws-a', cold=True)
    assert attempts == [256 * 1024, None] and parsed == [main]
    assert 'large' in _texts(path, 'docs/b.md')[0]


def _sections(name: str, count: int) -> bytes:
    """A note long enough to give the model several passages."""
    body = ''.join(f'## {name} part {n}\n\n' + f'Part {n} of the {name} note records one decision and its reason. ' * 40
                   + '\n\n' for n in range(count))
    return f'# {name}\n\n{body}'.encode()


def _on_file_commit(monkeypatch, *, before=None, after=None):
    """Observe each file's write on the writer: ``before`` runs just before its transaction commits and ``after``
    just after, each given the path of the row written."""
    write, original = file_ledger.write_files, crashpoints.crashpoint
    written = []

    def observe_writes(conn, rows):
        rows = list(rows)
        written[:] = [row.source_path for row in rows]
        return write(conn, rows)

    def observe(name, *args, **kwargs):
        hook = {'ledger-file-before-commit': before, 'ledger-file-committed': after}.get(name)
        if hook is not None:
            hook(*written)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(file_ledger, 'write_files', observe_writes)
    monkeypatch.setattr(crashpoints, 'crashpoint', observe)


def _rows(path):
    with closing(connections.open_db_readonly(path, allow_wal=True)) as conn:
        return file_ledger.read_files(conn, 'ws-a')


def test_a_file_commits_while_the_model_embeds_the_next_one(project, monkeypatch):
    main = get_ident()
    embedding_b, committed_a = Event(), Event()
    committed = []
    embed = project.embed

    def before(key):
        assert get_ident() == main
        if key == 'docs/a.md':
            assert embedding_b.wait(15)  # a.md commits only once the model has b.md

    def after(key):
        committed.append(key)
        if key == 'docs/a.md':
            committed_a.set()

    def embedding(chunks):
        if any('two' in chunk['content'] for chunk in chunks):
            embedding_b.set()
            assert committed_a.wait(15)  # and the model is still on b.md when a.md has committed
        return embed(chunks)

    _on_file_commit(monkeypatch, before=before, after=after)
    monkeypatch.setattr(project, 'embed', embedding)
    path, _ = project.candidate('ws-a', cold=True)
    assert committed == ['docs/a.md', 'docs/b.md', 'docs/c.md']
    assert len(project.embedded) == len(_texts(path)) == 3


def test_a_text_the_waiting_file_brought_is_not_embedded_again(tmp_path, monkeypatch):
    _ram(monkeypatch, 30)
    project = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('one'), 'b.md': _note('one'), 'c.md': _note('three')}})
    path, _ = project.candidate('ws-a', cold=True)
    assert len(project.embedded) == 2
    assert _texts(path, 'docs/a.md') == _texts(path, 'docs/b.md') == project.embedded[:1]


def test_a_text_the_waiting_file_could_not_store_is_embedded_by_the_next_file(tmp_path, monkeypatch):
    _ram(monkeypatch, 30)
    project = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('one'), 'b.md': _note('one'), 'c.md': _note('three')}})
    write = file_ledger.write_files

    def refuse_a(conn, rows):
        rows = list(rows)
        if any(row.source_path == 'docs/a.md' and row.verdict == 'indexed' for row in rows):
            raise ValueError('a row this writer cannot store')
        return write(conn, rows)

    monkeypatch.setattr(file_ledger, 'write_files', refuse_a)
    with pytest.raises(LossNotProven, match='docs/a.md'):
        project.candidate('ws-a', cold=True)
    # As in turn order, b.md finds no stored copy of the text it shares with a.md, so the model embeds it again.
    assert len(project.embedded) == 3 and project.embedded[0] == project.embedded[1]
    assert _texts(project.target, 'docs/b.md') == project.embedded[:1]
    assert _rows(project.target)['docs/a.md'].attempt_cause == 'unknown:ValueError'


@pytest.mark.parametrize('stop', [BuildCancelled, KeyboardInterrupt])
def test_a_cancel_writes_the_waiting_file_first_and_an_interrupt_drops_it(project, monkeypatch, stop):
    def build_cancellation(*args, **kwargs):
        def requested():
            if project.embedded:
                raise stop('stopped after the first file')
            return False

        return requested

    monkeypatch.setattr(cancellation, 'build_cancellation', build_cancellation)
    with pytest.raises(stop):
        project.candidate('ws-a', cold=True)
    rows = _rows(project.target)
    assert rows['docs/b.md'].pending == rows['docs/c.md'].pending == 'read'
    if stop is BuildCancelled:
        assert rows['docs/a.md'].verdict == 'indexed' and not rows['docs/a.md'].pending
        assert _texts(project.target) == project.embedded
    else:
        assert rows['docs/a.md'].pending == 'read'
        assert _texts(project.target) == []


def test_a_failed_write_of_the_waiting_file_records_that_files_attempt(project, monkeypatch):
    write = file_ledger.write_files

    def refuse_a(conn, rows):
        rows = list(rows)
        if any(row.source_path == 'docs/a.md' and row.verdict == 'indexed' for row in rows):
            raise ValueError('a row this writer cannot store')
        return write(conn, rows)

    monkeypatch.setattr(file_ledger, 'write_files', refuse_a)
    with pytest.raises(LossNotProven, match='docs/a.md'):
        project.candidate('ws-a', cold=True)
    rows = _rows(project.target)
    assert rows['docs/a.md'].attempt_cause == 'unknown:ValueError'
    assert rows['docs/b.md'].verdict == rows['docs/c.md'].verdict == 'indexed'
    assert _texts(project.target, 'docs/a.md') == []


def test_a_write_failure_that_stops_the_build_stops_the_next_files_model_work(tmp_path, monkeypatch):
    _ram(monkeypatch, 30)
    monkeypatch.setattr(embedders, 'EMBED_BATCH_SIZE', 1)
    project = _Workspaces(tmp_path, {'ws-a': {'a.md': _note('one'), 'b.md': _sections('two', 3),
                                              'c.md': _note('three')}})
    model_has_b, write_failed = Event(), Event()
    batches, works, stopped, joined = [], [], [], []
    write, embed_later, ingest = file_ledger.write_files, file_ingest.FileRun.embed_later, file_ingest.ingest_file
    embed = project.embed

    def started(run, embedding, chunks):
        works.append(embed_later(run, embedding, chunks))
        return works[-1]

    def turn(*args, **kwargs):
        try:
            return ingest(*args, **kwargs)
        except OSError:
            joined.append(works[-1].future.done())
            raise

    def fail_a(conn, rows):
        rows = list(rows)
        if any(row.source_path == 'docs/a.md' and row.verdict == 'indexed' for row in rows):
            assert model_has_b.wait(15)
            write_failed.set()
            raise OSError('the disk is full')
        return write(conn, rows)

    def embedding(chunks):
        batches.append(chunks)
        if any('two' in chunk['content'] for chunk in chunks):
            model_has_b.set()
            if write_failed.wait(15):
                # The batch in flight outlasts the writer's request to stop, and a writer that did not wait for
                # it would leave the turn first.
                stopped.append(works[-1].stop.wait(15))
                time.sleep(0.3)
        return embed(chunks)

    with monkeypatch.context() as patch:
        patch.setattr(file_ingest.FileRun, 'embed_later', started)
        patch.setattr(file_ingest, 'ingest_file', turn)
        patch.setattr(file_ledger, 'write_files', fail_a)
        patch.setattr(project, 'embed', embedding)
        with pytest.raises(OSError, match='the disk is full'):
            project.candidate('ws-a', cold=True)
    # b.md's model work ended with the batch in flight and was joined before the error left b.md's turn.
    assert stopped == joined == [True] and len(batches) == 2
    assert not any(thread.name.startswith('daecore-embed') for thread in threads())
    assert _texts(project.target) == []
    # Unstopped, b.md gives the model a batch for each of its passages.
    path, _ = project.candidate('ws-a', cold=True)
    assert len(_texts(path, 'docs/b.md')) > 1


def test_a_model_input_failure_belongs_to_the_file_being_embedded(project, monkeypatch):
    embed = project.embed

    def refuse_b(chunks):
        if any('two' in chunk['content'] for chunk in chunks):
            raise ValueError('the input tensor has the wrong shape')
        return embed(chunks)

    monkeypatch.setattr(project, 'embed', refuse_b)
    with pytest.raises(LossNotProven, match='docs/b.md'):
        project.candidate('ws-a', cold=True)
    rows = _rows(project.target)
    assert rows['docs/b.md'].attempt_cause == 'embedding_input'
    assert rows['docs/a.md'].verdict == rows['docs/c.md'].verdict == 'indexed'


def test_a_change_that_removes_passages_is_written_before_the_next_lookup(tmp_path):
    """Its removals change what the next file's lookup finds, so its write does not wait."""
    from tests.indexing.test_file_ingest import _NOW, _served, _workspaces

    root = _workspaces(tmp_path, **{'ws-a': {'a.md': _note('kept apart')}})['ws-a']
    (root / 'docs' / 'a.md').write_bytes(_note('replaced'))
    (root / 'docs' / 'b.md').write_bytes(_note('kept apart'))
    config = _served(root)
    source = next(source for source in config.sources if source.name == 'docs')
    embedded = []

    def embed(chunks):
        embedded.extend(chunk['content'] for chunk in chunks)
        return {chunk_projection.resolve_chunk_id(chunk, workspace_id='ws-a'):
                vector_encoding.pack_embedding(_vector(chunk['content'])) for chunk in chunks}

    with closing(connections.open_db(config.index_path)) as conn, file_ingest.FileRun('ws-a') as run:
        run.defer_writes = True
        replaced, added = (file_ingest.ingest_file(config, source, root / 'docs' / name, conn=conn, embed=embed,
                                                   now=_NOW, run=run) for name in ('a.md', 'b.md'))
        assert run.pending_write(replaced) is None and run.pending_write(added) is not None
        run.write_pending()
    # a.md's write removed the only copy of its old text, so b.md embeds that text again.
    assert [('replaced' in text, 'kept apart' in text) for text in embedded] == [(True, False), (False, True)]


def test_reading_ahead_into_a_missing_file_writes_nothing(project, monkeypatch):
    main = get_ident()
    embedding_b, committed_a = Event(), Event()
    committed = []
    embed = project.embed

    def before(key):
        if key == 'docs/a.md':
            assert embedding_b.wait(15)  # a.md still commits only once the model has b.md

    def after(key):
        committed.append(key)
        if key == 'docs/a.md':
            committed_a.set()

    def embedding(chunks):
        assert get_ident() != main
        if not project.embedded:
            # b.md's turn will look ahead at c.md, which is gone by then.
            (project.roots['ws-a'] / 'docs/c.md').unlink()
        if any('two' in chunk['content'] for chunk in chunks):
            embedding_b.set()
            assert committed_a.wait(15)
        return embed(chunks)

    _on_file_commit(monkeypatch, before=before, after=after)
    monkeypatch.setattr(project, 'embed', embedding)
    path, _ = project.candidate('ws-a', cold=True)
    assert committed == ['docs/a.md', 'docs/b.md']
    assert _texts(path, 'docs/c.md') == [] and 'docs/c.md' not in _rows(path)


def test_a_missing_files_guards_count_the_file_waiting_to_be_written(tmp_path, monkeypatch):
    """A file the guards protect needs a sibling that is still there and owed nothing: the file before it."""
    _ram(monkeypatch, 30)
    names = [f'{letter}.md' for letter in 'abcdefghijk']
    project = _Workspaces(tmp_path, {'ws-a': {name: _note(name) for name in names}})
    embed, mark = project.embed, file_ledger.mark
    confirmed = []

    def embedding(chunks):
        if not project.embedded:
            (project.roots['ws-a'] / 'docs/b.md').unlink()
        return embed(chunks)

    def marked(conn, workspace_id, marks, *args, **kwargs):
        confirmed.extend(key for key, pending in marks.items() if pending == 'confirm')
        return mark(conn, workspace_id, marks, *args, **kwargs)

    monkeypatch.setattr(project, 'embed', embedding)
    monkeypatch.setattr(file_ledger, 'mark', marked)
    path, _ = project.candidate('ws-a', cold=True)
    # a.md, written before b.md's guards are counted, witnesses that b.md's loss is not the whole folder's.
    assert confirmed == []
    assert 'docs/b.md' not in _rows(path) and len(_texts(path)) == len(names) - 1
