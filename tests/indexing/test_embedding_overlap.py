"""Private builds can prepare the next file while preserving ordered, atomic file turns."""
from contextlib import closing
from functools import partial
from threading import Event, current_thread, get_ident

import pytest

from daecore import input_budget
from daecore.file_read import ReadFailed
from daecore.retrieval import file_ingest, ingest_governor
from daecore.retrieval.build.ledger_candidate import LossNotProven
from daecore.storage.index import connections, file_ledger
from tests._authority_fixtures import sync_authority_with_registry
from tests.indexing.test_ledger_approval import _approve, _listed_without
from tests.indexing.test_ledger_candidate import _note, _texts, _Workspaces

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
        assert get_ident() == main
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
