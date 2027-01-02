"""What a walk leaves behind when it ends early or meets other work, seen at the dispatcher's interface.

Between regular sweeps the timer skips a workspace that owes nothing since its last comparison. So a walk that stopped
before recording what it found must not count as that comparison, and one that was never needed must not undo it.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import copy_context
from dataclasses import replace
from threading import Event, get_ident

import pytest

from daecore.eligibility import survey_walk
from daecore.retrieval import sweep
from daecore.retrieval.file_turns import MarkedEdit, Walked
from daecore.server.lifecycle import ServingContext
from daecore.storage.index import file_ledger
from daecore.storage.index.generations import lease
from daecore.workspace.registry import load_registry
from tests._helpers.workspace_registry import save_registry
from tests.indexing.test_settled_timer import _publish_next_generation
from tests.indexing.test_sweep import _DISCOVERY, _NOTE, _T0, _embed, _unlistable, _Workspace
from tests.indexing.test_walk_turns import _walk, _Walks

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')

_NEW_RULES = _DISCOVERY + '[workspace."ws-a".ignore]\npatterns = ["docs/ignored.md"]\n'


def _tick(turns, config) -> Walked:
    """The timer's look between regular sweeps."""
    return turns.check_workspace(config, trigger='timer', scheduled=False).kind


def _listing_then(monkeypatch, act):
    """Run ``act`` after each listing, before its comparison is recorded. Returns the listings made."""
    listings, survey = [], survey_walk.survey_workspace

    def listing(*args, **kwargs):
        looked = survey(*args, **kwargs)
        listings.append(True)
        act()
        return looked

    monkeypatch.setattr(survey_walk, 'survey_workspace', listing)
    return listings


def _disable(disabled: bool) -> None:
    registry = load_registry()
    save_registry(replace(registry, workspaces=tuple(replace(entry, disabled=disabled) for entry in registry.workspaces)))


def _annotate(workspace, key: str, note: str) -> None:
    """Commit a change to one row, as a file's own turn does."""
    with workspace.connect() as conn:
        file_ledger.write_files(conn, [replace(file_ledger.read_file(conn, 'ws-a', key), notes=note)])
        conn.commit()


def test_a_refused_walk_leaves_the_last_comparison_standing(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    with ServingContext(workspace.config) as serving:
        turns = serving.file_turns
        assert turns.check_workspace(workspace.config, trigger='timer').kind is Walked.COMPLETE
        with lease.generation_lease(workspace.config.index_path):  # As `daecore refresh` holds it.
            assert turns.check_workspace(workspace.config, trigger='policy').kind is Walked.DEFERRED
        assert _tick(turns, workspace.config) is Walked.CURRENT


@pytest.mark.parametrize('can_wait', [False, True])
def test_an_index_taken_while_a_walk_lists_defers_the_walk_or_tells_a_caller_that_can_wait(tmp_path, monkeypatch, can_wait):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    workspace.write('docs/new.md', _NOTE)
    taken = ExitStack()
    listings = _listing_then(monkeypatch, lambda: len(listings) == 1 and taken.enter_context(
        lease.generation_lease(workspace.config.index_path)))
    with ServingContext(workspace.config) as serving:
        turns = serving.file_turns
        with taken:
            if can_wait:
                with pytest.raises(lease.GenerationLeaseHeldError):
                    turns.check_workspace(workspace.config, trigger='sync', wait_turn=True)
            else:
                assert turns.check_workspace(workspace.config, trigger='timer').kind is Walked.DEFERRED
        assert len(listings) == 1
        assert _tick(turns, workspace.config) is Walked.COMPLETE
    assert workspace.row('docs/new.md').pending == 'read'


def test_a_waiting_walk_with_nothing_left_to_do_leaves_the_last_comparison_standing(tmp_path, monkeypatch):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    walks = _Walks(monkeypatch)
    with ServingContext(workspace.config) as serving, ThreadPoolExecutor(2) as workers:
        turns = serving.file_turns
        first = _walk(workers, turns, workspace.config, trigger='policy')
        assert walks.entered.wait(20)
        try:
            second = _walk(workers, turns, workspace.config, trigger='policy')
            assert walks.arrived.wait(20)
        finally:
            walks.resume.set()
        assert first.result(timeout=20).kind is Walked.COMPLETE
        assert second.result(timeout=20).kind is Walked.CURRENT
        assert _tick(turns, workspace.config) is Walked.CURRENT
    assert walks.listings == 1


@pytest.mark.parametrize('new_rules', [False, True], ids=['same-rules', 'new-rules'])
def test_a_walk_of_a_workspace_that_went_away_records_nothing_and_is_made_again(tmp_path, monkeypatch, new_rules):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/ignored.md': _NOTE}, stanza=_DISCOVERY)
    listings = _listing_then(monkeypatch, lambda: len(listings) == 2 and _disable(True))
    with ServingContext(workspace.config) as serving:
        turns = serving.file_turns
        # The walk before this one finished, which must not stand in for the one that stops.
        assert turns.check_workspace(workspace.config, trigger='timer').kind is Walked.COMPLETE
        if new_rules:
            workspace.declare(_NEW_RULES)
        workspace.write('docs/new.md', _NOTE)
        before = workspace.workspace()
        assert turns.check_workspace(workspace.config, trigger='timer').kind is Walked.DEFERRED
        assert workspace.workspace() == before and workspace.row('docs/new.md') is None
        _disable(False)
        assert _tick(turns, workspace.config) is Walked.COMPLETE
    assert workspace.row('docs/new.md').pending == 'read'
    assert (workspace.row('docs/ignored.md') is None) == new_rules


@pytest.mark.parametrize('new_rules', [False, True], ids=['same-rules', 'new-rules'])
def test_a_walk_stops_when_another_index_is_served_before_it_records(tmp_path, monkeypatch, new_rules):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE}, stanza=_DISCOVERY)
    if new_rules:
        workspace.declare(_NEW_RULES)
    workspace.write('docs/new.md', _NOTE)
    published = []
    _listing_then(monkeypatch, lambda: published or published.append(_publish_next_generation(workspace)))
    with ServingContext(workspace.config) as serving:
        turns = serving.file_turns
        assert turns.check_workspace(workspace.config, trigger='timer').kind is Walked.NEW_INDEX
        assert workspace.row('docs/new.md') is None
        assert _tick(turns, workspace.config) is Walked.COMPLETE
    assert workspace.row('docs/new.md').pending == 'read'


@pytest.mark.parametrize('new_rules', [False, True], ids=['same-rules', 'new-rules'])
@pytest.mark.parametrize('changes', [1, None], ids=['once', 'always'])
def test_a_listing_is_compared_again_after_a_row_changes_but_not_without_end(tmp_path, monkeypatch, changes, new_rules):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE}, stanza=_DISCOVERY)
    if new_rules:
        workspace.declare(_NEW_RULES)
    (workspace.root / 'docs/b.md').unlink()
    noted = []

    def raced(real):
        def compare(*args, publish, **options):
            def change_first(compared, **part):
                assert len(noted) < 20, 'the walk never gave up'
                if changes is None or len(noted) < changes:
                    noted.append(f'note {len(noted)}')
                    _annotate(workspace, 'docs/b.md', noted[-1])
                return publish(compared, **part)
            return real(*args, publish=change_first, **options)
        return compare

    listings = _listing_then(monkeypatch, lambda: None)
    for name in ('apply_policy', 'sweep_workspace'):
        monkeypatch.setattr(sweep, name, raced(getattr(sweep, name)))
    with ServingContext(workspace.config) as serving:
        turns = serving.file_turns
        end = turns.check_workspace(workspace.config, trigger='timer').kind
        assert len(listings) == 1
        if changes is None:
            assert end is Walked.ROWS_CHANGED
            assert workspace.row('docs/b.md').notes == noted[-1]
            changes = 0
            # Nothing was recorded, so the next tick walks again rather than take this for its comparison.
            assert _tick(turns, workspace.config) is Walked.COMPLETE
        else:
            assert end is Walked.COMPLETE
    row = workspace.row('docs/b.md')
    assert row is None or row.pending == 'withdraw'


def test_a_sync_never_records_its_second_comparison_over_a_turn_taken_meanwhile(tmp_path, monkeypatch):
    """Under new rules a sync compares one listing twice: to apply the rules, then to check each file's content."""
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE}, stanza=_DISCOVERY)
    workspace.declare(_NEW_RULES)
    stamp = (workspace.root / 'docs/b.md').stat().st_mtime_ns
    # The same size and time, so only the content check finds this edit.
    workspace.write('docs/b.md', _NOTE.replace(b'person', b'people'), mtime_ns=stamp)
    compared_twice, real = [], sweep.sweep_workspace

    def raced(*args, publish, **options):
        def change_first(compared):
            assert 'docs/b.md' in compared.affected_keys()
            compared_twice.append(True)
            if len(compared_twice) == 1:
                _annotate(workspace, 'docs/b.md', 'a turn taken meanwhile')
            return publish(compared)
        return real(*args, publish=change_first, **options)

    monkeypatch.setattr(sweep, 'sweep_workspace', raced)
    with ServingContext(workspace.config) as serving:
        assert serving.file_turns.check_workspace(workspace.config, trigger='sync').kind is Walked.COMPLETE
    assert len(compared_twice) == 2  # The turn's row counted, so the listing was compared with it once more.
    row = workspace.row('docs/b.md')
    assert (row.pending, row.notes) == ('read', 'a turn taken meanwhile')


def test_rules_that_cannot_be_applied_yet_are_not_walked_for_on_every_tick(tmp_path, monkeypatch):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/ignored.md': _NOTE}, stanza=_DISCOVERY)
    workspace.declare(_NEW_RULES)
    listings = _listing_then(monkeypatch, lambda: None)
    with ServingContext(workspace.config) as serving:
        turns = serving.file_turns
        with _unlistable(workspace, '.'):
            assert turns.check_workspace(workspace.config, trigger='timer').kind is Walked.ROOT_UNLISTED
            # The first walk recorded that the rules are owed, which the second finds. Then nothing is new.
            assert [_tick(turns, workspace.config) for _ in range(3)] == [
                Walked.ROOT_UNLISTED, Walked.CURRENT, Walked.CURRENT]
        assert len(listings) == 2
        assert workspace.row('docs/ignored.md') is not None  # The rules wait whole for the folder.
        assert turns.check_workspace(workspace.config, trigger='timer').kind is Walked.COMPLETE
        assert workspace.row('docs/ignored.md') is None


@pytest.mark.parametrize('own_listing', [False, True], ids=['sync', 'names'])
def test_a_walk_that_must_look_for_itself_is_not_answered_by_the_one_it_waited_for(tmp_path, monkeypatch, own_listing):
    """A sync checks every file's content, and the name scan reads the folder's names while it walks."""
    from daecore.filesystem_walk import walk_shared

    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    walks, scanned = _Walks(monkeypatch), []

    def scan(walk):
        scanned.append(True)
        return walk.finish(walk_shared(walk.root, walk.rules, containment_root=walk.root))

    asked = {'trigger': 'names', 'survey_with': scan} if own_listing else {'trigger': 'sync'}
    with ServingContext(workspace.config) as serving, ThreadPoolExecutor(2) as workers:
        turns = serving.file_turns
        first = _walk(workers, turns, workspace.config, trigger='policy')
        assert walks.entered.wait(20)
        try:
            second = _walk(workers, turns, workspace.config, **asked)
            assert walks.arrived.wait(20)
        finally:
            walks.resume.set()
        assert first.result(timeout=20).kind is Walked.COMPLETE
        assert second.result(timeout=20).kind is Walked.COMPLETE
    assert (walks.listings, len(scanned)) == ((1, 1) if own_listing else (2, 0))


def test_a_walk_that_missed_a_folder_leaves_an_unrecorded_request_for_the_next(tmp_path, monkeypatch):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'notes/b.md': _NOTE})
    walks = _Walks(monkeypatch)
    with _unlistable(workspace, 'notes'), ServingContext(workspace.config) as serving, ThreadPoolExecutor(2) as workers:
        turns = serving.file_turns
        # Lost events while the index could not record a sweep: the ledger shows nothing owed.
        turns.note_unrecorded(workspace.config)
        first = _walk(workers, turns, workspace.config, trigger='policy')
        assert walks.entered.wait(20)
        try:
            second = _walk(workers, turns, workspace.config, trigger='policy')
            assert walks.arrived.wait(20)
        finally:
            walks.resume.set()
        assert first.result(timeout=20).kind is Walked.FOLDERS_UNLISTED
        assert second.result(timeout=20).kind is Walked.FOLDERS_UNLISTED
    assert walks.listings == 2


def test_a_mark_for_one_file_never_stands_for_an_edit_of_another(tmp_path):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE})
    workspace.write('docs/b.md', _NOTE + b'Edited.\n')
    with ServingContext(workspace.config) as serving:
        turns = serving.file_turns
        mark = turns.mark_edit(workspace.config, 'docs/a.md')
        assert isinstance(mark, MarkedEdit)
        assert turns.observe(workspace.config, 'docs/b.md', embed=_embed, marked=mark) == 'indexed'


@pytest.mark.parametrize('arrives', ['edit', 'request'])
def test_an_arrival_goes_before_background_work_that_already_waits(tmp_path, monkeypatch, arrives):
    """One background turn at a time has the index, so an arrival waits for at most the one that runs."""
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE})
    workspace.write('docs/a.md', _NOTE + b'Due in the background.\n')
    workspace.write('docs/b.md', _NOTE + b'Edited.\n')
    assert set(workspace.sweep(_T0).due) == {'docs/a.md', 'docs/b.md'}
    threads, order = {}, []
    reading, resume, arrived, walking = Event(), Event(), Event(), Event()
    writer = ServingContext.index_updates

    @contextmanager
    def observed(serving):
        who = threads.get(get_ident())
        if who == 'arrival':
            arrived.set()
        with writer(serving):
            order.append(who)
            yield

    def slow(chunks):
        reading.set()
        assert resume.wait(20)
        return _embed(chunks)

    def named(who, call, *args, started=None, **options):
        threads[get_ident()] = who
        if started is not None:
            started.set()
        return call(*args, **options)

    monkeypatch.setattr(ServingContext, 'index_updates', observed)
    config = workspace.config
    with ServingContext(config) as serving, ThreadPoolExecutor(3) as workers:
        turns = serving.file_turns

        def submit(who, call, *args, **options):
            return workers.submit(copy_context().run, named, who, call, *args, **options)

        running = submit('running', turns.drain_pass, config, embed=slow, now=_T0)
        assert reading.wait(20)
        try:
            waiting = submit('waiting', turns.check_workspace, config, trigger='timer', started=walking)
            assert walking.wait(20)
            time.sleep(0.2)  # Let it reach its place. Arriving late it would still go last.
            before = len(order)
            arrival = (submit('arrival', turns.foreground, config, 'docs/b.md', embed=_embed, now=_T0) if arrives == 'edit'
                       else submit('arrival', turns.request, config, 'events lost'))
            assert arrived.wait(20), 'it waits behind background work'
        finally:
            resume.set()
        assert arrival.result(timeout=20) == ('indexed' if arrives == 'edit' else 'owed')
        running.result(timeout=20)
        waiting.result(timeout=20)
    assert order[before] == 'arrival'


def test_an_edit_waits_for_one_row_not_for_every_row_a_walk_checks_again(tmp_path, monkeypatch):
    """Before it records, a walk holding the writer looks again at each row it would change."""
    workspace = _Workspace(tmp_path, {'docs/seed.md': _NOTE, 'docs/edited.md': _NOTE})
    for n in range(40):
        workspace.write(f'docs/{n:02}.md', _NOTE)
    walker, turns_taken, checked, edits = get_ident(), [], [], []
    queued, recording = Event(), Event()
    writer, read = ServingContext.index_updates, file_ledger.read_file

    @contextmanager
    def observed(serving):
        if get_ident() != walker:
            queued.set()
            assert recording.wait(20)
            with writer(serving):
                yield
            return
        turns_taken.append(True)
        if len(turns_taken) == 2:
            # The walk is about to record. Another commit makes it check its rows, and an edit arrives.
            _annotate(workspace, 'docs/seed.md', 'an unrelated commit')
            edits.append(workers.submit(copy_context().run, serving.file_turns.foreground, workspace.config,
                                        'docs/edited.md', embed=_embed, now=_T0))
            assert queued.wait(20)
        with writer(serving):
            if queued.is_set():
                recording.set()
            yield

    def counted(*args, **options):
        if recording.is_set() and get_ident() == walker:
            checked.append(args)
        return read(*args, **options)

    monkeypatch.setattr(ServingContext, 'index_updates', observed)
    monkeypatch.setattr(file_ledger, 'read_file', counted)
    with ThreadPoolExecutor(1) as workers, ServingContext(workspace.config) as serving:
        assert serving.file_turns.check_workspace(workspace.config, trigger='timer').kind is Walked.EDIT_WAITING
        assert len(checked) <= 1
        edits[0].result(timeout=20)
        assert workspace.row('docs/00.md') is None
        # Nothing was recorded, so the next tick walks again rather than take this for its comparison.
        assert _tick(serving.file_turns, workspace.config) is Walked.COMPLETE
    assert workspace.row('docs/00.md').pending == 'read'


def test_a_file_that_cannot_be_examined_waits_for_a_later_tick(tmp_path, monkeypatch):
    """It stays due, so going on while any file is would never end."""
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE})
    workspace.write('docs/a.md', _NOTE + b'Edited.\n')
    (workspace.root / 'docs/b.md').unlink()
    assert set(workspace.sweep(_T0).due) == {'docs/a.md', 'docs/b.md'}
    turns_taken, stat = [], os.stat

    def denied(path, *args, **kwargs):
        if not isinstance(path, int) and os.path.basename(os.fspath(path)) == 'b.md':
            raise PermissionError(13, 'denied', os.fspath(path))
        return stat(path, *args, **kwargs)

    def taken(key, action):
        turns_taken.append((key, action))
        assert len(turns_taken) < 10, 'the pass never ended'

    with ServingContext(workspace.config) as serving, monkeypatch.context() as patch:
        patch.setattr(os, 'stat', denied)
        result = serving.file_turns.drain_ready(workspace.config, embed=_embed, on_turn=taken)
    assert (result.end, turns_taken) == ('unexamined', [('docs/a.md', 'indexed'), ('docs/b.md', 'unexamined')])
    assert workspace.row('docs/b.md').pending == 'withdraw'


def test_a_catch_up_hears_once_how_many_files_are_due(tmp_path):
    from daecore.retrieval.ledger_comparison import SettleWatch

    workspace = _Workspace(tmp_path, {'docs/seed.md': _NOTE})
    for n in range(40):  # More than one page of due files.
        workspace.write(f'docs/{n:02}.md', _NOTE)
    assert len(workspace.sweep(_T0).due) == 40
    totals = []

    class Recorder(SettleWatch):
        def reads(self, total):
            totals.append(total)

    with ServingContext(workspace.config) as serving:
        serving.file_turns.drain_ready(workspace.config, embed=_embed, watch=Recorder())
    assert [total for total in totals if total] == [40]
