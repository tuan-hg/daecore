"""An edit that needs a whole-workspace walk is done once the walk says someone else acts next: a later walk when
another walk is running, and the regular sweep when no walk can list the edit's folder."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Event

from watchdog.events import FileCreatedEvent

from daecore.eligibility import survey_walk
from tests._helpers.watching import wait_for


def _folder_behind_a_link(harness):
    """A folder its declaration leaves out but reaches through a link: only a walk can place a new file there."""
    from tests.indexing.test_sweep import _link

    folder = harness.root / 'docs' / 'drafts'
    folder.mkdir()
    (folder / 'first.md').write_text('# First\n\nRead through the link to its folder.', encoding='utf-8')
    _link(harness.root / 'docs' / 'linked', folder)
    assert harness.serving.watchers.reconcile_documents('startup') == {'ws-test': 'complete'}
    assert harness.file('docs/drafts/first.md').selected_as == 'linked/first.md'
    return folder


def test_a_new_file_under_a_declaration_is_read_on_its_own_turn(watched_corpus):
    harness = watched_corpus
    new = harness.root / 'docs' / 'new.md'
    new.write_text('# New\n\nIts path alone says which source takes it.', encoding='utf-8')
    harness.emit(FileCreatedEvent(str(new)))

    (turn,) = wait_for(lambda: [row for row in harness.receipts('file_turn') if row['source_path'] == 'docs/new.md'])

    assert (turn['action'], harness.file('docs/new.md').verdict) == ('indexed', 'indexed')
    assert [row for row in harness.receipts('watcher_sweep') if row['trigger'] == 'event'] == []


def test_an_edit_that_needs_a_walk_while_one_runs_is_handled_and_the_next_walk_reads_it(watched_corpus, monkeypatch):
    harness = watched_corpus
    watchers = harness.serving.watchers
    new, key = _folder_behind_a_link(harness) / 'new.md', 'docs/drafts/new.md'
    entered, resume = Event(), Event()
    survey = survey_walk.survey_workspace

    def held(*args, **kwargs):
        looked = survey(*args, **kwargs)
        entered.set()
        assert resume.wait(20)
        return looked

    monkeypatch.setattr(survey_walk, 'survey_workspace', held)
    with ThreadPoolExecutor(1) as workers:
        running = workers.submit(copy_context().run, watchers.reconcile_documents, 'startup')
        assert entered.wait(20)
        try:
            new.write_text('# New\n\nWritten while the workspace was being walked.', encoding='utf-8')
            harness.emit(FileCreatedEvent(str(new)))

            def handled():
                queue = watchers.snapshot()['corpus']
                return (queue['queue_depth'], queue['inflight'], queue['dirty_scopes']) == (0, 0, 0) and [
                    row for row in harness.receipts('file_turn') if row['source_path'] == key]

            # The edit's turn owed a walk and returned at once: it neither waited for the running walk nor
            # stayed queued to retry.
            (turn,) = wait_for(handled)
            assert turn['action'] == 'survey'
            assert harness.file(key) is None
        finally:
            resume.set()
        assert running.result(timeout=20) == {'ws-test': 'complete'}
    monkeypatch.setattr(survey_walk, 'survey_workspace', survey)
    # The running walk began before the edit, so it did not answer it. The timer's next walk does.
    assert harness.file(key) is None
    assert watchers.reconcile_documents('timer') == {'ws-test': 'complete'}
    row = harness.file(key)
    assert (row.verdict, row.pending) == ('indexed', None)


def test_a_new_file_in_a_folder_daecore_cannot_list_takes_one_walk(watched_corpus):
    from types import SimpleNamespace

    from tests.indexing.test_sweep import _unlistable

    harness = watched_corpus
    watchers = harness.serving.watchers
    locked = harness.root / 'docs' / 'locked'
    locked.mkdir()
    new = locked / 'new.md'
    new.write_text('# New\n\nWritten in a folder Daecore cannot list.', encoding='utf-8')
    with _unlistable(SimpleNamespace(root=harness.root), 'docs/locked'):
        assert watchers.reconcile_documents('startup') == {'ws-test': 'folders-unlisted'}
        harness.emit(FileCreatedEvent(str(new)))

        def handled():
            queue = watchers.snapshot()['corpus']
            return (queue['queue_depth'], queue['inflight'], queue['dirty_scopes']) == (0, 0, 0) and [
                row for row in harness.receipts('file_turn') if row['source_path'] == 'docs/locked/new.md']

        # Only a listing of the folder can place the file, so its turn asks for a walk. The walk cannot list the
        # folder either and leaves it to the regular sweep, so the event is done rather than tried again.
        (turn,) = wait_for(handled)
    assert turn['action'] == 'survey'
    assert [row['end'] for row in harness.receipts('watcher_sweep') if row['trigger'] == 'event'] == [
        'folders-unlisted']
