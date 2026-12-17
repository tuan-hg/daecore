"""An edit that needs a whole-workspace walk while one is running leaves it owed, and a later walk takes it."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Event

from watchdog.events import FileCreatedEvent

from daecore import eligibility
from tests._helpers.watching import wait_for


def test_an_edit_that_needs_a_walk_while_one_runs_is_handled_and_the_next_walk_reads_it(watched_corpus, monkeypatch):
    harness = watched_corpus
    watchers = harness.serving.watchers
    entered, resume = Event(), Event()
    survey = eligibility.survey_workspace

    def held(*args, **kwargs):
        looked = survey(*args, **kwargs)
        entered.set()
        assert resume.wait(20)
        return looked

    monkeypatch.setattr(eligibility, 'survey_workspace', held)
    with ThreadPoolExecutor(1) as workers:
        running = workers.submit(copy_context().run, watchers.reconcile_documents, 'startup')
        assert entered.wait(20)
        try:
            # A new path under a declaration: only a whole-workspace walk can decide which source owns it.
            new = harness.root / 'docs' / 'new.md'
            new.write_text('# New\n\nWritten while the workspace was being walked.', encoding='utf-8')
            harness.emit(FileCreatedEvent(str(new)))

            def handled():
                queue = watchers.snapshot()['corpus']
                return (queue['queue_depth'], queue['inflight'], queue['dirty_scopes']) == (0, 0, 0) and [
                    row for row in harness.receipts('file_turn') if row['source_path'] == 'docs/new.md']

            # The edit's turn owed a walk and returned at once: it neither waited for the running walk nor
            # stayed queued to retry.
            (turn,) = wait_for(handled)
            assert turn['action'] == 'survey'
            assert harness.file('docs/new.md') is None
        finally:
            resume.set()
        assert running.result(timeout=20) == {'ws-test': 'complete'}
    monkeypatch.setattr(eligibility, 'survey_workspace', survey)
    # The running walk began before the edit, so it did not answer it. The timer's next walk does.
    assert harness.file('docs/new.md') is None
    assert watchers.reconcile_documents('timer') == {'ws-test': 'complete'}
    row = harness.file('docs/new.md')
    assert (row.verdict, row.pending) == ('indexed', None)
