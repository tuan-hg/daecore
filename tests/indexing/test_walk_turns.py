"""One walk of a workspace at a time in the service, a walk that waited answers only what is still owed, and each
walk's result says who acts next.

A walk lists a whole workspace and compares the listing with the ledger. A test that needs two walks holds one at its
listing with an event, so the order of walks is fixed without sleeping.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest

from daecore.eligibility import survey_walk
from daecore.observability import query_log
from daecore.observability.semconv import validate_event_record
from daecore.retrieval import file_turns
from daecore.retrieval.file_turns import Walked
from daecore.server.lifecycle import ServingContext
from daecore.server.watch import corpus_mutation
from tests.indexing.test_sweep import _DECLARED, _NOTE, _T0, _Embedder, _unlistable, _Workspace

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


class _Walks:
    """Hold the first listing after ``arm`` until released, and say whether a later caller waited for its turn
    or listed. Build it before the serving context, whose dispatcher makes its gate from ``Condition``."""

    def __init__(self, monkeypatch, *, armed=True, during=None):
        self.armed = armed
        self.listings = 0
        self.entered, self.resume, self.arrived = Event(), Event(), Event()
        self.order = []
        survey = survey_walk.survey_workspace

        def listing(*args, **kwargs):
            if not self.armed:
                return survey(*args, **kwargs)
            self.listings += 1
            if self.listings > 1:
                self.order.append('listed')
                self.arrived.set()
            looked = survey(*args, **kwargs)
            if self.listings == 1:
                if during is not None:
                    during()
                self.entered.set()
                assert self.resume.wait(20)
            return looked

        class Gate(file_turns.Condition):
            def wait(gate, timeout=None):
                # Called only while a caller's predicate is false: it now waits for its turn.
                if self.armed:
                    self.order.append('waited')
                    self.arrived.set()
                return super().wait(timeout)

        monkeypatch.setattr(survey_walk, 'survey_workspace', listing)
        monkeypatch.setattr(file_turns, 'Condition', Gate)

    def arm(self):
        self.listings = 0
        self.order.clear()
        for event in (self.entered, self.resume, self.arrived):
            event.clear()
        self.armed = True


def _walk(workers, turns, config, **kwargs):
    return workers.submit(copy_context().run, turns.check_workspace, config, **kwargs)


def _walk_records():
    path = query_log.reindex_log_path()
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    for row in rows:
        assert not validate_event_record('reindex_events', row, file=path.name), row
    return [row for row in rows if row['kind'] == 'watcher_sweep']


def test_a_second_walk_of_a_workspace_skips_or_waits_and_neither_is_thrown_away(tmp_path, monkeypatch):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE})
    walks = _Walks(monkeypatch)
    before = workspace.workspace()
    with ServingContext(workspace.config) as serving, ThreadPoolExecutor(2) as workers:
        turns = serving.file_turns
        first = _walk(workers, turns, workspace.config, trigger='policy')
        assert walks.entered.wait(20)
        try:
            # Owed while the first walk lists: it began before the request, so only a later walk answers it.
            assert turns.request(workspace.config, 'a test asked') == 'owed'
            assert turns.check_workspace(workspace.config, trigger='timer', when_busy='skip').end == 'busy'
            # The gate belongs to one workspace: another one's walk neither waits nor answers busy.
            other = replace(workspace.config, workspace_id='ws-b')
            assert turns.check_workspace(other, trigger='timer', when_busy='skip').end == 'deferred'
            second = _walk(workers, turns, workspace.config, trigger='policy')
            assert walks.arrived.wait(20)
        finally:
            walks.resume.set()
        assert walks.order[0] == 'waited'
        assert first.result(timeout=20).end == 'complete'
        assert second.result(timeout=20).end == 'complete'
    after = workspace.workspace()
    assert walks.listings == 2
    assert after.membership_epoch == before.membership_epoch + 2
    assert after.sweep_covered == after.sweep_requested == before.sweep_requested + 1


def test_a_walk_that_waited_does_not_walk_again_for_what_the_walk_before_it_answered(tmp_path, monkeypatch):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    walks = _Walks(monkeypatch)
    before = workspace.workspace()
    with ServingContext(workspace.config) as serving, ThreadPoolExecutor(2) as workers:
        turns = serving.file_turns
        first = _walk(workers, turns, workspace.config, trigger='policy')
        assert walks.entered.wait(20)
        try:
            second = _walk(workers, turns, workspace.config, trigger='policy')
            assert walks.arrived.wait(20)
        finally:
            walks.resume.set()
        assert first.result(timeout=20).end == 'complete'
        assert second.result(timeout=20).end == 'current'
    assert walks.order == ['waited'] and walks.listings == 1
    assert workspace.workspace().membership_epoch == before.membership_epoch + 1


def test_a_request_the_ledger_could_not_record_keeps_its_follow_up_walk(tmp_path, monkeypatch):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    walks = _Walks(monkeypatch)
    with ServingContext(workspace.config) as serving, ThreadPoolExecutor(2) as workers:
        turns = serving.file_turns
        first = _walk(workers, turns, workspace.config, trigger='policy')
        assert walks.entered.wait(20)
        try:
            # Lost events while the index could not record a sweep: the ledger shows nothing owed.
            turns.note_unrecorded(workspace.config)
            second = _walk(workers, turns, workspace.config, trigger='policy')
            assert walks.arrived.wait(20)
        finally:
            walks.resume.set()
        assert first.result(timeout=20).end == 'complete'
        assert second.result(timeout=20).end == 'complete'
        assert walks.order[0] == 'waited' and walks.listings == 2
        # The follow-up began after the request and compared everything, so a later waiter has nothing to answer.
        walks.arm()
        third = _walk(workers, turns, workspace.config, trigger='policy')
        assert walks.entered.wait(20)
        try:
            fourth = _walk(workers, turns, workspace.config, trigger='policy')
            assert walks.arrived.wait(20)
        finally:
            walks.resume.set()
        assert third.result(timeout=20).end == 'complete'
        assert fourth.result(timeout=20).end == 'current'
    assert walks.order == ['waited'] and walks.listings == 1


def test_a_walk_never_starts_another_walk(tmp_path, monkeypatch):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    refused = []

    with ServingContext(workspace.config) as serving:
        def nested():
            with pytest.raises(RuntimeError, match='started another walk'):
                serving.file_turns.check_workspace(workspace.config, trigger='timer', when_busy='skip')
            refused.append(True)

        walks = _Walks(monkeypatch, during=nested)
        walks.resume.set()
        assert serving.file_turns.check_workspace(workspace.config, trigger='policy').end == 'complete'
    assert refused == [True]


def test_a_walk_that_waited_while_background_work_was_asked_to_stop_does_not_begin(tmp_path, monkeypatch):
    from daecore.daemon.quiescence import get_quiescence_controller

    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    walks = _Walks(monkeypatch)
    before = workspace.workspace()
    with ServingContext(workspace.config) as serving, ThreadPoolExecutor(2) as workers:
        turns = serving.file_turns
        first = _walk(workers, turns, workspace.config, trigger='policy')
        assert walks.entered.wait(20)
        try:
            assert turns.request(workspace.config, 'a test asked') == 'owed'
            second = _walk(workers, turns, workspace.config, trigger='policy')
            assert walks.arrived.wait(20)
            # A stop or maintenance asks background work to finish, then waits for the work it already admitted.
            get_quiescence_controller().request_quiescence('a test stops background work')
        finally:
            walks.resume.set()
        assert first.result(timeout=20).end == 'complete'
        assert second.result(timeout=20).end == 'deferred'
    assert walks.listings == 1
    after = workspace.workspace()
    assert after.membership_epoch == before.membership_epoch + 1
    assert after.sweep_requested == after.sweep_covered + 1


def test_the_service_skips_a_workspace_another_walk_holds_and_a_new_watch_owes_it_a_sweep(tmp_path, monkeypatch):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    walks = _Walks(monkeypatch)
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    before = workspace.workspace()
    with ServingContext(workspace.config) as serving, ThreadPoolExecutor(1) as workers:
        watchers = serving.watchers
        first = _walk(workers, serving.file_turns, workspace.config, trigger='policy')
        assert walks.entered.wait(20)
        try:
            assert watchers.reconcile_documents('timer') == {'ws-a': 'busy'}
            assert workspace.workspace().sweep_requested == before.sweep_requested
            # A watch that starts during a walk owes a walk begun after it, and counts as looked at.
            assert watchers.reconcile_documents('startup') == {'ws-a': 'busy'}
            assert workspace.workspace().sweep_requested == before.sweep_requested + 1
            # Neither ran a walk, so neither wrote a walk record.
            assert _walk_records() == []
        finally:
            walks.resume.set()
        assert first.result(timeout=20).end == 'complete'
        assert walks.listings == 1
        assert watchers.reconcile_documents('timer') == {'ws-a': 'complete'}
    assert walks.listings == 2
    after = workspace.workspace()
    assert after.sweep_covered == after.sweep_requested == before.sweep_requested + 1
    assert [(row['trigger'], row['end']) for row in _walk_records()] == [('timer', 'complete')]


@pytest.mark.parametrize('ending', ['complete', 'folders-unlisted', 'root-unlisted', 'overtaken', 'rules-changed'])
def test_each_walk_record_names_what_started_the_walk_and_how_it_ended(tmp_path, monkeypatch, ending):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'notes/b.md': _NOTE})
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    survey = survey_walk.survey_workspace

    def listing(*args, **kwargs):
        if ending == 'root-unlisted':
            workspace.root.rename(tmp_path / 'away')
        looked = survey(*args, **kwargs)
        if ending == 'overtaken':
            # Another process compares the workspace first, as `daecore sync` does from its own process.
            workspace.sweep(_T0)
        elif ending == 'rules-changed':
            # The workspace's settings change while it is listed, so the walk owes a sweep and records nothing.
            workspace.declare(_DECLARED.format(name='docs') + _DECLARED.format(name='notes')
                              + '[workspace."ws-a".ignore]\npatterns = ["notes/b.md"]\n')
        return looked

    monkeypatch.setattr(survey_walk, 'survey_workspace', listing)
    with _unlistable(workspace, 'notes') if ending == 'folders-unlisted' else nullcontext():
        with ServingContext(workspace.config) as serving:
            answered = serving.watchers.reconcile_documents('startup')
    assert answered == {'ws-a': Walked(ending)}
    (record,) = _walk_records()
    assert (record['trigger'], record['end'], record['degraded']) == ('startup', ending, int(ending != 'complete'))


def _quiet_watches(monkeypatch):
    """Watch roots with no events from the system, so only the test starts walks."""
    from watchdog.observers.api import BaseObserver, EventEmitter

    from daecore import file_watch

    class ManualEmitter(EventEmitter):
        def queue_events(self, timeout):
            self.stopped_event.wait()

    monkeypatch.setattr(file_watch, 'create_observer', lambda on_lost=None: BaseObserver(ManualEmitter))


def test_a_settings_walk_that_waited_times_its_next_sweep_from_its_own_turn(tmp_path, monkeypatch):
    # The service's clock, which the test moves while the settings walk waits for its turn.
    now = [1000.0]
    clock = SimpleNamespace(monotonic=lambda: now[0], perf_counter=time.perf_counter)
    monkeypatch.setattr(file_turns, 'time', clock)
    monkeypatch.setattr(corpus_mutation, 'time', clock)
    _quiet_watches(monkeypatch)
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'docs/b.md': _NOTE})
    walks = _Walks(monkeypatch, armed=False)
    with ServingContext(workspace.config) as serving, ThreadPoolExecutor(2) as workers:
        watchers = serving.watchers
        watchers.start_corpus()
        walks.arm()
        first = _walk(workers, serving.file_turns, workspace.config, trigger='policy')
        assert walks.entered.wait(20)
        try:
            # A settings change the ledger shows as not yet applied: the waiting walk still has work.
            workspace.declare('[workspace."ws-a".ignore]\npatterns = ["docs/a.md"]\n'
                              '[[workspace."ws-a".sources]]\nname = "docs"\npath = "docs"\nfiles = ["*"]\n')
            settings = workers.submit(copy_context().run, watchers.apply_workspace_policy, 'ws-a')
            assert walks.arrived.wait(20)
            now[0] = 1600.0
        finally:
            walks.resume.set()
        # The first walk listed under the old rules, so it owes a sweep and stops.
        assert first.result(timeout=20).end == 'policy'
        assert settings.result(timeout=20) is True
        assert walks.order[0] == 'waited' and walks.listings == 2
        (record,) = [row for row in _walk_records() if row['trigger'] == 'policy']
        assert (record['end'], record['substages']['total_ms']) == ('complete', 0)
        # Fifteen minutes from its turn, not from when it began to wait: not due at 2000, due at 2500.
        now[0] = 2000.0
        assert watchers.reconcile_documents('timer') == {'ws-a': 'complete'}
        assert walks.listings == 2
        now[0] = 2500.0
        assert watchers.reconcile_documents('timer') == {'ws-a': 'complete'}
        assert walks.listings == 3


def _counted_listings(monkeypatch):
    listings = []
    survey = survey_walk.survey_workspace

    def listing(*args, **kwargs):
        listings.append(True)
        return survey(*args, **kwargs)

    monkeypatch.setattr(survey_walk, 'survey_workspace', listing)
    return listings


def test_a_settings_change_walks_once_where_a_folder_cannot_be_listed(tmp_path, monkeypatch):
    from daecore.config import load_authority_document
    from daecore.server.config_observer import ConfigObserver

    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE, 'notes/b.md': _NOTE})
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    _quiet_watches(monkeypatch)
    listings = _counted_listings(monkeypatch)
    now = [0.0]
    with _unlistable(workspace, 'notes'), ServingContext(workspace.config) as serving:
        watchers = serving.watchers
        # As in the service, the files are watched before the settings change.
        watchers.start_corpus()
        listings.clear()
        observer = ConfigObserver(serving=serving, baseline_doc=load_authority_document(),
                                  apply_workspace_policy=watchers.apply_workspace_policy,
                                  apply_all_workspace_policies=watchers.apply_all_workspace_policies,
                                  synchronous=True, clock=lambda: now[0])
        workspace.declare(_DECLARED.format(name='docs') + _DECLARED.format(name='notes')
                          + '[workspace."ws-a".ignore]\npatterns = ["docs/a.md"]\n')
        # A minute of the service looking at its settings once a second.
        for second in range(60):
            now[0] = float(second)
            observer.poll()
    # The walk applied the settings to all it could list, so the observer had nothing to try again.
    assert len(listings) == 1
    assert [(row['trigger'], row['end']) for row in _walk_records() if row['trigger'] != 'startup'] == [
        ('policy', 'folders-unlisted')]
    recorded = workspace.workspace()
    assert (recorded.policy_sha256, recorded.policy_owed) == (workspace.policy().policy_hash, None)


def test_a_settings_walk_another_process_overtook_is_tried_again(tmp_path, monkeypatch):
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    _quiet_watches(monkeypatch)
    survey = survey_walk.survey_workspace
    overtakes = []

    def listing(*args, **kwargs):
        looked = survey(*args, **kwargs)
        if overtakes:
            overtakes.pop()
            # Another process compares the workspace first, as `daecore sync` does from its own process.
            workspace.sweep(_T0)
        return looked

    monkeypatch.setattr(survey_walk, 'survey_workspace', listing)
    with ServingContext(workspace.config) as serving:
        serving.watchers.start_corpus()
        overtakes.append(True)
        # False asks the observer to try again with its growing delay, rather than each second or not at all.
        assert serving.watchers.apply_workspace_policy('ws-a') is False
        assert serving.watchers.apply_workspace_policy('ws-a') is True
    assert [row['end'] for row in _walk_records() if row['trigger'] == 'policy'] == ['overtaken', 'complete']


def test_sync_reports_a_comparison_another_process_overtook_as_busy(tmp_path, monkeypatch):
    from daecore.memory import native_import
    from daecore.sync.catchup import catch_up_all

    monkeypatch.setattr(native_import, 'discover_native_memory_sources', lambda **_kwargs: [])
    workspace = _Workspace(tmp_path, {'docs/a.md': _NOTE})
    survey = survey_walk.survey_workspace

    def overtaken(*args, **kwargs):
        looked = survey(*args, **kwargs)
        # The service compares the workspace first, from its own process.
        workspace.sweep(_T0)
        return looked

    monkeypatch.setattr(survey_walk, 'survey_workspace', overtaken)
    lanes = catch_up_all(refresh=lambda _entry: pytest.fail('a current workspace needs no refresh'))
    # Syncing again finishes the comparison, so the lane says the index stayed busy, not that files went unchecked.
    assert [(lane.lane_id, lane.detail, lane.repair) for lane in lanes if lane.family == 'corpus'] == [
        ('ws-a', 'busy', 'daecore sync')]
