"""What startup and a watched catch-up read, retry and report after events were missed."""
from __future__ import annotations

import hashlib
from datetime import timedelta

import pytest

from daecore.server.lifecycle import ServingContext
from daecore.storage.index.generations import lease
from daecore.workspace.registry import load_registry
from tests.indexing.test_file_turns import _backlog
from tests.indexing.test_sweep import (
    _NOTE,
    _embed,
    _Embedder,
    _locked,
    _opens,
    _Workspace,
)

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


def _hold_generation(base, channel):
    with channel, lease.generation_lease(base):
        channel.send('held')
        assert channel.recv() == 'release'


@pytest.mark.parametrize('due', [False, True])
def test_startup_retries_an_unreadable_file_only_after_its_deadline(tmp_path, monkeypatch, due):
    from datetime import UTC, datetime

    import watchdog.observers
    from watchdog.observers.polling import PollingObserver


    key = 'docs/guide.md'
    workspace = _Workspace(tmp_path, {key: _NOTE})
    workspace.write(key, _NOTE + b'text saved while the reader could not open the file')
    attempt_at = datetime.now(UTC) - (timedelta(days=1) if due else timedelta())
    with _locked('guide.md'):
        assert workspace.settle(attempt_at) == {key: 'attempt'}
    failed = workspace.row(key)
    assert failed.attempt_cause and failed.next_attempt_at

    monkeypatch.setattr(watchdog.observers, 'Observer', lambda: PollingObserver(timeout=60))
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    with _opens() as opened, ServingContext(workspace.config) as serving:
        serving.watchers.start_corpus()
    row = workspace.row(key)
    assert ('guide.md' in opened) is due
    if due:
        assert row.verdict == 'indexed' and row.attempt_cause is None
        assert row.stored_fingerprint != failed.stored_fingerprint
    else:
        assert (row.attempt_count, row.next_attempt_at) == (failed.attempt_count, failed.next_attempt_at)


def test_startup_keeps_byte_specific_parser_refusals_until_the_input_changes(tmp_path, monkeypatch):
    import watchdog.observers
    from watchdog.observers.polling import PollingObserver

    from daecore import input_budget

    monkeypatch.setattr(input_budget, 'JSON_MAX_INPUT_BYTES', 16)
    bad, large = 'docs/bad.json', 'docs/large.json'
    workspace = _Workspace(tmp_path, {bad: b'{not-json', large: b'{"long": "a value too big"}'})
    for key, reason in ((bad, 'malformed'), (large, 'file_limit')):
        row = workspace.row(key)
        assert row.verdict == 'left_out' and row.reason == reason and row.next_attempt_at is None
    monkeypatch.setattr(watchdog.observers, 'Observer', lambda: PollingObserver(timeout=60))
    with _opens() as opened, ServingContext(workspace.config) as serving:
        serving.watchers.start_corpus()
    assert set(opened).isdisjoint({'bad.json', 'large.json'})


def test_startup_settles_an_edit_that_could_not_be_marked_before_shutdown(tmp_path, monkeypatch):
    import multiprocessing

    import watchdog.observers
    from watchdog.events import FileModifiedEvent
    from watchdog.observers.polling import PollingObserver

    from tests._helpers.watching import CorpusHarness
    from tests.indexing.test_sweep import _Embedder

    workspace = _Workspace(tmp_path, {'docs/seed.md': _NOTE})
    key = 'docs/seed.md'
    new_text = _NOTE + b'a change the startup walk can see'
    observers = []

    def observer():
        observers.append(PollingObserver(timeout=60))
        return observers[-1]

    monkeypatch.setattr(watchdog.observers, 'Observer', observer)
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    ctx = multiprocessing.get_context('spawn')
    parent, child = ctx.Pipe()
    holder = ctx.Process(target=_hold_generation, args=(workspace.config.index_path, child))
    try:
        with ServingContext(workspace.config) as serving:
            serving.watchers.start_corpus()
            before = workspace.row(key)
            holder.start()
            child.close()
            assert parent.poll(30) and parent.recv() == 'held'
            workspace.write(key, new_text)
            CorpusHarness(serving, workspace.root, observers).emit(FileModifiedEvent(str(workspace.root / key)))
        assert workspace.row(key) == before
    finally:
        if holder.pid is not None:
            parent.send('release')
            holder.join(30)
            assert holder.exitcode == 0
        parent.close()
        child.close()
    with ServingContext(workspace.config) as restarted:
        restarted.watchers.start_corpus()
    after = workspace.row(key)
    assert after.mark_count > before.mark_count
    assert (after.pending, after.verdict, after.stored_fingerprint) == (
        None, 'indexed', hashlib.sha256(new_text).hexdigest())


def test_the_live_observers_loss_wakes_a_sweep_before_its_deadline(tmp_path, monkeypatch):
    from watchdog.observers.polling import PollingObserver

    from daecore import file_watch

    workspace = _Workspace(tmp_path, {'docs/seed.md': _NOTE})
    callbacks = []

    def observer(on_lost=None):
        callbacks.append(on_lost)
        return PollingObserver(timeout=60)

    monkeypatch.setattr(file_watch, 'create_observer', observer)
    with ServingContext(workspace.config) as serving:
        monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
        serving.watchers.start_corpus()
        before = workspace.workspace()
        workspace.write('docs/later.md', _NOTE)
        callbacks[0](workspace.root)
        assert workspace.workspace().sweep_requested == before.sweep_requested + 1
        assert serving.watchers.reconcile_documents('timer') == {'ws-a': 'complete'}
        assert workspace.row('docs/later.md').verdict == 'indexed'
        after = workspace.workspace()
        assert after.sweep_covered == after.sweep_requested


def test_a_watched_catch_up_hears_the_look_the_comparison_and_every_read(tmp_path):
    # The daemon's in-place catch-up reports what a terminal's live row would show, so status can name it.
    from daecore.retrieval.ledger_comparison import SettleWatch

    workspace, keys = _backlog(tmp_path, 5)
    workspace.write('docs/later.md', _NOTE + b'later')
    heard = {'found': [], 'compared': [], 'reads': [], 'turns': [], 'turned': []}

    class Recorder(SettleWatch):
        def found(self, path):
            heard['found'].append(path)

        def compare(self, done, total, key):
            heard['compared'].append((done, total, key))

        def reads(self, total):
            heard['reads'].append(total)

        def turn(self, key):
            heard['turns'].append(key)

        def turned(self, key, outcome):
            heard['turned'].append((key, outcome))

    with ServingContext(workspace.config) as serving:
        watch = Recorder()
        serving.file_turns.check_workspace(workspace.config, trigger='policy', watch=watch)
        serving.file_turns.drain_ready(workspace.config, embed=_embed, watch=watch)

    files = {'docs/seed.md', 'docs/later.md', *keys}
    assert {path.rsplit('/docs/', 1)[-1] for path in heard['found']} == {key.removeprefix('docs/') for key in files}
    done, total, _key = heard['compared'][-1]
    assert done == total == len(files)
    assert heard['reads'][0] == len(heard['turns']) == len(set(keys) | {'docs/later.md'})
    assert [key for key, _outcome in heard['turned']] == heard['turns']
    assert {outcome for _key, outcome in heard['turned']} == {'indexed'}


def test_a_policy_catch_up_reports_its_workspace_without_writing_a_result_line(tmp_path, monkeypatch, capsys):
    import sys

    from daecore import term
    from daecore.server.watch.corpus_mutation import CorpusMutation

    workspace, _keys = _backlog(tmp_path, 3)
    watches = []
    reconcile = CorpusMutation.reconcile

    def watched(self, config, **kwargs):
        watches.append(kwargs.get('watch'))
        return reconcile(self, config, **kwargs)

    monkeypatch.setattr(CorpusMutation, 'reconcile', watched)
    with ServingContext(workspace.config) as serving:
        monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
        serving.watchers.apply_all_workspace_policies()

    (watch,) = [watch for watch in watches if watch is not None]  # other reconciles are not catch-ups
    name = load_registry().get(workspace.config.workspace_id).display_name
    assert watch.heading == (name, None)  # one workspace needs no position
    assert watch.result() == f'4 files {term.glyph("·", sys.stderr)} 3 new'  # the seed was indexed already
    assert 'workspace 1 of 1' not in capsys.readouterr().err  # the service writes no result line
