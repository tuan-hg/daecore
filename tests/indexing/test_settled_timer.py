"""A timer pass over a workspace that owes nothing reads its live rows and takes no writer turn."""
from __future__ import annotations

from contextlib import closing, contextmanager
from dataclasses import replace
from datetime import datetime, timedelta

import pytest

from daecore.retrieval import file_turns, sweep
from daecore.server.lifecycle import ServingContext
from daecore.storage.index import connections, file_ledger, index_copy, pointer
from daecore.storage.index.generations import candidates, lease, publication
from daecore.storage.index.pointer import resolve_index_path
from daecore.workspace.registry import load_registry
from tests._helpers.workspace_registry import save_registry
from tests.indexing.test_sweep import _DECLARED, _NOTE, _T0, _Embedder, _locked, _Workspace

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.setattr(ServingContext, 'delta_embedder', _Embedder())
    return _Workspace(tmp_path, {'docs/seed.md': _NOTE})


def _lease_record(work):
    """Every holder of the index's generation lease leaves its own time here."""
    return lease.generation_lease_path(work.config.index_path).read_bytes()


@contextmanager
def _settled(work):
    """A service whose last pass found nothing to do, with its timer."""
    with ServingContext(work.config) as serving:
        def timer():
            return serving.watchers.reconcile_documents('timer')

        assert serving.watchers.reconcile_documents('startup') == {'ws-a': 'complete'}
        assert timer() == {'ws-a': 'complete'}
        yield serving, timer


def _indexed(work, key):
    row = work.row(key)
    return row is not None and row.verdict == 'indexed' and row.pending is None


def test_quiet_ticks_take_no_lease_and_open_the_index_once(work, monkeypatch):
    with _settled(work) as (_serving, timer):
        opened = []
        for name in ('open_db', 'open_db_readonly'):
            real = getattr(connections, name)
            monkeypatch.setattr(connections, name, lambda *a, real=real, **kw: opened.append(a) or real(*a, **kw))
        record = _lease_record(work)
        assert [timer() for _ in range(5)] == [{'ws-a': 'complete'}] * 5
        assert _lease_record(work) == record
        assert len(opened) <= 1


def _marked_file(work):
    work.write('docs/new.md', _NOTE)
    assert work.sweep(_T0).due == {'docs/new.md': 'new'}


def _requested_comparison(work):
    work.write('docs/new.md', _NOTE)
    with work.connect() as conn:
        sweep.owe_sweep(conn, 'ws-a', 'events lost', _T0)


def _owed_policy(work):
    work.write('docs/new.md', _NOTE)
    with work.connect() as conn:
        row = file_ledger.read_workspace(conn, 'ws-a')
        file_ledger.write_workspace(conn, replace(row, policy_owed=row.policy_sha256))
        conn.commit()


def _edited_settings(work):
    work.write('more/new.md', _NOTE)
    work.declare(_DECLARED.format(name='docs') + _DECLARED.format(name='more'))


@pytest.mark.parametrize(('arrive', 'key'), [
    (_marked_file, 'docs/new.md'), (_requested_comparison, 'docs/new.md'), (_owed_policy, 'docs/new.md'),
    (_edited_settings, 'more/new.md'),
])
def test_work_that_arrives_without_an_event_is_done_on_the_next_tick(work, arrive, key):
    """Another process can owe it, such as a `daecore sync` stopped before it read what it marked."""
    with _settled(work) as (_serving, timer):
        arrive(work)
        assert timer() == {'ws-a': 'complete'}
        assert _indexed(work, key)


def test_a_retry_runs_when_its_time_comes(work, monkeypatch):
    monkeypatch.setattr(file_turns, 'utc_now', lambda: _T0)
    with _settled(work) as (_serving, timer):
        _marked_file(work)
        with _locked('new.md'):
            timer()
        again = datetime.fromisoformat(work.row('docs/new.md').next_attempt_at)
        assert again > _T0
        record = _lease_record(work)
        assert timer() == {'ws-a': 'waiting'}
        assert timer() == {'ws-a': 'waiting'}
        assert _lease_record(work) == record
        monkeypatch.setattr(file_turns, 'utc_now', lambda: again)
        assert timer() == {'ws-a': 'complete'}
        assert _indexed(work, 'docs/new.md')


def test_a_removal_held_for_the_operator_leaves_the_ticks_quiet(work):
    """A hold can last for days, so it must not bring back the full pass."""
    for number in range(12):
        work.write(f'docs/{number}.md', _NOTE)
    with _settled(work) as (_serving, timer):
        for path in (work.root / 'docs').iterdir():
            path.unlink()
        assert work.sweep(_T0).held
        timer()
        record = _lease_record(work)
        assert [timer() for _ in range(3)] == [{'ws-a': 'waiting'}] * 3
        assert _lease_record(work) == record and work.row('docs/0.md').pending == 'held'


def test_a_due_comparison_still_finds_a_file_nothing_reported(work, monkeypatch):
    with _settled(work) as (_serving, timer):
        work.write('docs/new.md', _NOTE)
        assert timer() == {'ws-a': 'complete'}
        assert work.row('docs/new.md') is None
    monkeypatch.setattr(sweep, 'next_sweep_after', lambda _elapsed: timedelta(0))
    (work.root / 'docs/new.md').unlink()
    with _settled(work) as (_serving, timer):
        work.write('docs/new.md', _NOTE)
        assert timer() == {'ws-a': 'complete'}
        assert _indexed(work, 'docs/new.md')


def test_a_disabled_workspace_is_not_reported_settled(work):
    with _settled(work) as (_serving, timer):
        registry = load_registry()
        save_registry(replace(registry, workspaces=tuple(replace(entry, disabled=True) for entry in registry.workspaces)))
        assert timer() == {'ws-a': 'deferred'}
        old = _publish_next_generation(work)
        assert timer() == {'ws-a': 'deferred'}
        old.unlink()  # Windows refuses while any connection holds it.


def _publish_next_generation(work):
    base = work.config.index_path
    serving = resolve_index_path(base)
    with lease.generation_lease(base):
        target = candidates.begin_generation(base)
        index_copy.copy_index(serving, target)
        publication.commit_generation(base, target)
    return serving


def test_a_published_generation_is_compared_at_once_and_the_old_one_let_go(work):
    with _settled(work) as (_serving, timer):
        assert timer() == {'ws-a': 'complete'}
        old = _publish_next_generation(work)
        work.write('docs/new.md', _NOTE)
        assert timer() == {'ws-a': 'complete'}
        assert _indexed(work, 'docs/new.md')
        old.unlink()  # Windows refuses while any connection holds it.


@pytest.mark.parametrize('stop', ['pause', 'close'])
def test_a_stopped_timer_lets_the_index_go(work, stop):
    with _settled(work) as (serving, timer):
        assert timer() == {'ws-a': 'complete'}
        if stop == 'pause':
            # Nothing watches this service, so its tick runs no pass.
            serving.watchers.reconcile_corpus()
        else:
            serving.close()
        resolve_index_path(work.config.index_path).unlink()


def test_an_unusable_index_is_reported_without_repeating_its_warning(work, capsys):
    with _settled(work) as (serving, timer):
        _marked_file(work)
        token = pointer.generation_token(work.config.index_path)
        serving.readiness.record_index_fault(token, 'fault in the served generation')
        record = _lease_record(work)
        capsys.readouterr()
        assert [timer() for _ in range(3)] == [{'ws-a': 'index-fault'}] * 3
        assert _lease_record(work) == record and 'withheld' not in capsys.readouterr().err
        _publish_next_generation(work)  # A replaced index ends the fault.
        assert timer() == {'ws-a': 'complete'}
        assert _indexed(work, 'docs/new.md')


def test_an_unreadable_index_goes_to_the_full_pass(work):
    with _settled(work) as (_serving, timer):
        with closing(connections.open_db(work.config.index_path)) as conn:
            conn.execute('ALTER TABLE ledger_workspaces RENAME TO elsewhere')
            conn.commit()
        assert timer() == {'ws-a': 'failed'}


def test_the_hourly_scan_clears_its_write_log_beside_the_kept_reader(work):
    from daecore.daemon_process.project_scans import observe_names

    with _settled(work) as (serving, timer):
        assert timer() == {'ws-a': 'complete'}
        assert observe_names(serving.config(), boot_id='log', file_turns=serving.file_turns)
        log = resolve_index_path(work.config.index_path)
        assert log.with_name(log.name + '-wal').stat().st_size == 0
        assert timer() == {'ws-a': 'complete'}


def test_missing_settings_keep_their_own_explanation(work):
    from daecore.config import AuthorityMissingError, authority_config_path

    with _settled(work) as (serving, timer):
        authority_config_path().unlink()
        assert timer() == {'ws-a': 'failed'}
        with pytest.raises(AuthorityMissingError):
            serving.file_turns.check_workspace(work.config, trigger='sync')
