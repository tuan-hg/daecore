"""New rules withdraw the files they leave out a few at a time: edits go between, and what is done stays done."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import replace
from threading import Event, get_ident
from types import SimpleNamespace

import pytest

from daecore.eligibility import survey_walk
from daecore.retrieval import file_ingest, sweep
from daecore.retrieval.file_turns import Walked
from daecore.server.lifecycle import ServingContext
from daecore.storage.index import file_ledger
from tests.indexing.test_sweep import _DISCOVERY, _NOTE, _T0, _Workspace

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority', 'isolated_daecore_home', 'model_free_release')

_LEFT_OUT = [f'notes/{number}.md' for number in range(5)]


@pytest.fixture
def workspace(tmp_path) -> _Workspace:
    """Files an ignore rule now leaves out, beside one that stays."""
    workspace = _Workspace(tmp_path, {key: _NOTE + key.encode() for key in (*_LEFT_OUT, 'docs/a.md')}, stanza=_DISCOVERY)
    assert workspace.apply_policy(_T0).applied
    workspace.declare(_DISCOVERY + '[workspace."ws-a".ignore]\npatterns = ["notes/"]\n')
    return workspace


@pytest.fixture
def one_at_a_time(monkeypatch):
    monkeypatch.setattr(sweep, '_WITHDRAWAL_SECONDS', 0)


@pytest.fixture
def withdrawals(monkeypatch) -> list[str]:
    """Each file withdrawn, in order."""
    done, withdraw = [], file_ingest.withdraw_file

    def noted(conn, workspace_id, key):
        withdraw(conn, workspace_id, key)
        done.append(key)

    monkeypatch.setattr(file_ingest, 'withdraw_file', noted)
    return done


def _held(workspace: _Workspace) -> set[str]:
    """The files with a row, each of which must still have its passages, and no other file may have any."""
    with workspace.connect() as conn:
        rows = set(file_ledger.read_files(conn, 'ws-a'))
        assert {path for path, in conn.execute('SELECT DISTINCT source_path FROM chunks WHERE memory_id IS NULL')} == rows
    return rows


def _applied(workspace: _Workspace) -> bool:
    return workspace.workspace().has_applied(workspace.policy().policy_hash)


@pytest.mark.usefixtures('one_at_a_time')
@pytest.mark.parametrize('edited', ['docs/a.md', _LEFT_OUT[-1]], ids=['a-file-that-stays', 'a-file-that-leaves'])
def test_a_waiting_edit_goes_between_two_withdrawals_and_the_pass_goes_on(workspace, withdrawals, monkeypatch, edited):
    workspace.write('docs/new.md', _NOTE)
    walker, asked, looks, comparisons, rows_read = get_ident(), Event(), [], [], []
    writer, commit, survey = ServingContext.index_updates, sweep.commit, survey_walk.survey_workspace

    @contextmanager
    def observed(serving):
        if get_ident() != walker:
            asked.set()
        with writer(serving):
            yield

    def first_lets_an_edit_wait(conn, write):
        if get_ident() == walker and not asked.is_set():
            edits.append(workers.submit(copy_context().run, edit))
            assert asked.wait(20)
        commit(conn, write)

    def edit():
        serving.file_turns.mark_edit(workspace.config, edited)
        withdrawals.append('edit')

    edits, compare, read = [], sweep.compare, file_ledger.read_file
    monkeypatch.setattr(sweep, 'compare', lambda *args, **options: comparisons.append(1) or compare(*args, **options))
    monkeypatch.setattr(file_ledger, 'read_file', lambda conn, scope, key, **options: (
        get_ident() == walker and rows_read.append(key)) or read(conn, scope, key, **options))
    monkeypatch.setattr(ServingContext, 'index_updates', observed)
    monkeypatch.setattr(sweep, 'commit', first_lets_an_edit_wait)
    monkeypatch.setattr(survey_walk, 'survey_workspace', lambda *args, **options: looks.append(1) or survey(*args, **options))
    with ThreadPoolExecutor(1) as workers, ServingContext(workspace.config) as serving:
        assert serving.file_turns.check_workspace(workspace.config, trigger='timer').end == 'complete'
        edits[0].result(timeout=20)

    assert withdrawals == [_LEFT_OUT[0], 'edit', *_LEFT_OUT[1:]]
    # One look served the whole pass, and one comparison unless the edit changed a row it was about to withdraw.
    assert (len(looks), len(comparisons)) == (1, 2 if edited in _LEFT_OUT else 1)
    # The row it adds was read for each comparison and checked once more with the last step, not with every one.
    assert rows_read.count('docs/new.md') == len(comparisons) + 1
    assert workspace.row('docs/new.md').pending == 'read' and _applied(workspace)


@pytest.mark.usefixtures('one_at_a_time')
def test_rules_taken_back_between_two_withdrawals_keep_the_files_that_are_left(workspace, withdrawals, monkeypatch):
    commit = sweep.commit

    def taken_back_after_the_first(conn, write):
        commit(conn, write)
        if len(withdrawals) == 1:
            workspace.declare(_DISCOVERY)

    monkeypatch.setattr(sweep, 'commit', taken_back_after_the_first)
    with ServingContext(workspace.config) as serving:
        assert serving.file_turns.check_workspace(workspace.config, trigger='timer').kind is Walked.RULES_CHANGED
        assert (_held(workspace), withdrawals) == ({*_LEFT_OUT[1:], 'docs/a.md'}, _LEFT_OUT[:1])
        assert serving.file_turns.check_workspace(workspace.config, trigger='timer').kind is Walked.COMPLETE
    assert workspace.row(_LEFT_OUT[0]).pending == 'read' and _applied(workspace)


@pytest.mark.usefixtures('one_at_a_time')
def test_a_pass_that_stops_keeps_what_it_withdrew_and_the_next_does_the_rest(workspace, withdrawals, monkeypatch):
    withdraw = file_ingest.withdraw_file

    def stopped(conn, workspace_id, key):
        if key == _LEFT_OUT[2]:
            raise InterruptedError('the service stops')
        withdraw(conn, workspace_id, key)

    with monkeypatch.context() as patch, pytest.raises(InterruptedError):
        patch.setattr(file_ingest, 'withdraw_file', stopped)
        workspace.apply_policy(_T0)
    assert (_held(workspace), _applied(workspace)) == ({*_LEFT_OUT[2:], 'docs/a.md'}, False)

    assert workspace.apply_policy(_T0).withdrawn == tuple(_LEFT_OUT[2:])

    assert withdrawals == _LEFT_OUT
    assert (_held(workspace), _applied(workspace)) == ({'docs/a.md'}, True)


def test_one_transaction_withdraws_files_for_a_moment(workspace, withdrawals, monkeypatch):
    commit, transactions = sweep.commit, []

    def counted(conn, write):
        before = len(withdrawals)
        commit(conn, write)
        transactions.append(len(withdrawals) - before)

    monkeypatch.setattr(sweep, 'commit', counted)
    # Each withdrawal takes six tenths of the time one transaction has.
    monkeypatch.setattr(sweep, 'time', SimpleNamespace(monotonic=lambda: len(withdrawals) * .6 * sweep._WITHDRAWAL_SECONDS))

    result = workspace.apply_policy(_T0)

    assert (result.withdrawn, result.sweep.due) == (tuple(_LEFT_OUT), {})
    # The last transaction records the rules, and withdraws nothing.
    assert transactions == [2, 2, 1, 0]


@pytest.mark.usefixtures('one_at_a_time')
def test_a_pass_another_overtakes_withdraws_nothing_more(workspace, withdrawals, monkeypatch):
    commit = sweep.commit

    def overtaken_after_the_first(conn, write):
        commit(conn, write)
        if len(withdrawals) == 1:
            with workspace.connect() as other:
                record = file_ledger.read_workspace(other, 'ws-a')
                file_ledger.write_workspace(other, replace(record, membership_epoch=record.membership_epoch + 1))
                other.commit()

    monkeypatch.setattr(sweep, 'commit', overtaken_after_the_first)
    result = workspace.apply_policy(_T0)

    assert (result.applied, result.sweep.discarded, withdrawals) == (False, sweep.OVERTAKEN, _LEFT_OUT[:1])
    assert not _applied(workspace)
