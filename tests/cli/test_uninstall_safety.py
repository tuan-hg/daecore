"""What an uninstall must never do: lose memory that should stay, or strand memory without its key.

Each test makes one step report or meet trouble and checks what the steps after it left alone.
"""
from __future__ import annotations

import os
import shutil
from types import SimpleNamespace

import pytest

from daecore.setup import uninstall_home, uninstall_manifest
from daecore.setup.uninstall_types import UninstallItem, UninstallReport
from tests.cli.test_uninstall_bundle import (
    _make_home,
    _stub_key_deletion,
    _stub_stopped_daemon,
    _uninstall_args,
)
from tests.term.shape import closing_verdicts


def _report(home, status: str, kind: str = 'remove-path') -> UninstallReport:
    return UninstallReport(UninstallItem(target_path=home / 'held-open', kind=kind), status, 'a program holds it')


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """A home with one memory store, and what became of its keys and its service."""
    from daecore.cli.commands import uninstall as uninstall_command
    from daecore.daemon import activation

    home = _make_home(tmp_path)
    _stub_stopped_daemon(monkeypatch, home)
    deletions, stops = {'n': 0}, []
    _stub_key_deletion(monkeypatch, {'os-keychain:daecore.main': 'removed'}, calls=deletions)
    monkeypatch.setattr('daecore.security.key_material.credential_backend_available', lambda: True)
    monkeypatch.setattr(activation, 'request_daemon_stop', lambda: stops.append(True) or True)

    def run(*, purge=False):
        return uninstall_command.cmd_uninstall(_uninstall_args(purge=purge, yes=True, tmp=tmp_path))

    return SimpleNamespace(home=home, store=home / 'projects' / 'default' / 'store.enc', run=run,
                           keys_deleted=lambda: deletions['n'] > 0, stops=stops)


# --- the key is the last thing to go ---------------------------------------------------------


@pytest.mark.parametrize('status', ['error', 'skip'])
def test_a_purge_keeps_memory_and_keys_while_anything_else_stays(setup, monkeypatch, status):
    monkeypatch.setattr(uninstall_home, 'reduce_home_to_bundle', lambda home, **_options: [_report(home, status)])

    assert setup.run(purge=True) == 1

    assert setup.store.exists() and not setup.keys_deleted()


@pytest.mark.parametrize('report', [('error', 'remove-path'), ('warn', 'purge-store-residue')],
                         ids=['error', 'store-behind-a-link'])
def test_a_purge_keeps_the_keys_of_memory_it_could_not_delete(setup, monkeypatch, report):
    """The report alone is enough: here every store the plan named is gone, and another one is not."""
    def leaves_another(home, **_options):
        shutil.rmtree(setup.store.parent)
        return [_report(home, *report)]

    monkeypatch.setattr(uninstall_home, 'remove_bundle_payload', leaves_another)

    assert setup.run(purge=True) == 1

    assert not setup.keys_deleted()


def test_a_purge_looks_for_the_memory_itself_before_it_deletes_the_keys(setup, monkeypatch, capsys):
    """A removal that reports success is no proof: a file still on disk needs its key."""
    monkeypatch.setattr(uninstall_home, 'remove_bundle_payload', lambda home, **_options: [_report(home, 'removed')])

    assert setup.run(purge=True) == 1

    assert not setup.keys_deleted()
    assert f'still present: {setup.store.parent}' in capsys.readouterr().err


# --- a folder that is not Daecore's, and files that stay --------------------------------------


@pytest.mark.parametrize('purge', [False, True], ids=['keep', 'purge'])
def test_a_folder_that_was_refused_is_left_exactly_as_it_was(setup, monkeypatch, purge):
    monkeypatch.setattr(uninstall_home, 'reduce_home_to_bundle',
                        lambda home, **_options: [_report(home, 'skip', 'refuse-home-reduction')])
    before = sorted(path.relative_to(setup.home) for path in setup.home.rglob('*'))

    setup.run(purge=purge)

    assert sorted(path.relative_to(setup.home) for path in setup.home.rglob('*')) == before
    assert uninstall_manifest.read_orphaned_manifest(setup.home) is None and not setup.keys_deleted()


def test_a_file_that_stays_fails_the_uninstall(setup, monkeypatch, capsys):
    monkeypatch.setattr(uninstall_home, 'reduce_home_to_bundle', lambda home, **_options: [_report(home, 'error')])

    assert setup.run() == 1

    out = capsys.readouterr().out
    assert closing_verdicts(out)[0].startswith('Uninstall did not finish') and 'held-open' in out


# --- what was approved is checked again --------------------------------------------------------


@pytest.mark.parametrize(('check', 'verdict'), [
    (2, 'Uninstall did not finish — Nothing was removed'),
    (3, 'Uninstall did not finish — Uninstall did not reach final verification'),
], ids=['after-the-answer', 'under-the-locks'])
def test_an_agent_file_changed_after_the_review_stops_everything(setup, monkeypatch, capsys, check, verdict):
    """Each later check of the same files stops the uninstall by itself, before a journal or a stop."""
    from daecore.daemon.uninstall_transaction import read_uninstall_transaction
    from daecore.setup import uninstall

    calls = []

    def changes_later(_items):
        calls.append(True)
        return [_report(setup.home, 'error')] if len(calls) == check else []

    monkeypatch.setattr(uninstall, 'validate_uninstall_plan', changes_later)

    assert setup.run() == 1

    shown = capsys.readouterr()
    assert closing_verdicts(shown.out) == [verdict]
    assert 'Approved uninstall plan is stale' in shown.err
    assert read_uninstall_transaction() is None and setup.stops == []
    assert (setup.home / 'index.db.gen-0001').exists()


def test_keys_changed_after_the_review_stop_a_purge(setup, monkeypatch, capsys):
    from daecore.daemon.uninstall_transaction import read_uninstall_transaction
    from daecore.security import key_material

    monkeypatch.setattr(key_material, 'revalidate_key_deletion_plan', lambda _plan, **_options: 'another key is there')

    assert setup.run(purge=True) == 1

    assert 'Approved key plan is stale — another key is there; nothing was removed' in capsys.readouterr().err
    assert read_uninstall_transaction() is None and setup.stops == []
    assert setup.store.exists() and not setup.keys_deleted()


# --- finishing an uninstall that stopped -------------------------------------------------------


@pytest.fixture
def stopped(setup, monkeypatch):
    """The same home, after a committed uninstall whose process died before it removed anything."""
    from daecore.setup import uninstall_execution

    apply, attempts = uninstall_execution.execute_uninstall, []

    def dies_once(plan, **options):
        attempts.append(plan)
        if len(attempts) == 1:
            raise RuntimeError('simulated process death after commit')
        return apply(plan, **options)

    monkeypatch.setattr(uninstall_execution, 'execute_uninstall', dies_once)
    assert setup.run() == 1
    return setup


def test_a_retry_never_removes_a_home_whose_memory_was_replaced(stopped, capsys):
    replacement = stopped.store.with_name('another-store')
    replacement.write_bytes(b'ENC')
    os.replace(replacement, stopped.store)
    capsys.readouterr()

    assert stopped.run() == 1

    assert 'the preserved memory bundle diverged from the committed proof' in capsys.readouterr().err
    assert (stopped.home / 'index.db.gen-0001').exists() and stopped.stops == []


def test_a_retry_is_not_finished_until_its_result_is_checked(stopped, monkeypatch):
    from daecore.daemon import uninstall_barrier, uninstall_transaction
    from daecore.setup import uninstall_intent

    monkeypatch.setattr(uninstall_intent, 'verify_host_postimages', lambda _intent: (False, 'an entry came back'))

    recovered = uninstall_barrier.recover_uninstall_transaction()

    assert recovered.status is uninstall_barrier.RecoveryStatus.FAILED
    assert 'an entry came back' in recovered.reason
    assert uninstall_transaction.read_uninstall_transaction().phase == 'recovery_failed'
