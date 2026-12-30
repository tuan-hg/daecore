from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from daecore.daemon.uninstall_barrier import (
    UninstallState,
    clear_completed_uninstall,
    completed_uninstall_allows_install_start,
    inspect_uninstall_transaction,
)
from daecore.daemon.uninstall_transaction import (
    UninstallTransactionError,
    begin_uninstall_transaction,
    commit_uninstall_transaction,
    complete_uninstall_transaction,
    fail_uninstall_transaction,
    mark_uninstall_step,
    read_uninstall_transaction,
    undo_uninstall_transaction,
    uninstall_journal_path,
)
from daecore.setup.uninstall import resolve_uninstall_plan
from daecore.setup.uninstall_intent import build_uninstall_intent
from daecore.setup.uninstall_types import UninstallItem
from tests._helpers.processes import kill_process_tree
from tests.relay._spawn import capture_spawn_commands


def _resolved_markdown_item(path: Path) -> UninstallItem:
    path.write_text(
        '# User content\n\n'
        '<!-- daecore-setup:begin section=daecore-continuity -->\n'
        'managed content\n'
        '<!-- daecore-setup:end section=daecore-continuity -->\n'
        'secret = "must-not-enter-journal"\n',
        encoding='utf-8',
    )
    return resolve_uninstall_plan([
        UninstallItem(
            target_path=path,
            kind='markdown-remove-section',
            md_section='daecore-continuity',
            rationale='test managed section',
        ),
    ])[0]


def _intent(
    tmp_path: Path,
    *,
    purge: bool = False,
    items: list[UninstallItem] | None = None,
) -> dict:
    if items is None:
        items = [_resolved_markdown_item(tmp_path / 'AGENTS.md')]
    system_home = (tmp_path / 'system-home').resolve(strict=False)
    return build_uninstall_intent(
        items=items,
        purge=purge,
        system_home=system_home,
        home_id='a' * 32,
        manifest_version='1.0.0',
        manifest_created_at='2026-07-13T00:00:00+00:00',
        record_count=0,
        key_deletion=(
            {'home_id': 'a' * 32, 'targets': []} if purge else None
        ),
        bundle_proof=None if purge else {
            'home': str(system_home),
            'home_id': 'a' * 32,
            'provider': None,
            'stores': [],
            'erasure_present': False,
            'erasure_marker_count': 0,
            'record_count': 0,
        },
    )


def test_journal_persists_hashes_and_intent_but_no_host_payload_or_secrets(
    tmp_path: Path,
) -> None:
    transaction = begin_uninstall_transaction(_intent(tmp_path))

    raw = uninstall_journal_path().read_text(encoding='utf-8')
    payload = json.loads(raw)
    host = payload['intent']['host_items'][0]

    assert payload['phase'] == 'prepared'
    assert payload['plan_hash']
    assert host['preimage_hash']
    assert host['postimage_hash']
    assert host['reviewed_entry']
    assert 'payload' not in host
    assert 'managed content' not in raw
    assert 'must-not-enter-journal' not in raw
    assert transaction.transaction_id == payload['transaction_id']


def test_incomplete_current_intent_refuses_before_journal_publication(
    tmp_path: Path,
) -> None:
    """A malformed current plan must not become a system-wide admission barrier."""
    from daecore.daemon.uninstall_transaction import TransactionIntegrityError

    intent = build_uninstall_intent(
        items=[],
        purge=False,
        system_home=tmp_path / 'system-home',
        home_id=None,
        manifest_version='1.0.0',
        manifest_created_at='2026-07-13T00:00:00+00:00',
        record_count=0,
        bundle_proof=None,
    )

    with pytest.raises(TransactionIntegrityError, match='bundle-adoption proof'):
        begin_uninstall_transaction(intent)

    assert not uninstall_journal_path().exists()


def _stopped(purge: bool, *steps: str):
    def stage(tmp_path: Path):
        record = commit_uninstall_transaction(begin_uninstall_transaction(_intent(tmp_path, purge=purge)))
        for step in steps:
            record = mark_uninstall_step(record.transaction_id, step)
        return record
    return stage


def _ended(end, purge: bool = False, *steps: str):
    return lambda tmp_path: end(_stopped(purge, *steps)(tmp_path).transaction_id)


@pytest.mark.parametrize(('stage', 'status', 'disposition'), [
    (lambda _tmp_path: None, 'none', None),
    # A process that died before the commit removed nothing.
    (lambda tmp_path: begin_uninstall_transaction(_intent(tmp_path)), 'none', None),
    (_ended(undo_uninstall_transaction), 'none', None),
    (_stopped(False), 'pending', 'recovery_required'),
    (_stopped(True, 'daemon-stopped'), 'pending', 'recovery_required'),
    (_ended(lambda record_id: fail_uninstall_transaction(record_id, reason='the disk is full')),
     'pending', 'recovery_required'),
    (_ended(complete_uninstall_transaction, False, 'daemon-stopped'), 'uninstalled', 'uninstalled'),
    (_ended(complete_uninstall_transaction, True, 'daemon-stopped'), 'uninstalled', 'purged'),
], ids=['none', 'prepared', 'undone', 'committed', 'applying', 'failed', 'uninstalled', 'purged'])
def test_what_each_state_of_the_record_allows(tmp_path: Path, stage, status, disposition) -> None:
    stage(tmp_path)
    before = uninstall_journal_path().read_bytes() if uninstall_journal_path().exists() else None

    barrier = inspect_uninstall_transaction()

    assert (barrier.status, barrier.disposition) == (status, disposition)
    assert barrier.spawn_allowed is (status == 'none') and barrier.unfinished is (status == 'pending')
    assert (uninstall_journal_path().read_bytes() if uninstall_journal_path().exists() else None) == before


def test_a_finished_uninstall_cannot_be_reopened(tmp_path: Path) -> None:
    finished = _ended(complete_uninstall_transaction)(tmp_path)

    for change in (lambda: fail_uninstall_transaction(finished.transaction_id, reason='a late failure report'),
                   lambda: mark_uninstall_step(finished.transaction_id, 'a-late-step'),
                   lambda: undo_uninstall_transaction(finished.transaction_id)):
        with pytest.raises(UninstallTransactionError, match='finished'):
            change()
    assert read_uninstall_transaction() == finished


def test_an_uninstall_that_finished_a_step_cannot_be_undone(tmp_path: Path) -> None:
    record = _stopped(False, 'daemon-stopped')(tmp_path)

    with pytest.raises(UninstallTransactionError, match='cannot be undone'):
        undo_uninstall_transaction(record.transaction_id)

    assert read_uninstall_transaction() == record


@pytest.mark.parametrize('steps', [(), ('daemon-stopped', 'host-unwired')])
def test_a_killed_process_leaves_the_steps_it_finished(tmp_path: Path, steps: tuple[str, ...]) -> None:
    env = {**os.environ, 'PYTHONPATH': str(Path(__file__).resolve().parents[2] / 'src')}
    script = f'''\
import sys
from daecore.daemon.uninstall_transaction import (
    begin_uninstall_transaction,
    commit_uninstall_transaction,
    mark_uninstall_step,
)
transaction = commit_uninstall_transaction(begin_uninstall_transaction({_intent(tmp_path)!r}))
for step in {steps!r}:
    mark_uninstall_step(transaction.transaction_id, step)
print("READY", flush=True)
sys.stdin.read()
'''
    proc = subprocess.Popen([sys.executable, '-c', script], cwd=tmp_path, env=env, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == 'READY'
    finally:
        kill_process_tree(proc)

    record = read_uninstall_transaction()
    assert record is not None and record.unfinished and record.completed_steps == steps
    assert inspect_uninstall_transaction().status is UninstallState.PENDING


def test_a_journal_intent_with_an_unknown_field_is_refused(tmp_path: Path) -> None:
    transaction = begin_uninstall_transaction(_intent(tmp_path))
    commit_uninstall_transaction(transaction)
    path = uninstall_journal_path()
    payload = json.loads(path.read_text(encoding='utf-8'))
    payload['intent']['scope'] = 'user'
    payload['plan_hash'] = hashlib.sha256(
        json.dumps(
            payload['intent'],
            sort_keys=True,
            separators=(',', ':'),
            ensure_ascii=False,
        ).encode('utf-8')
    ).hexdigest()
    path.write_text(json.dumps(payload), encoding='utf-8')

    result = inspect_uninstall_transaction()

    assert result.status is UninstallState.FAILED
    assert result.spawn_allowed is False
    assert 'intent fields do not match the supported schema' in result.reason


def test_plan_hash_tampering_fails_closed(
    tmp_path: Path,
) -> None:
    transaction = begin_uninstall_transaction(_intent(tmp_path))
    commit_uninstall_transaction(transaction)
    path = uninstall_journal_path()
    payload = json.loads(path.read_text(encoding='utf-8'))
    payload['intent']['purge'] = True
    path.write_text(json.dumps(payload), encoding='utf-8')

    result = inspect_uninstall_transaction()

    assert result.status is UninstallState.FAILED
    assert result.spawn_allowed is False
    assert 'plan hash' in result.reason


def _rewrite_journal_without_store_targets() -> None:
    path = uninstall_journal_path()
    payload = json.loads(path.read_text(encoding='utf-8'))
    payload['intent'].pop('store_targets')
    canonical = json.dumps(
        payload['intent'], sort_keys=True, separators=(',', ':'), ensure_ascii=False,
    ).encode('utf-8')
    payload['plan_hash'] = hashlib.sha256(canonical).hexdigest()
    path.write_text(json.dumps(payload), encoding='utf-8')


def test_current_journal_requires_frozen_store_targets(tmp_path: Path, monkeypatch, capsys) -> None:
    transaction = begin_uninstall_transaction(_intent(tmp_path))
    commit_uninstall_transaction(transaction)
    _rewrite_journal_without_store_targets()

    result = inspect_uninstall_transaction()

    assert result.status is UninstallState.FAILED
    assert result.spawn_allowed is False
    assert 'intent fields do not match the supported schema' in result.reason
    assert capture_spawn_commands() == []
    assert 'intent fields do not match the supported schema' in capsys.readouterr().err


def test_full_terminal_disposition_mismatch_fails_closed(
    tmp_path: Path,
) -> None:
    transaction = begin_uninstall_transaction(_intent(tmp_path))
    commit_uninstall_transaction(transaction)
    complete_uninstall_transaction(transaction.transaction_id)
    path = uninstall_journal_path()
    payload = json.loads(path.read_text(encoding='utf-8'))
    # The intent hash still matches. Phase/disposition consistency is a
    # separate integrity invariant: an unknown terminal cannot reopen startup.
    payload['disposition'] = 'unknown-terminal'
    path.write_text(json.dumps(payload), encoding='utf-8')

    result = inspect_uninstall_transaction()

    assert result.status is UninstallState.FAILED
    assert result.spawn_allowed is False
    assert 'disposition' in result.reason


def test_purge_allows_reinstall_after_resetting_the_home_location(tmp_path):
    transaction = begin_uninstall_transaction(_intent(tmp_path, purge=True))
    commit_uninstall_transaction(transaction)
    complete_uninstall_transaction(transaction.transaction_id)
    fresh_home = tmp_path / 'default-home'
    fresh_home.mkdir()
    assert completed_uninstall_allows_install_start(transaction.transaction_id, require_home=fresh_home)
    assert clear_completed_uninstall(transaction_id=transaction.transaction_id, require_home=fresh_home)


def test_completed_uninstall_can_only_be_cleared_after_install_rebuilds_home(
    tmp_path: Path,
) -> None:
    transaction = begin_uninstall_transaction(_intent(tmp_path))
    commit_uninstall_transaction(transaction)
    complete_uninstall_transaction(transaction.transaction_id)

    assert clear_completed_uninstall(
        transaction_id=transaction.transaction_id,
        require_home=tmp_path / 'system-home',
    ) is False
    (tmp_path / 'system-home').mkdir()
    unrelated = tmp_path / 'another-home'
    unrelated.mkdir()
    assert not completed_uninstall_allows_install_start(transaction.transaction_id, require_home=unrelated)
    assert not clear_completed_uninstall(transaction_id=transaction.transaction_id, require_home=unrelated)
    assert completed_uninstall_allows_install_start(
        transaction.transaction_id,
        require_home=tmp_path / 'system-home',
    ) is True
    assert completed_uninstall_allows_install_start(
        'different-approved-install',
        require_home=tmp_path / 'system-home',
    ) is False
    assert clear_completed_uninstall(
        transaction_id='different-approved-install',
        require_home=tmp_path / 'system-home',
    ) is False
    assert clear_completed_uninstall(
        transaction_id=transaction.transaction_id,
        require_home=tmp_path / 'system-home',
    ) is True
    assert not uninstall_journal_path().exists()


@pytest.fixture(autouse=True)
def _assert_external_journal() -> None:
    path = uninstall_journal_path()
    value = os.environ.get('DAECORE_HOME')
    if value:
        assert not path.is_relative_to(Path(value).resolve(strict=False))
