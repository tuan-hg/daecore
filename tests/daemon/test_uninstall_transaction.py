from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from daecore.daemon.uninstall_transaction import (
    RecoveryStatus,
    begin_uninstall_transaction,
    build_uninstall_intent,
    clear_completed_uninstall,
    commit_uninstall_transaction,
    complete_uninstall_transaction,
    completed_uninstall_allows_install_start,
    read_uninstall_transaction,
    reconstruct_host_plan,
    recover_uninstall_transaction,
    uninstall_journal_path,
)
from daecore.setup.uninstall import UninstallItem, resolve_uninstall_plan
from tests._helpers.processes import kill_process_tree


def _resolved_markdown_item(path: Path) -> UninstallItem:
    path.write_text(
        '# User content\n\n'
        '<!-- daecore-setup:begin section=daecore-memory-layer -->\n'
        'managed content\n'
        '<!-- daecore-setup:end section=daecore-memory-layer -->\n'
        'secret = "must-not-enter-journal"\n',
        encoding='utf-8',
    )
    return resolve_uninstall_plan([
        UninstallItem(
            target_path=path,
            kind='markdown-remove-section',
            md_section='daecore-memory-layer',
            rationale='test managed section',
        ),
    ])[0]


def _intent(
    tmp_path: Path,
    *,
    scope: str = 'all',
    purge: bool = False,
) -> dict:
    item = _resolved_markdown_item(tmp_path / 'AGENTS.md')
    return build_uninstall_intent(
        items=[item],
        scope=scope,
        purge=purge,
        system_home=tmp_path / 'system-home',
        store_home=tmp_path / 'system-home',
        store_relocated=False,
        home_id='a' * 32,
        manifest_version='1.0.0',
        manifest_created_at='2026-07-13T00:00:00+00:00',
        record_count=7,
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
    assert 'payload' not in host
    assert 'must-not-enter-journal' not in raw
    assert transaction.transaction_id == payload['transaction_id']


def test_prepared_transaction_rolls_back_without_running_executor(
    tmp_path: Path,
) -> None:
    begin_uninstall_transaction(_intent(tmp_path))

    result = recover_uninstall_transaction(
        executor=lambda *_args, **_kwargs: pytest.fail(
            'prepared staging has no mutations to roll forward',
        ),
    )

    assert result.status is RecoveryStatus.ROLLED_BACK
    assert result.spawn_allowed is True
    assert result.applied is True
    record = read_uninstall_transaction()
    assert record is not None
    assert record.phase == 'complete'
    assert record.disposition == 'rolled_back'


def test_committed_full_transaction_rolls_forward_once_and_tombstones_uninstalled(
    tmp_path: Path,
) -> None:
    transaction = begin_uninstall_transaction(_intent(tmp_path))
    commit_uninstall_transaction(transaction)
    calls: list[str] = []

    def executor(record, checkpoint):
        calls.append(record.transaction_id)
        checkpoint('host-unwired')
        return 0, 'verified'

    result = recover_uninstall_transaction(executor=executor)

    assert result.status is RecoveryStatus.UNINSTALLED
    assert result.spawn_allowed is False
    assert calls == [transaction.transaction_id]
    record = read_uninstall_transaction()
    assert record is not None
    assert record.phase == 'complete'
    assert record.disposition == 'uninstalled'
    assert record.completed_steps == ('host-unwired',)

    again = recover_uninstall_transaction(executor=executor)
    assert again.status is RecoveryStatus.UNINSTALLED
    assert again.spawn_allowed is False
    assert calls == [transaction.transaction_id]


def test_committed_scoped_transaction_recovers_without_fencing_daemon(
    tmp_path: Path,
) -> None:
    from daecore.daemon.lifecycle_gate import (
        LifecycleMode,
        acquire_host_config_lease,
        acquire_lifecycle_lease,
    )

    transaction = begin_uninstall_transaction(_intent(tmp_path, scope='project'))
    commit_uninstall_transaction(transaction)

    observed: dict[str, bool] = {}

    def recover_scoped(_record, _checkpoint):
        competing_writer = acquire_host_config_lease(operation='setup')
        observed['writer_excluded'] = competing_writer.lease is None
        startup = acquire_lifecycle_lease(LifecycleMode.STARTUP, operation='serve')
        observed['daemon_available'] = startup.lease is not None
        if startup.lease is not None:
            startup.lease.release()
        return 0, 'host wiring converged'

    result = recover_uninstall_transaction(
        executor=recover_scoped,
    )

    assert result.status is RecoveryStatus.RECOVERED
    assert result.spawn_allowed is True
    assert result.applied is True
    assert observed == {'writer_excluded': True, 'daemon_available': True}
    record = read_uninstall_transaction()
    assert record is not None
    assert record.disposition == 'scoped_complete'

    writer_after_recovery = acquire_host_config_lease(operation='setup')
    assert writer_after_recovery.lease is not None
    writer_after_recovery.lease.release()

    already_complete = recover_uninstall_transaction(
        executor=lambda *_args: pytest.fail('terminal recovery must not rerun'),
    )
    assert already_complete.status is RecoveryStatus.RECOVERED
    assert already_complete.applied is False


def test_failed_committed_recovery_remains_durable_and_fences_full_startup(
    tmp_path: Path,
) -> None:
    transaction = begin_uninstall_transaction(_intent(tmp_path))
    commit_uninstall_transaction(transaction)

    result = recover_uninstall_transaction(
        executor=lambda _record, _checkpoint: (1, 'host target diverged'),
    )

    assert result.status is RecoveryStatus.FAILED
    assert result.spawn_allowed is False
    record = read_uninstall_transaction()
    assert record is not None
    assert record.phase == 'recovery_failed'
    assert record.disposition == 'recovery_required'
    assert record.last_error == 'host target diverged'


def test_host_reconstruction_accepts_preimage_or_postimage_and_refuses_divergence(
    tmp_path: Path,
) -> None:
    target = tmp_path / 'AGENTS.md'
    intent = _intent(tmp_path)
    host = intent['host_items'][0]

    pre_plan = reconstruct_host_plan(intent)
    assert len(pre_plan) == 1
    assert pre_plan[0].planned_status == 'removed'
    assert hashlib.sha256(pre_plan[0].payload or b'').hexdigest() == host['postimage_hash']

    target.write_bytes(pre_plan[0].payload or b'')
    post_plan = reconstruct_host_plan(intent)
    assert post_plan[0].planned_status == 'noop'

    target.write_text('operator changed this concurrently\n', encoding='utf-8')
    with pytest.raises(RuntimeError, match='diverged'):
        reconstruct_host_plan(intent)


def test_plan_hash_tampering_fails_closed(
    tmp_path: Path,
) -> None:
    transaction = begin_uninstall_transaction(_intent(tmp_path))
    commit_uninstall_transaction(transaction)
    path = uninstall_journal_path()
    payload = json.loads(path.read_text(encoding='utf-8'))
    payload['intent']['scope'] = 'project'
    path.write_text(json.dumps(payload), encoding='utf-8')

    result = recover_uninstall_transaction()

    assert result.status is RecoveryStatus.FAILED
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


def test_legacy_non_purge_journal_without_store_targets_remains_recoverable(
    tmp_path: Path,
) -> None:
    transaction = begin_uninstall_transaction(_intent(tmp_path))
    commit_uninstall_transaction(transaction)
    _rewrite_journal_without_store_targets()

    record = read_uninstall_transaction()

    assert record is not None
    assert record.intent.get('store_targets') is None


def test_legacy_purge_journal_without_frozen_store_targets_fails_closed(
    tmp_path: Path,
) -> None:
    transaction = begin_uninstall_transaction(_intent(tmp_path, purge=True))
    commit_uninstall_transaction(transaction)
    _rewrite_journal_without_store_targets()

    result = recover_uninstall_transaction()

    assert result.status is RecoveryStatus.FAILED
    assert result.spawn_allowed is False
    assert 'frozen physical store targets' in result.reason


def test_full_terminal_disposition_mismatch_fails_closed(
    tmp_path: Path,
) -> None:
    transaction = begin_uninstall_transaction(_intent(tmp_path))
    commit_uninstall_transaction(transaction)
    complete_uninstall_transaction(
        transaction.transaction_id,
        disposition='uninstalled',
    )
    path = uninstall_journal_path()
    payload = json.loads(path.read_text(encoding='utf-8'))
    # The intent hash still matches. Phase/disposition consistency is a
    # separate integrity invariant: a full uninstall cannot complete as a
    # scoped transaction and thereby reopen daemon startup.
    payload['disposition'] = 'scoped_complete'
    path.write_text(json.dumps(payload), encoding='utf-8')

    result = recover_uninstall_transaction()

    assert result.status is RecoveryStatus.FAILED
    assert result.spawn_allowed is False
    assert 'disposition' in result.reason


def test_doctor_reads_failed_recovery_outside_an_absent_home(tmp_path: Path) -> None:
    from daecore.doctor.checks import _check_uninstall_recovery

    transaction = begin_uninstall_transaction(_intent(tmp_path))
    commit_uninstall_transaction(transaction)
    recover_uninstall_transaction(
        executor=lambda _record, _checkpoint: (1, 'injected divergence'),
    )
    assert not (tmp_path / 'system-home').exists()

    finding = _check_uninstall_recovery()

    assert finding.status == 'FAIL'
    assert 'recovery' in finding.message
    assert 'injected divergence' in finding.message
    assert 'do not delete' in finding.message
    assert uninstall_journal_path().exists()


def test_completed_uninstall_can_only_be_cleared_after_install_rebuilds_home(
    tmp_path: Path,
) -> None:
    transaction = begin_uninstall_transaction(_intent(tmp_path))
    commit_uninstall_transaction(transaction)
    complete_uninstall_transaction(transaction.transaction_id, disposition='uninstalled')

    assert clear_completed_uninstall(
        transaction_id=transaction.transaction_id,
        require_home=tmp_path / 'system-home',
    ) is False
    (tmp_path / 'system-home').mkdir()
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


@pytest.mark.parametrize(
    ('commit', 'expected_status'),
    [
        (False, RecoveryStatus.ROLLED_BACK),
        (True, RecoveryStatus.UNINSTALLED),
    ],
)
def test_hard_killed_owner_recovers_prepared_or_committed_boundary(
    tmp_path: Path,
    commit: bool,
    expected_status: RecoveryStatus,
) -> None:
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2] / 'src')
    script = f'''\
import time
from pathlib import Path
from daecore.daemon.lifecycle_gate import LifecycleMode, acquire_host_config_lease, acquire_lifecycle_lease
from daecore.daemon.uninstall_transaction import begin_uninstall_transaction, build_uninstall_intent, commit_uninstall_transaction
lifecycle = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation="hard-kill-test")
host = acquire_host_config_lease(operation="hard-kill-test")
assert lifecycle.lease is not None and host.lease is not None
intent = build_uninstall_intent(items=[], scope="all", purge=False, system_home=Path({str(tmp_path / 'home')!r}), store_home=Path({str(tmp_path / 'home')!r}), store_relocated=False, home_id=None, manifest_version="1.0.0", manifest_created_at="2026-07-13T00:00:00+00:00", record_count=None)
transaction = begin_uninstall_transaction(intent)
if {commit!r}:
    commit_uninstall_transaction(transaction)
print("READY", flush=True)
time.sleep(60)
'''
    proc = subprocess.Popen(
        [sys.executable, '-c', script],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == 'READY'
    finally:
        kill_process_tree(proc)

    result = recover_uninstall_transaction(
        executor=lambda _record, _checkpoint: (0, 'verified'),
    )

    assert result.status is expected_status
    assert result.spawn_allowed is (not commit)


@pytest.mark.parametrize(
    ('purge', 'completed_steps'),
    [
        (False, ('daemon-stopped',)),
        (False, ('daemon-stopped', 'host-unwired')),
        (False, ('daemon-stopped', 'host-unwired', 'home-reduced')),
        (
            False,
            ('daemon-stopped', 'host-unwired', 'home-reduced', 'manifest-written'),
        ),
        (
            False,
            (
                'daemon-stopped',
                'host-unwired',
                'home-reduced',
                'manifest-written',
                'final-state-verified',
            ),
        ),
        (True, ('daemon-stopped',)),
        (True, ('daemon-stopped', 'host-unwired')),
        (True, ('daemon-stopped', 'host-unwired', 'home-reduced')),
        (
            True,
            (
                'daemon-stopped',
                'host-unwired',
                'home-reduced',
                'keychain-removed',
            ),
        ),
        (
            True,
            (
                'daemon-stopped',
                'host-unwired',
                'home-reduced',
                'keychain-removed',
                'bundle-removed',
            ),
        ),
        (
            True,
            (
                'daemon-stopped',
                'host-unwired',
                'home-reduced',
                'keychain-removed',
                'bundle-removed',
                'final-state-verified',
            ),
        ),
    ],
)
def test_hard_kill_after_each_committed_checkpoint_resumes_exact_ledger(
    tmp_path: Path,
    purge: bool,
    completed_steps: tuple[str, ...],
) -> None:
    env = os.environ.copy()
    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[2] / 'src')
    intent = _intent(tmp_path, purge=purge)
    script = f'''\
import time
from daecore.daemon.uninstall_transaction import begin_uninstall_transaction, commit_uninstall_transaction, mark_uninstall_step
intent = {intent!r}
transaction = begin_uninstall_transaction(intent)
commit_uninstall_transaction(transaction)
for step in {completed_steps!r}:
    mark_uninstall_step(transaction.transaction_id, step)
print("READY", flush=True)
time.sleep(60)
'''
    proc = subprocess.Popen(
        [sys.executable, '-c', script],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == 'READY'
    finally:
        kill_process_tree(proc)

    observed: list[tuple[str, ...]] = []

    def resume(record, checkpoint):
        observed.append(record.completed_steps)
        checkpoint('recovery-resumed')
        return 0, 'verified'

    result = recover_uninstall_transaction(executor=resume)

    assert result.status is RecoveryStatus.UNINSTALLED
    assert result.spawn_allowed is False
    assert result.disposition == ('purged' if purge else 'uninstalled')
    assert observed == [completed_steps]
    recovered = read_uninstall_transaction()
    assert recovered is not None
    assert recovered.completed_steps == (*completed_steps, 'recovery-resumed')


@pytest.fixture(autouse=True)
def _assert_external_journal() -> None:
    path = uninstall_journal_path()
    for env_name in ('DAECORE_HOME', 'DAECORE_MEMORY_HOME'):
        value = os.environ.get(env_name)
        if value:
            assert not path.is_relative_to(Path(value).resolve(strict=False))
