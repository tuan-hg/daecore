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
    UninstallTransactionError,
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
    verify_host_postimages,
)
from daecore.setup.uninstall import apply_uninstall, resolve_uninstall_plan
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


def test_a_lock_fault_stops_recovery_and_stays_on_the_result_for_its_operator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import errno

    from daecore._exclusive_lock import LifecycleLockError
    from daecore.daemon import uninstall_transaction

    commit_uninstall_transaction(begin_uninstall_transaction(_intent(tmp_path)))
    denial = OSError(errno.EACCES, 'denied')
    denial.winerror = 5
    fault = LifecycleLockError.from_fault('lifecycle lease', denial)

    def denied(*_args, **_kwargs):
        raise fault

    monkeypatch.setattr(uninstall_transaction, 'acquire_lifecycle_lease', denied)
    result = recover_uninstall_transaction(
        executor=lambda *_args, **_kwargs: pytest.fail('nothing runs without the lifecycle lease'),
    )

    assert result.status is RecoveryStatus.FAILED and result.spawn_allowed is False
    assert result.fault is fault
    # Callers that only report the structured refusal never serialize the exception.
    assert 'fault' not in result.as_dict()


def test_recovery_without_the_lifecycle_lease_leaves_the_journal_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import errno

    from daecore._exclusive_lock import LifecycleLockError
    from daecore.daemon import uninstall_transaction

    committed = commit_uninstall_transaction(begin_uninstall_transaction(_intent(tmp_path)))
    fault = LifecycleLockError.from_fault('lifecycle lease', OSError(errno.EACCES, 'denied'))

    def denied(*_args, **_kwargs):
        raise fault

    monkeypatch.setattr(uninstall_transaction, 'acquire_lifecycle_lease', denied)
    result = recover_uninstall_transaction(
        executor=lambda *_args, **_kwargs: pytest.fail('nothing runs without the lifecycle lease'),
    )

    assert result.status is RecoveryStatus.FAILED
    # Only the lease holder may write: the record stays exactly as its owner left it.
    assert read_uninstall_transaction() == committed


def test_a_finished_uninstall_cannot_be_reopened(tmp_path: Path) -> None:
    from daecore.daemon.uninstall_transaction import (
        UninstallTransactionError,
        fail_uninstall_transaction,
        mark_uninstall_step,
    )

    transaction = commit_uninstall_transaction(begin_uninstall_transaction(_intent(tmp_path)))
    recover_uninstall_transaction(executor=lambda _record, _checkpoint: (0, 'verified'))
    finished = read_uninstall_transaction()
    assert finished is not None and finished.phase == 'complete'

    with pytest.raises(UninstallTransactionError, match='finished'):
        fail_uninstall_transaction(transaction.transaction_id, reason='a late failure report')
    with pytest.raises(UninstallTransactionError, match='finished'):
        mark_uninstall_step(transaction.transaction_id, 'a-late-step')
    assert read_uninstall_transaction() == finished


def test_recovery_stays_pending_while_other_operations_keep_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from daecore.operations import context as context_module

    commit_uninstall_transaction(begin_uninstall_transaction(_intent(tmp_path)))
    monkeypatch.setattr(context_module, 'acquire_operation_admission_lease', lambda *, exclusive, timeout_sec: None)

    result = recover_uninstall_transaction(
        executor=lambda *_args, **_kwargs: pytest.fail('nothing runs without exclusive admission'),
    )

    assert result.status is RecoveryStatus.PENDING
    assert result.reason == 'active operations did not release admission for uninstall recovery'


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

    result = recover_uninstall_transaction()

    assert result.status is RecoveryStatus.FAILED
    assert result.spawn_allowed is False
    assert 'intent fields do not match the supported schema' in result.reason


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


def test_host_reconstruction_accepts_preimage_or_postimage_then_any_save_without_daecores_entry(
    tmp_path: Path,
) -> None:
    """A file other programs also write passes once none of Daecore's entry is left, whatever it holds."""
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
    assert reconstruct_host_plan(intent)[0].planned_status == 'noop'
    assert verify_host_postimages(intent) == (True, 'host postimages verified')
    assert target.read_text(encoding='utf-8') == 'operator changed this concurrently\n'


def test_plan_hash_tampering_fails_closed(
    tmp_path: Path,
) -> None:
    transaction = begin_uninstall_transaction(_intent(tmp_path))
    commit_uninstall_transaction(transaction)
    path = uninstall_journal_path()
    payload = json.loads(path.read_text(encoding='utf-8'))
    payload['intent']['purge'] = True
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


def test_current_journal_requires_frozen_store_targets(tmp_path: Path, monkeypatch, capsys) -> None:
    transaction = begin_uninstall_transaction(_intent(tmp_path))
    commit_uninstall_transaction(transaction)
    _rewrite_journal_without_store_targets()

    result = recover_uninstall_transaction()

    assert result.status is RecoveryStatus.FAILED
    assert result.spawn_allowed is False
    assert 'intent fields do not match the supported schema' in result.reason
    assert capture_spawn_commands() == []
    assert 'intent fields do not match the supported schema' in capsys.readouterr().err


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
    # separate integrity invariant: an unknown terminal cannot reopen startup.
    payload['disposition'] = 'unknown-terminal'
    path.write_text(json.dumps(payload), encoding='utf-8')

    result = recover_uninstall_transaction()

    assert result.status is RecoveryStatus.FAILED
    assert result.spawn_allowed is False
    assert 'disposition' in result.reason


def test_purge_allows_reinstall_after_resetting_the_home_location(tmp_path):
    transaction = begin_uninstall_transaction(_intent(tmp_path, purge=True))
    commit_uninstall_transaction(transaction)
    complete_uninstall_transaction(transaction.transaction_id, disposition='purged')
    fresh_home = tmp_path / 'default-home'
    fresh_home.mkdir()
    assert completed_uninstall_allows_install_start(transaction.transaction_id, require_home=fresh_home)
    assert clear_completed_uninstall(transaction_id=transaction.transaction_id, require_home=fresh_home)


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
import sys
from pathlib import Path
from daecore.lifecycle_gate import LifecycleMode, acquire_host_config_lease, acquire_lifecycle_lease
from daecore.daemon.uninstall_transaction import begin_uninstall_transaction, build_uninstall_intent, commit_uninstall_transaction
lifecycle = acquire_lifecycle_lease(LifecycleMode.MAINTENANCE, operation="hard-kill-test")
host = acquire_host_config_lease(operation="hard-kill-test")
assert lifecycle.lease is not None and host.lease is not None
system_home = Path({str(tmp_path / 'home')!r}).resolve(strict=False)
intent = build_uninstall_intent(items=[], purge=False, system_home=system_home, home_id=None, manifest_version="1.0.0", manifest_created_at="2026-07-13T00:00:00+00:00", record_count=0, bundle_proof={{"home": str(system_home), "home_id": None, "provider": None, "stores": [], "erasure_present": False, "erasure_marker_count": 0, "record_count": 0}})
transaction = begin_uninstall_transaction(intent)
if {commit!r}:
    commit_uninstall_transaction(transaction)
print("READY", flush=True)
sys.stdin.read()
'''
    proc = subprocess.Popen(
        [sys.executable, '-c', script],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.PIPE,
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
                'payload-removed',
            ),
        ),
        (
            True,
            (
                'daemon-stopped',
                'host-unwired',
                'home-reduced',
                'payload-removed',
                'key-material-removed',
            ),
        ),
        (
            True,
            (
                'daemon-stopped',
                'host-unwired',
                'home-reduced',
                'payload-removed',
                'key-material-removed',
                'custody-removed',
                'home-removed',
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
import sys
from daecore.daemon.uninstall_transaction import begin_uninstall_transaction, commit_uninstall_transaction, mark_uninstall_step
intent = {intent!r}
transaction = begin_uninstall_transaction(intent)
commit_uninstall_transaction(transaction)
for step in {completed_steps!r}:
    mark_uninstall_step(transaction.transaction_id, step)
print("READY", flush=True)
sys.stdin.read()
'''
    proc = subprocess.Popen(
        [sys.executable, '-c', script],
        cwd=tmp_path,
        env=env,
        stdin=subprocess.PIPE,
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


@pytest.mark.parametrize(('recipe', 'owned', 'peer'), [
    (
        {'kind': 'json-remove-by-key', 'sentinels': ['example.mcp@1'],
         'json_paths': ['/mcpServers/daecore']},
        '{"mcpServers":{"daecore":{"_daecore_owned":"example.mcp@1"}}}',
        {'user': 7},
    ),
    (
        {'kind': 'json-remove-by-sentinel', 'sentinels': ['example.hook@1'],
         'json_paths': ['/hooks/start']},
        '{"hooks":{"start":[{"_daecore_owned":"example.hook@1"}]}}',
        {'user': 7},
    ),
    (
        {'kind': 'json-remove-by-key'},
        '{"_daecore_setup_version":"1","_daecore_setup_template_hash":"t",'
        '"_daecore_setup_content_hash":"h","_daecore_setup_hash_basis":2}',
        {'user': 7},
    ),
    (
        {'kind': 'markdown-remove-section', 'md_section': 'daecore-continuity'},
        '<!-- daecore-setup:begin section=daecore-continuity -->\n'
        'managed\n<!-- daecore-setup:end section=daecore-continuity -->\n',
        '# User content\n',
    ),
    (
        {'kind': 'toml-remove-blocks', 'sentinels': ['example.entry@1']},
        '# _daecore_owned: example.entry@1\n[managed]\nvalue = 1\n',
        '[user]\nvalue = 7\n\n',
    ),
])
@pytest.mark.parametrize('shared', [False, True])
def test_structured_removal_recipe_replays_both_outcomes_without_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recipe, owned, peer, shared,
) -> None:
    """The durable descriptor must survive loss of the setup inventory and record."""
    if isinstance(peer, dict):
        before = json.dumps({**json.loads(owned), **(peer if shared else {})})
    else:
        before = (peer if shared else '') + owned
    target = tmp_path / 'host-config'
    target.write_text(before, encoding='utf-8')
    original = target.read_bytes()
    resolved = resolve_uninstall_plan([UninstallItem(target, **recipe)])[0]
    assert resolved.planned_status == 'removed'
    assert resolved.kind == recipe['kind']
    assert resolved.unlink is (not shared)
    transaction = begin_uninstall_transaction(_intent(tmp_path, items=[resolved]))
    commit_uninstall_transaction(transaction)

    from daecore.setup import record

    def consulted(*_args, **_kwargs):
        pytest.fail('recovery must not consult the current inventory or target record')

    monkeypatch.setattr(record, 'declared_targets', consulted)
    monkeypatch.setattr(record, 'read_record', consulted)
    assert not (tmp_path / 'system-home' / 'setup-targets.json').exists()
    record = read_uninstall_transaction()
    assert record is not None
    descriptor = record.intent['host_items'][0]
    assert descriptor['kind'] == recipe['kind']
    assert descriptor['postimage_exists'] is shared
    assert 'payload' not in descriptor

    preimage = reconstruct_host_plan(record.intent)
    assert preimage[0].kind == recipe['kind']
    assert preimage[0].unlink is (not shared)
    assert preimage[0].payload == resolved.payload
    assert target.read_bytes() == original
    assert apply_uninstall(preimage)[0].status == 'removed'
    if shared:
        remaining = target.read_text(encoding='utf-8')
        if isinstance(peer, dict):
            assert json.loads(remaining)['user'] == 7
            assert '_daecore_' not in remaining
        else:
            assert remaining.strip() == peer.strip()
    else:
        assert not target.exists()

    postimage = reconstruct_host_plan(record.intent)
    assert postimage[0].planned_status == 'noop'
    assert apply_uninstall(postimage)[0].status == 'noop'
    changed = original + b'\n# changed by user\n'
    target.write_bytes(changed)
    if recipe['kind'].startswith('json'):
        # A version Daecore cannot read stops recovery without overwriting it.
        with pytest.raises(UninstallTransactionError, match='diverged'):
            reconstruct_host_plan(record.intent)
        assert target.read_bytes() == changed
    else:
        # Daecore's entry is back beside a save: recovery removes the entry from what was saved.
        assert apply_uninstall(reconstruct_host_plan(record.intent))[0].status == 'removed'
        assert '# changed by user' in target.read_text(encoding='utf-8')
        assert verify_host_postimages(record.intent) == (True, 'host postimages verified')


@pytest.mark.parametrize('stage', ['before-replay', 'after-replay', 'after-peer-save'])
def test_recovery_refuses_an_edit_to_the_approved_entry(tmp_path: Path, stage: str) -> None:
    target = tmp_path / 'AGENTS.md'
    transaction = begin_uninstall_transaction(_intent(tmp_path, items=[_resolved_markdown_item(target)]))
    commit_uninstall_transaction(transaction)
    stored = read_uninstall_transaction().intent
    if stage == 'after-peer-save':
        target.write_bytes(target.read_bytes() + b'\n# user note\n')
    if stage != 'before-replay':
        plan = reconstruct_host_plan(stored)
    edited = target.read_bytes().replace(b'managed content', b'personal note')
    target.write_bytes(edited)

    if stage == 'before-replay':
        with pytest.raises(UninstallTransactionError, match='diverged'):
            reconstruct_host_plan(stored)
    else:
        assert apply_uninstall(plan)[0].status == 'error'
    assert target.read_bytes() == edited
    assert not verify_host_postimages(stored)[0]


def test_recovery_cannot_remove_an_entry_the_review_never_saw(tmp_path: Path) -> None:
    target = tmp_path / 'settings.json'
    target.write_bytes(b'{"theme":"light"}')
    [empty] = resolve_uninstall_plan([UninstallItem(target, 'json-remove-by-sentinel')])
    assert empty.planned_status == 'noop'
    intent = _intent(tmp_path, items=[empty])
    restored = b'{"theme":"dark","new":{"_daecore_owned":"old@1"}}'
    target.write_bytes(restored)

    with pytest.raises(UninstallTransactionError, match='diverged'):
        reconstruct_host_plan(intent)
    assert not verify_host_postimages(intent)[0]
    assert target.read_bytes() == restored


def test_a_prior_journal_cannot_authorize_removal_from_changed_bytes(tmp_path: Path) -> None:
    target = tmp_path / 'AGENTS.md'
    intent = _intent(tmp_path, items=[_resolved_markdown_item(target)])
    intent['host_items'][0].pop('reviewed_entry', None)
    transaction = begin_uninstall_transaction(intent)
    commit_uninstall_transaction(transaction)
    stored = read_uninstall_transaction().intent
    exact = reconstruct_host_plan(stored)
    assert exact[0].planned_status == 'removed'
    changed = target.read_bytes() + b'\n# user note\n'
    target.write_bytes(changed)

    with pytest.raises(UninstallTransactionError, match='diverged'):
        reconstruct_host_plan(stored)
    assert apply_uninstall(exact)[0].status == 'error'
    assert target.read_bytes() == changed
    target.write_bytes(b'# user note\n')
    assert apply_uninstall(reconstruct_host_plan(stored))[0].status == 'noop'
    assert verify_host_postimages(stored)[0]


def test_a_committed_uninstall_finishes_after_an_app_saves_its_shared_file(tmp_path: Path) -> None:
    """An agent app can rewrite its settings between the commit and the write. The removal is made on what
    it saved, and the final check passes once none of Daecore's entry is left."""
    target = tmp_path / 'settings.json'
    target.write_text(json.dumps({'mcpServers': {'daecore': {'_daecore_owned': 'example.mcp@1'}}, 'n': 1}),
                      encoding='utf-8')
    resolved = resolve_uninstall_plan([UninstallItem(
        target, 'json-remove-by-key', sentinels=['example.mcp@1'], json_paths=['/mcpServers/daecore'],
    )])[0]
    transaction = begin_uninstall_transaction(_intent(tmp_path, items=[resolved]))
    commit_uninstall_transaction(transaction)
    target.write_text(json.dumps({'mcpServers': {'daecore': {'_daecore_owned': 'example.mcp@1'}}, 'n': 2}),
                      encoding='utf-8')

    assert apply_uninstall(reconstruct_host_plan(transaction.intent))[0].status == 'removed'

    saved = json.loads(target.read_text(encoding='utf-8'))
    assert (saved['n'], saved['mcpServers']) == (2, {})
    assert verify_host_postimages(transaction.intent) == (True, 'host postimages verified')


def test_a_save_while_recovery_reads_a_shared_file_is_kept(tmp_path: Path, monkeypatch) -> None:
    """Recovery compares the file with the journal and plans the removal from that one read. An app's save
    landing just after it is kept, never taken for a broken journal."""
    target = tmp_path / 'settings.json'
    owned = {'mcpServers': {'daecore': {'_daecore_owned': 'example.mcp@1'}}}
    target.write_text(json.dumps({**owned, 'n': 1}), encoding='utf-8')
    resolved = resolve_uninstall_plan([UninstallItem(
        target, 'json-remove-by-key', sentinels=['example.mcp@1'], json_paths=['/mcpServers/daecore'],
    )])[0]
    transaction = begin_uninstall_transaction(_intent(tmp_path, items=[resolved]))
    commit_uninstall_transaction(transaction)
    read_bytes = Path.read_bytes

    def save_after_the_first_read(path):
        payload = read_bytes(path)
        if path == target and b'"n": 1' in payload:
            target.write_text(json.dumps({**owned, 'n': 2}), encoding='utf-8')
        return payload

    monkeypatch.setattr(Path, 'read_bytes', save_after_the_first_read)

    assert apply_uninstall(reconstruct_host_plan(transaction.intent))[0].status == 'removed'

    saved = json.loads(target.read_text(encoding='utf-8'))
    assert (saved['n'], saved['mcpServers']) == (2, {})


def test_whole_file_deletion_recipe_replays_without_inventory(tmp_path: Path) -> None:
    target = tmp_path / 'hook.js'
    original = b'// _daecore_owned: example.hook@1\nconsole.log(1);\n'
    target.write_bytes(original)
    resolved = resolve_uninstall_plan([UninstallItem(
        target, 'delete-file', sentinels=['example.hook@1'],
    )])[0]
    assert resolved.unlink
    transaction = begin_uninstall_transaction(_intent(tmp_path, items=[resolved]))
    commit_uninstall_transaction(transaction)
    record = read_uninstall_transaction()
    assert record is not None
    preimage = reconstruct_host_plan(record.intent)
    assert preimage[0].kind == 'delete-file'
    assert preimage[0].unlink
    assert apply_uninstall(preimage)[0].status == 'removed'
    assert not target.exists()
    assert reconstruct_host_plan(record.intent)[0].planned_status == 'noop'
    target.write_bytes(b'// user replacement\n')
    with pytest.raises(UninstallTransactionError, match='diverged'):
        reconstruct_host_plan(record.intent)
    assert target.read_bytes() == b'// user replacement\n'


@pytest.fixture(autouse=True)
def _assert_external_journal() -> None:
    path = uninstall_journal_path()
    value = os.environ.get('DAECORE_HOME')
    if value:
        assert not path.is_relative_to(Path(value).resolve(strict=False))
