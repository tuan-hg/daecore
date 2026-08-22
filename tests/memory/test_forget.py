"""Operator forget protocol behavior for generated-memory records."""
from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from daecore.memory.forget import (
    ForgetError,
    ForgetSelector,
    cancel_forget,
    execute_due_forgets,
    list_forgets,
    plan_forget,
    recover_forget_snapshot,
    required_confirmation_phrase,
    schedule_forget,
)
from daecore.memory.store import MemoryStore
from daecore.workspace.registry import WorkspaceEntry, register_workspace
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.records import record_coactivation


def _config(root):
    return SimpleNamespace(
        repo_root=root / 'project',
        memory_root=root / 'home' / 'memory',
    )


def _remember(store: MemoryStore, content: str, *, now: datetime, workspace_id=None):
    return store.remember(
        content,
        content_types=['observation'],
        workspace_id=workspace_id,
        now=now,
    )


@contextmanager
def _forget_authority():
    """The production capability for scheduling/executing a forget."""
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope

    with operation_scope('daecore.cli.store.forget', initiator=Initiator.CLI):
        yield


@contextmanager
def _recover_authority():
    """Snapshot recovery ships as the fenced `store recover` verb: an
    offline cutover-phase REPLACE capability, exclusive admission held.
    Recovery tests mirror that exactly — it cannot nest inside a live
    shared-lease scope, which is why these tests manage their own scopes."""
    from daecore.operations.admission import admit_operation
    from daecore.operations.context import activate_operation_context
    from daecore.operations.contract import Initiator
    from daecore.operations.lease import acquire_operation_admission_lease

    context = admit_operation(
        'daecore.cli.store.recover',
        initiator=Initiator.CLI,
    )
    lease = acquire_operation_admission_lease(exclusive=True)
    assert lease is not None
    context.bind_admission_lease(lease)
    context._set_offline_phase('cutover')
    try:
        with activate_operation_context(context):
            yield
    finally:
        context.close()


def _register(tmp_path, workspace_id: str, name: str) -> None:
    # The workspace selector resolves its token against the registry (fails
    # loud on an unknown token), so a selector test must register the
    # workspace first. Writes to the conftest-isolated DAECORE_HOME.
    register_workspace(WorkspaceEntry(
        workspace_id=workspace_id,
        display_name=name,
        root_path=str(tmp_path / name),
    ))


def test_plan_forget_matches_workspace_and_corroboration_origins(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    _register(tmp_path, 'ws-old', 'old')
    old = _remember(store, 'old workspace', workspace_id='ws-old', now=now)
    alternate = _remember(store, 'alternate workspace', workspace_id='ws-new', now=now)
    alternate.metadata['corroboration_origins'] = ['ws-old']
    set_exact_record_state(store, [alternate])
    _remember(store, 'new workspace', workspace_id='ws-new', now=now)

    plan = plan_forget(config, ForgetSelector(workspace='ws-old'))

    assert plan.record_count == 2
    assert set(plan.record_ids) == {old.id, alternate.id}
    assert plan.confirmation_phrase == required_confirmation_phrase(2)


def test_plan_forget_workspace_accepts_unique_display_name(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    _register(tmp_path, 'ws-old', 'old')
    old = _remember(store, 'named workspace', workspace_id='ws-old', now=now)

    plan = plan_forget(config, ForgetSelector(workspace='old'))

    assert plan.record_ids == [old.id]


def test_plan_forget_workspace_rejects_unknown_token(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    _remember(store, 'any memory', now=now)

    with pytest.raises(ForgetError, match='unknown workspace'):
        plan_forget(config, ForgetSelector(workspace='ws-nonexistent'))


def test_plan_forget_before_defaults_to_created_at(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    old = _remember(
        store,
        'old memory',
        now=datetime(2024, 1, 1, tzinfo=UTC),
    )
    _remember(
        store,
        'new memory',
        now=datetime(2026, 1, 1, tzinfo=UTC),
    )

    plan = plan_forget(config, ForgetSelector(before='2025-01-01'))

    assert plan.record_ids == [old.id]


def test_plan_forget_all_uses_full_reset_confirmation(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    _remember(store, 'first memory', now=now)
    _remember(store, 'second memory', now=now)

    plan = plan_forget(config, ForgetSelector(all_records=True))

    assert plan.record_count == 2
    assert plan.confirmation_phrase == required_confirmation_phrase(
        2,
        all_records=True,
    )


def test_schedule_forget_requires_matching_confirmation_and_writes_audit(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, 12, tzinfo=UTC)
    _remember(store, 'target memory', now=now)
    selector = ForgetSelector(before='2026-06-01')

    with pytest.raises(ForgetError, match='confirmation did not match'):
        schedule_forget(
            config,
            selector,
            confirmation='wrong',
            now=now,
        )

    result = schedule_forget(
        config,
        selector,
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=0,
    )

    assert result.forget_id.startswith('fg_')
    assert result.record_count == 1
    assert result.execute_after == now + timedelta(hours=1)
    assert result.recovery_expires_at == now + timedelta(hours=1, days=30)
    pending = list_forgets(config)
    assert [item.forget_id for item in pending] == [result.forget_id]

    audit = config.memory_root.parent / 'audit.jsonl'
    kinds = [
        json.loads(line)['kind']
        for line in audit.read_text(encoding='utf-8').splitlines()
    ]
    assert kinds == ['forget_requested', 'forget_confirmed']


def test_cancel_forget_marks_pending_operation_canceled(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    _remember(store, 'cancel me', now=now)
    scheduled = schedule_forget(
        config,
        ForgetSelector(before='2026-06-01'),
        confirmation=required_confirmation_phrase(1),
        now=now,
    )

    canceled = cancel_forget(config, scheduled.forget_id, now=now)

    assert canceled.status == 'canceled'
    assert list_forgets(config) == []
    assert list_forgets(config, include_completed=True)[0].status == 'canceled'


@pytest.mark.own_operation_authority
def test_execute_due_forgets_creates_snapshot_removes_records_and_recover_restores(tmp_path):
    config = _config(tmp_path)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    with _forget_authority():
        store = MemoryStore(config)
        first = _remember(store, 'forget first', now=now)
        second = _remember(store, 'forget second', now=now)
        keep = _remember(store, 'keep me', now=now + timedelta(minutes=5))
        record_coactivation(store, first.id, [second.id], now=now)
        scheduled = schedule_forget(
            config,
            ForgetSelector(before=now + timedelta(minutes=1)),
            confirmation=required_confirmation_phrase(2),
            now=now,
            delay_hours=1,
        )
        early = execute_due_forgets(config, now=now + timedelta(minutes=30))
        assert early == []
        assert store.get(first.id) is not None
        executed = execute_due_forgets(config, now=now + timedelta(hours=1, seconds=1))

        assert [item.forget_id for item in executed] == [scheduled.forget_id]
        snapshot = executed[0].snapshot_path
        assert snapshot is not None
        assert (snapshot / 'manifest.json').exists()
        assert store.get(first.id) is None
        assert store.get(second.id) is None
        assert store.get(keep.id) is not None
        assert store.list_edges() == []

    with _recover_authority():
        recovered = recover_forget_snapshot(config, snapshot, now=now + timedelta(days=10))

    assert recovered.records_recovered == 2
    with _forget_authority():
        assert MemoryStore(config).get(first.id) is not None
        assert MemoryStore(config).get(second.id) is not None
        assert MemoryStore(config).get(keep.id) is not None
        assert len(MemoryStore(config).list_edges()) == 1


@pytest.mark.own_operation_authority
def test_forget_rolls_back_record_deletion_when_edge_rewrite_fails(
    tmp_path,
    monkeypatch,
):
    config = _config(tmp_path)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    with _forget_authority():
        store = MemoryStore(config)
        target = _remember(store, 'forget atomically', now=now)
        keep = _remember(store, 'keep atomically', now=now + timedelta(minutes=5))
        record_coactivation(store, target.id, [keep.id], now=now)
        schedule_forget(
            config,
            ForgetSelector(before=now + timedelta(minutes=1)),
            confirmation=required_confirmation_phrase(1),
            now=now,
            delay_hours=1,
        )
        original_edges_core = store._backend._write_edges_core
        fail_once = [True]

        def _failing_edges_core(conn, edges):
            if fail_once[0]:
                fail_once[0] = False
                raise OSError('simulated edge rewrite failure')
            return original_edges_core(conn, edges)

        monkeypatch.setattr(store._backend, '_write_edges_core', _failing_edges_core)

        with pytest.raises(OSError, match='simulated edge rewrite failure'):
            execute_due_forgets(
                config,
                now=now + timedelta(hours=2),
                store=store,
            )

        assert store.get(target.id) is not None
        assert store.get(keep.id) is not None
        assert len(store.list_edges()) == 1

        resumed = execute_due_forgets(
            config,
            now=now + timedelta(hours=2, seconds=1),
            store=store,
        )
        assert len(resumed) == 1
        assert store.get(target.id) is None
        assert store.get(keep.id) is not None
        assert store.list_edges() == []


@pytest.mark.own_operation_authority
def test_execute_due_forgets_redacts_near_dup_shadow_rows(tmp_path, monkeypatch):
    """A forgotten record's wording must not survive in the shadow sink.

    The sink row is seeded directly (full capture mode) rather than through
    the gate — this test pins the lifecycle hook, not the capture path.
    """
    from daecore import paths
    from daecore.observability import near_dup_shadow

    monkeypatch.setenv('DAECORE_NEAR_DUP_SHADOW', 'full')
    config = _config(tmp_path)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    with _forget_authority():
        store = MemoryStore(config)
        target = _remember(store, 'wording that must not outlive the record', now=now)
        assert near_dup_shadow.record_event(near_dup_shadow.suppressed_event(
            candidate_content='a suppressed near-duplicate of the target',
            candidate_record_id='mem_candidate',
            matched_record_id=target.id,
            matched_content=target.content,
            cosine=0.97,
            threshold=0.94,
            producer_kind='agent_write',
            producer_id='agent',
            workspace_id=None,
        ))
        schedule_forget(
            config,
            ForgetSelector(before=now + timedelta(minutes=1)),
            confirmation=required_confirmation_phrase(1),
            now=now,
            delay_hours=1,
        )

        executed = execute_due_forgets(config, now=now + timedelta(hours=2))

    assert len(executed) == 1
    shadow_path = paths.home() / near_dup_shadow.DEFAULT_LOG_FILENAME
    raw = shadow_path.read_text(encoding='utf-8')
    assert 'wording that must not outlive the record' not in raw
    assert 'a suppressed near-duplicate of the target' not in raw
    [row] = near_dup_shadow.read_events()
    assert row['content_redacted'] is True
    assert row['matched_record_id'] == target.id
    # A completed redaction leaves no outstanding debt behind.
    assert near_dup_shadow.pending_redaction_ids() == set()


@pytest.mark.own_operation_authority
def test_forget_whose_shadow_rewrite_fails_leaves_a_debt_the_next_sweep_pays(
    tmp_path, monkeypatch,
):
    """A failed rewrite must not become plaintext that outlives its record.

    The obligation is persisted from the operation's ORIGINAL record ids
    before the deletion commits, so even after the records are gone — the
    exact state a crash or failed rewrite leaves behind — the next sweep
    still knows what it owes and settles it.
    """
    from unittest.mock import patch

    from daecore import paths
    from daecore.observability import near_dup_shadow

    monkeypatch.setenv('DAECORE_NEAR_DUP_SHADOW', 'full')
    config = _config(tmp_path)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    with _forget_authority():
        store = MemoryStore(config)
        target = _remember(store, 'wording that must not outlive the record', now=now)
        assert near_dup_shadow.record_event(near_dup_shadow.suppressed_event(
            candidate_content='a suppressed near-duplicate of the target',
            candidate_record_id='mem_candidate',
            matched_record_id=target.id,
            matched_content=target.content,
            cosine=0.97,
            threshold=0.94,
            producer_kind='agent_write',
            producer_id='agent',
            workspace_id=None,
        ))
        schedule_forget(
            config,
            ForgetSelector(before=now + timedelta(minutes=1)),
            confirmation=required_confirmation_phrase(1),
            now=now,
            delay_hours=1,
        )

        with patch.object(near_dup_shadow, 'redact_records', return_value=None):
            executed = execute_due_forgets(config, now=now + timedelta(hours=2))

        assert len(executed) == 1
        # The record is gone, the wording is still captured — and the debt is
        # durable rather than a swallowed return value.
        assert MemoryStore(config).get(target.id) is None
        shadow_path = paths.home() / near_dup_shadow.DEFAULT_LOG_FILENAME
        assert 'wording that must not outlive the record' in shadow_path.read_text(
            encoding='utf-8',
        )
        assert target.id in near_dup_shadow.pending_redaction_ids()

        # The next sweep runs with the records ALREADY deleted (delete_ids is
        # empty), which is exactly why the obligation carries original ids.
        assert execute_due_forgets(config, now=now + timedelta(hours=3)) == []

    raw = shadow_path.read_text(encoding='utf-8')
    assert 'wording that must not outlive the record' not in raw
    assert 'a suppressed near-duplicate of the target' not in raw
    assert near_dup_shadow.pending_redaction_ids() == set()
    [row] = near_dup_shadow.read_events()
    assert row['content_redacted'] is True


@pytest.mark.own_operation_authority
def test_encrypted_store_forget_snapshot_is_ciphertext_and_recovers(
    tmp_path, monkeypatch,
):
    from daecore.security.sqlcipher_keystore import (
        KeystoreBackend,
        KeystoreVerdict,
    )

    config = _config(tmp_path)
    home = config.memory_root.parent
    home.mkdir(parents=True, exist_ok=True)
    (home / '.daecore_ecs_enabled').touch()
    monkeypatch.setattr(
        'daecore.security.sqlcipher_keystore.resolve_key',
        lambda **_kwargs: KeystoreVerdict(
            backend=KeystoreBackend.OS_KEYCHAIN,
            key=b'f' * 32,
        ),
    )
    now = datetime(2026, 5, 22, tzinfo=UTC)
    with _forget_authority():
        store = MemoryStore(config)
        target = _remember(store, 'encrypted recovery body', now=now)
        schedule_forget(
            config,
            ForgetSelector(before=now + timedelta(minutes=1)),
            confirmation=required_confirmation_phrase(1),
            now=now,
            delay_hours=1,
        )

        executed = execute_due_forgets(config, now=now + timedelta(hours=2))[0]
        snapshot = executed.snapshot_path
        assert snapshot is not None
    manifest = json.loads((snapshot / 'manifest.json').read_text(encoding='utf-8'))
    snapshot_store = snapshot / 'memory' / 'store.enc'
    assert manifest['files'] == {'store': 'memory/store.enc'}
    assert snapshot_store.is_file()
    assert b'encrypted recovery body' not in snapshot_store.read_bytes()
    assert not (snapshot / 'memory' / 'records.jsonl').exists()

    with _recover_authority():
        recovered = recover_forget_snapshot(
            config, snapshot, now=now + timedelta(days=1),
        )
    assert recovered.records_recovered == 1
    with _forget_authority():
        assert MemoryStore(config).get(target.id).content == 'encrypted recovery body'


def test_execute_due_forgets_does_not_delete_until_executing_state_is_persisted(
    monkeypatch,
    tmp_path,
):
    import daecore.memory.forget as forget_mod

    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    record = _remember(store, 'journal before delete', now=now)
    schedule_forget(
        config,
        ForgetSelector(before='2026-06-01'),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )
    original_write = forget_mod._write_operations

    def _fail_executing(config_arg, operations):
        if any(operation.status == 'executing' for operation in operations):
            raise OSError('simulated operation-log failure')
        return original_write(config_arg, operations)

    monkeypatch.setattr(forget_mod, '_write_operations', _fail_executing)

    with pytest.raises(OSError, match='simulated operation-log failure'):
        execute_due_forgets(config, now=now + timedelta(hours=2))

    assert MemoryStore(config).get(record.id) is not None
    assert list_forgets(config, include_completed=True)[0].status == 'pending'


def test_execute_due_forgets_resumes_interrupted_executing_operation(
    monkeypatch,
    tmp_path,
):
    import daecore.memory.forget as forget_mod

    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    record = _remember(store, 'resume final status', now=now)
    scheduled = schedule_forget(
        config,
        ForgetSelector(before='2026-06-01'),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )
    original_write = forget_mod._write_operations

    def _fail_executed(config_arg, operations):
        if any(operation.status == 'executed' for operation in operations):
            raise OSError('simulated final operation-log failure')
        return original_write(config_arg, operations)

    monkeypatch.setattr(forget_mod, '_write_operations', _fail_executed)

    with pytest.raises(OSError, match='simulated final operation-log failure'):
        execute_due_forgets(config, now=now + timedelta(hours=2))

    operation = list_forgets(config, include_completed=True)[0]
    assert operation.status == 'executing'
    assert operation.snapshot_path is not None
    assert operation.snapshot_path.exists()
    assert MemoryStore(config).get(record.id) is None

    monkeypatch.setattr(forget_mod, '_write_operations', original_write)
    resumed = execute_due_forgets(config, now=now + timedelta(hours=2, seconds=1))

    assert [item.forget_id for item in resumed] == [scheduled.forget_id]
    assert resumed[0].snapshot_path == operation.snapshot_path
    completed = list_forgets(config, include_completed=True)[0]
    assert completed.status == 'executed'
    assert completed.snapshot_path == operation.snapshot_path


def test_recover_refuses_expired_snapshot(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    _remember(store, 'expire snapshot', now=now)
    schedule_forget(
        config,
        ForgetSelector(before='2026-06-01'),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )
    executed = execute_due_forgets(config, now=now + timedelta(hours=1, seconds=1))[0]

    with pytest.raises(ForgetError, match='snapshot expired'):
        recover_forget_snapshot(
            config,
            executed.snapshot_path,
            now=now + timedelta(days=32),
        )


def test_recover_refuses_noncurrent_snapshot_schema(tmp_path):
    """Recovery is exact-schema after the one-user cutover, not a migration path."""
    from daecore.memory.forget import (
        FORGET_SCHEMA_VERSION,
        FORGET_SNAPSHOT_KIND,
    )

    snapshot = tmp_path / 'old-forget-snapshot'
    snapshot.mkdir()
    (snapshot / 'manifest.json').write_text(
        json.dumps({
            'kind': FORGET_SNAPSHOT_KIND,
            'schema_version': FORGET_SCHEMA_VERSION - 1,
        }),
        encoding='utf-8',
    )

    with pytest.raises(ForgetError, match='is not the current schema'):
        recover_forget_snapshot(_config(tmp_path), snapshot)


def test_recover_refuses_unreadable_expiry_with_forget_error(tmp_path):
    """A present-but-garbage expiry is as unevaluable as a missing one: the
    refusal must be the typed ForgetError, not a TypeError from comparing
    against None."""
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    _remember(store, 'garbage expiry snapshot', now=now)
    schedule_forget(
        config,
        ForgetSelector(before='2026-06-01'),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )
    executed = execute_due_forgets(config, now=now + timedelta(hours=2))[0]
    snapshot = executed.snapshot_path
    assert snapshot is not None
    manifest_path = snapshot / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['expires_at'] = 'not-a-timestamp'
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')

    with pytest.raises(ForgetError, match='expiry is unreadable'):
        recover_forget_snapshot(config, snapshot, now=now + timedelta(days=1))


def test_recover_refuses_snapshot_member_outside_snapshot_directory(tmp_path):
    config = _config(tmp_path)
    store = MemoryStore(config)
    now = datetime(2026, 5, 22, tzinfo=UTC)
    _remember(store, 'path-confined recovery', now=now)
    schedule_forget(
        config,
        ForgetSelector(before='2026-06-01'),
        confirmation=required_confirmation_phrase(1),
        now=now,
        delay_hours=1,
    )
    executed = execute_due_forgets(config, now=now + timedelta(hours=2))[0]
    snapshot = executed.snapshot_path
    assert snapshot is not None

    outside = snapshot.parent / 'outside.enc'
    outside.write_bytes(b'not a snapshot')
    manifest_path = snapshot / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['files']['store'] = '../outside.enc'
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8')

    with pytest.raises(ForgetError, match='must stay within the snapshot directory'):
        recover_forget_snapshot(config, snapshot, now=now + timedelta(days=1))


def test_operator_forget_tombstones_imported_content_against_resurrection(
    tmp_path,
):
    from daecore.memory.native_import import (
        discover_native_memory_sources,
        import_native_memory_sources,
        read_import_tombstones,
        record_consent,
    )

    native_home = tmp_path / 'native-home'
    memory_dir = native_home / '.codex' / 'memories'
    memory_dir.mkdir(parents=True)
    source_file = memory_dir / 'raw_memories.md'
    source_file.write_text(
        'Imported content the operator explicitly removes.',
        encoding='utf-8',
    )
    source = discover_native_memory_sources(native_home)[0]
    record_consent(source)
    config = _config(tmp_path)
    imported = import_native_memory_sources(config, [source], classifier=None)
    assert imported.records_imported == 1
    now = datetime(2026, 5, 22, tzinfo=UTC)
    scheduled = schedule_forget(
        config,
        ForgetSelector(all_records=True),
        confirmation=required_confirmation_phrase(1, all_records=True),
        now=now,
        delay_hours=1,
    )

    execute_due_forgets(config, now=now + timedelta(hours=2))

    assert MemoryStore(config).list_records(include_inactive=True) == []
    tombstones = read_import_tombstones()
    assert len(tombstones) == 1
    assert tombstones[0]['source_path'] == str(source_file.resolve())
    assert tombstones[0]['reason'] == f'operator-forget:{scheduled.forget_id}'
    assert 'deleted_at' in tombstones[0]

    blocked = import_native_memory_sources(config, [source], classifier=None)
    assert blocked.skipped_tombstoned == 1
    assert MemoryStore(config).list_records(include_inactive=True) == []




@pytest.fixture(autouse=True)
def _ambient_operation_authority(request):
    """Run every test in this module under the registered production
    capability for the surfaces it drives; direct backend and protocol
    writes are guarded and refuse without an admitted operation.

    Tests marked ``own_operation_authority`` sequence their own scopes
    instead: snapshot recovery needs the fenced exclusive capability,
    which by design cannot nest inside this fixture's live shared lease.
    """
    if request.node.get_closest_marker('own_operation_authority'):
        yield
        return
    with _forget_authority():
        yield
