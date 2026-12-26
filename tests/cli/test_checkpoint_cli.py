"""Public CLI behavior owned by the canonical checkpoint engine."""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore import exit_codes
from daecore.backup.checkpoint.contracts import CheckpointRestoreResult, CheckpointResult
from daecore.cli.commands.memory import backup as backup_commands
from daecore.config import ResourcesConfig
from daecore.storage.encrypted_snapshot import BackupRestoreError
from tests.term.shape import closing_verdicts, shape

PLAN_REVIEW = ([("Taken", "14 Oct"), ("Holds", "2 memory records and Daecore's health records")], [])


def _backup_args(tmp_path, **overrides):
    fields = {"config": None, "path": str(tmp_path / "backup"), "json": False}
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _restore_args(tmp_path, **overrides):
    fields = {
        "config": None,
        "path": str(tmp_path / "checkpoint"),
        "json": False,
        "yes": True,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _engine_stub(monkeypatch, config=None, *, render_plan=False, **members):
    """Pin the engine and config seams both commands resolve through."""
    resolved = SimpleNamespace(resources=ResourcesConfig()) if config is None else config
    monkeypatch.setattr(backup_commands, "load_config", lambda: resolved)
    members.setdefault(
        'plan_explicit_restore',
        lambda path: SimpleNamespace(path=Path(path), created_at='2026-10-14T14:00:00+00:00'),
    )
    monkeypatch.setattr(
        backup_commands,
        "_checkpoint_engine",
        lambda _config: SimpleNamespace(**members),
    )
    if not render_plan:
        monkeypatch.setattr(
            backup_commands, "_restore_review", lambda *_a, **_k: PLAN_REVIEW
        )
    return resolved


def _checkpoint_result(path):
    return CheckpointResult(
        path=path,
        checkpoint_id="cp-test",
        created_at="2026-10-14T14:00:00+00:00",
        manifest_digest="a" * 64,
        source_digest="b" * 64,
        meta_included=True,
        project_count=1,
        record_count=2,
        key_envelope_count=1,
        empty=False,
    )


def _restore_result(path):
    return CheckpointRestoreResult(
        path=path,
        checkpoint_id="cp-test",
        manifest_digest="a" * 64,
        meta_restored=True,
        project_count=1,
        record_count=2,
        key_envelope_count=1,
        replaced_existing=True,
        index_rebuilt=True,
        index_chunk_count=14,
    )


# --- backup ------------------------------------------------------------------


def test_cmd_backup_creates_canonical_checkpoint(monkeypatch, tmp_path, capsys):
    backup_dir = tmp_path / "backup"
    calls: list = []

    def _create(path_arg):
        calls.append(path_arg)
        return _checkpoint_result(path_arg)

    config = _engine_stub(monkeypatch, create_explicit=_create)

    assert backup_commands.cmd_backup(_backup_args(tmp_path)) == exit_codes.OK

    assert calls == [backup_dir]
    assert config is not None
    out = capsys.readouterr().out
    assert str(backup_dir) in out
    assert "2 memory records and Daecore's health records; search indexes are left out" in out
    assert sum(line.startswith("Backing up to ") for line in out.splitlines()) == 1
    assert sum(v.startswith("Backup saved —") for v in closing_verdicts(out)) == 1


def test_backup_json_emits_one_versioned_object(monkeypatch, tmp_path, capsys):
    backup_dir = tmp_path / "backup"
    _engine_stub(
        monkeypatch, create_explicit=lambda path_arg: _checkpoint_result(path_arg)
    )

    rc = backup_commands.cmd_backup(_backup_args(tmp_path, json=True))

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert rc == exit_codes.OK
    assert 'schema_version' not in payload
    assert payload["ok"] is True
    assert payload["destination"] == str(backup_dir)
    assert payload["included"] == {
        "canonical_meta": True,
        "canonical_stores": 1,
        "records": 2,
        "key_envelopes": 1,
    }
    assert payload["excluded"] == list(backup_commands.EXCLUDED_SURFACES)
    assert captured.err == ""


def test_backup_json_dates_are_local_but_the_receipt_stays_canonical(monkeypatch, tmp_path, capsys):
    from dataclasses import replace
    from datetime import timedelta, timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    result = replace(_checkpoint_result(tmp_path / 'backup'), created_at='2026-10-22T02:52:00.123456Z')
    _engine_stub(monkeypatch, create_explicit=lambda _path: result)

    assert backup_commands.cmd_backup(_backup_args(tmp_path, json=True)) == exit_codes.OK
    payload = json.loads(capsys.readouterr().out)
    assert payload['created_at'] == '2026-10-21T21:52:00-05:00'
    assert 'schema_version' not in payload
    assert payload['manifest_digest'] == 'a' * 64
    assert result.created_at == '2026-10-22T02:52:00.123456Z'
    assert payload['artifact']['created_at'] == payload['created_at']
    assert payload['artifact']['identity'] == payload['manifest_digest']


def test_backup_failure_has_designed_error_and_next_action(monkeypatch, tmp_path, capsys):
    def _fail(*_args, **_kwargs):
        raise BackupRestoreError("snapshot could not be verified")

    _engine_stub(monkeypatch, create_explicit=_fail)

    rc = backup_commands.cmd_backup(_backup_args(tmp_path))

    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    # The flow tells the failure once, on its row, with the fix beneath it.
    rows = [line for line in captured.out.splitlines() if "snapshot could not be verified" in line]
    assert len(rows) == 1 and rows[0].startswith("  ✗ Copying memory and health records")
    assert "fix:" in captured.out
    assert closing_verdicts(captured.out) == ["Backup did not finish — No backup was written"]
    assert "ERROR:" not in captured.out + captured.err


@pytest.mark.parametrize("member", ["create_explicit", "plan_explicit_restore", "restore_explicit", "artifact_census"])
def test_a_failure_quoting_a_busy_store_shows_its_holder_in_local_time(monkeypatch, set_clock, tmp_path, capsys, member):
    from datetime import UTC, datetime, timedelta, timezone

    from daecore import time_utils
    from daecore._exclusive_lock import LockHolder
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.local_zone import tzinfo_zone
    from daecore.memory.canonical.access_lock import StoreAccessBusyError

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, "calendar", lambda: local)
    set_clock(datetime(2026, 11, 1, tzinfo=UTC))
    busy = StoreAccessBusyError.held(
        "waited 1 s for the store lease",
        LockHolder(4242, datetime(2026, 10, 22, 2, 52, tzinfo=UTC), "memory import"),
    )

    def _fail(*_args, **_kwargs):
        raise CheckpointError(f"checkpoint source capture failed: {busy}") from busy

    _engine_stub(monkeypatch, **{member: _fail})
    if member == "create_explicit":
        rc = backup_commands.cmd_backup(_backup_args(tmp_path))
    else:
        # Without a name, restore lists the checkpoints it keeps.
        rc = backup_commands.cmd_restore(_restore_args(tmp_path, path=None if member == "artifact_census" else
                                                       str(tmp_path / "checkpoint")))

    # A failure inside a flow is told on its row; one before any flow, on stderr.
    captured = capsys.readouterr()
    text = captured.out + captured.err
    assert rc == exit_codes.FAILED
    assert "memory import in process 4242 since 21 Oct 21:52" in " ".join(text.split())
    assert "02:52:00Z" not in text


def test_backup_filesystem_refusal_points_to_relocation(monkeypatch, tmp_path, capsys):
    from daecore.storage.database import StoreFsUnsafeError

    def _refuse(*_args, **_kwargs):
        raise StoreFsUnsafeError("rule=cloud-tag; remediation: relocate first")

    _engine_stub(monkeypatch, create_explicit=_refuse)

    rc = backup_commands.cmd_backup(_backup_args(tmp_path))

    out = capsys.readouterr().out
    assert rc == exit_codes.FAILED
    assert "relocate first" in out
    assert "fix: daecore relocate" in out


# --- restore -----------------------------------------------------------------


@pytest.mark.parametrize('index_rebuilt', [True, False])
def test_cmd_restore_replaces_canonical_state_then_reports_the_index(
    monkeypatch,
    tmp_path,
    capsys,
    index_rebuilt,
) -> None:
    checkpoint = tmp_path / "checkpoint"
    calls: list[tuple] = []

    def _restore(config_arg, plan_arg):
        calls.append((config_arg, plan_arg.path))
        return replace(_restore_result(plan_arg.path), index_rebuilt=index_rebuilt,
                       index_chunk_count=14 if index_rebuilt else 0)

    config = _engine_stub(monkeypatch, restore_explicit=_restore)

    assert backup_commands.cmd_restore(_restore_args(tmp_path)) == exit_codes.OK

    assert calls == [(config, checkpoint)]
    output = capsys.readouterr().out
    index = 'search index rebuilt with 14 passages' if index_rebuilt else 'search index not rebuilt'
    assert closing_verdicts(output) == [f"Memory restored — 2 memory records and Daecore's health records; {index}"]
    for label, value in PLAN_REVIEW[0]:
        assert any(label in line and value in line for line in output.splitlines())


@pytest.mark.parametrize('as_json', [False, True])
def test_a_lock_fault_during_restore_reaches_the_command_boundary(monkeypatch, tmp_path, capsys, as_json) -> None:
    import errno

    from daecore._exclusive_lock import OperationAdmissionLockError, lock_fault
    from daecore.backup.checkpoint.contracts import CheckpointError
    from daecore.daemon.fence import MaintenanceFenceError

    fault = OperationAdmissionLockError.from_fault('operation admission lock', OSError(errno.EACCES, 'denied'))

    def _denied(_config, _plan):
        # The restore owner wraps a fence failure the way it wraps every other one.
        try:
            raise MaintenanceFenceError(f'offline maintenance entry failed: {fault}') from fault
        except MaintenanceFenceError as exc:
            raise CheckpointError(str(exc)) from exc

    _engine_stub(monkeypatch, restore_explicit=_denied)
    with pytest.raises(CheckpointError) as raised:
        backup_commands.cmd_restore(_restore_args(tmp_path, json=as_json))
    assert lock_fault(raised.value) is fault
    captured = capsys.readouterr()
    # Neither output claims a restore failure whose recovery is another status check.
    assert 'daecore status' not in captured.out + captured.err


def test_restore_declined_at_the_prompt_replaces_nothing(monkeypatch, tmp_path, capsys):
    """The approval is the only gate on a complete replacement, so it must hold."""
    from daecore import approval
    from daecore.backup.checkpoint.verify import CheckpointInUse, checkpoint_access

    restored: list[object] = []
    _engine_stub(
        monkeypatch, restore_explicit=lambda *a, **k: restored.append(a) or None
    )
    args = _restore_args(tmp_path, yes=False)
    prompts: list[str] = []

    def decline(**kwargs):
        prompts.append(kwargs['prompt'])
        with pytest.raises(CheckpointInUse):
            with checkpoint_access(Path(args.path), removing=True):
                pytest.fail('checkpoint was removable while approval was pending')
        return approval.ApprovalDecision(
            status=approval.ApprovalStatus.DECLINED, detail="declined at the prompt"
        )

    monkeypatch.setattr(approval, 'approve_binary', decline)

    rc = backup_commands.cmd_restore(args)

    captured = capsys.readouterr()
    assert rc == exit_codes.FAILED
    assert restored == []
    # A no cancels the restore, as it cancels every reviewed plan; it is not a failure.
    assert closing_verdicts(captured.out) == ["Cancelled — Nothing was replaced"]
    assert '✗' not in captured.out + captured.err
    # The question names what it replaces, and with which checkpoint.
    from daecore import term

    assert prompts == ["Replace this installation's memory and health records with the checkpoint from "
                       f"{term.format_when('2026-10-14T14:00:00+00:00')}?"]


def test_restore_json_refuses_without_an_explicit_approval(monkeypatch, tmp_path, capsys):
    restored: list[object] = []
    _engine_stub(
        monkeypatch, restore_explicit=lambda *a, **k: restored.append(a) or None
    )

    rc = backup_commands.cmd_restore(_restore_args(tmp_path, json=True, yes=False))

    payload = json.loads(capsys.readouterr().out)
    assert rc == exit_codes.USAGE
    assert payload["ok"] is False
    assert "--yes" in payload["detail"]
    assert restored == []


def test_restore_json_emits_one_versioned_object(monkeypatch, tmp_path, capsys):
    checkpoint = tmp_path / "checkpoint"
    _engine_stub(
        monkeypatch,
        restore_explicit=lambda _c, plan_arg: _restore_result(plan_arg.path),
    )

    rc = backup_commands.cmd_restore(_restore_args(tmp_path, json=True, yes=True))

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert rc == exit_codes.OK
    assert 'schema_version' not in payload
    assert payload["ok"] is True
    assert payload["checkpoint"] == str(checkpoint)
    assert payload["restored"] == {
        "canonical_meta": True,
        "canonical_stores": 1,
        "records": 2,
    }
    assert payload["index_rebuilt"] is True
    assert payload["kept_aside"] is None
    assert captured.err == ""


def _census(root, entries=(), issues=()):
    from daecore.artifact_observation import ArtifactObservation, ArtifactVerification
    from daecore.backup.checkpoint.inventory import CheckpointCensus

    artifacts = [ArtifactObservation(
        path=str(entry.path.absolute()), owner='checkpoints', purpose='Canonical memory and history recovery',
        role='managed_backup', identity=entry.manifest_digest, compatibility='supported',
        compatibility_reason='Declared schemas match; complete verification remains required.',
        verification=ArtifactVerification('metadata', 'Authenticated current manifest only.', entry.created_at.isoformat()),
        retention_reason='Managed recovery history.', cleanup='retained',
        next_action='Verify and preview before restoring.', created_at=entry.created_at.isoformat(),
    ) for entry in entries]
    for issue in issues:
        artifacts.append(ArtifactObservation(
            path=str((root / issue.partition(':')[0]).absolute()), owner='checkpoints', purpose='Recovery evidence',
            role='unknown', identity=issue.partition(':')[0], compatibility_reason=issue,
            retention_reason='Unreadable evidence is preserved.', cleanup='protected',
            blockers=(issue,), next_action='Review this artifact before recovery.',
        ))
    return CheckpointCensus(tuple(entries), (), tuple(artifacts), tuple(issues))


def _kept_checkpoints(tmp_path):
    """Two checkpoints Daecore kept by itself, newest first, as the engine lists them."""
    from datetime import UTC, datetime

    from daecore.backup.checkpoint.contracts import CheckpointInventoryEntry

    root = tmp_path / "kept"
    entries = []
    for name, hour in (("cp-20261014T141200000000Z-abcdef123456-m", 14),
                       ("cp-20261013T094000000000Z-123456abcdef-p", 9)):
        (root / name).mkdir(parents=True)
        entries.append(CheckpointInventoryEntry(
            checkpoint_id=name, path=root / name, created_at=datetime(2026, 10, 14, hour, tzinfo=UTC),
            manifest_digest="a" * 64, source_digest="b" * 64, expires_at=None, declared_compatible=True,
        ))
    return root, entries


def test_restore_without_a_name_lists_kept_checkpoints_and_asks_for_one(monkeypatch, tmp_path, capsys):
    root, entries = _kept_checkpoints(tmp_path)
    _engine_stub(monkeypatch, managed_root=root, artifact_census=lambda **_kwargs: _census(root, entries),
                 restore_explicit=lambda *_a: pytest.fail("nothing was picked"))

    rc = backup_commands.cmd_restore(_restore_args(tmp_path, path=None, yes=False))

    out = capsys.readouterr().out
    assert rc == exit_codes.USAGE
    newest, older = (entry.checkpoint_id for entry in entries)
    assert out.index(newest) < out.index(older)
    assert "scheduled" in out and "before a change" in out
    assert "fix: daecore memory restore <name>" in out


def test_the_backup_of_an_import_says_so_in_the_list(monkeypatch, tmp_path, capsys):
    root, (entry, _other) = _kept_checkpoints(tmp_path)
    name = f"{entry.checkpoint_id.rsplit('-', 1)[0]}-i"
    imported = replace(entry, checkpoint_id=name, path=root / name)
    imported.path.mkdir()
    _engine_stub(monkeypatch, managed_root=root, artifact_census=lambda **_kwargs: _census(root, [imported]))

    assert backup_commands.cmd_restore(_restore_args(tmp_path, path=None, yes=False)) == exit_codes.USAGE
    assert "before an import" in capsys.readouterr().out


def test_restore_without_a_name_restores_the_picked_checkpoint(monkeypatch, tmp_path, capsys):
    from daecore import term

    root, entries = _kept_checkpoints(tmp_path)
    restored: list[Path] = []
    _engine_stub(monkeypatch, managed_root=root, artifact_census=lambda **_kwargs: _census(root, entries),
                 restore_explicit=lambda _c, plan: restored.append(plan.path) or _restore_result(plan.path))
    picked = entries[1].checkpoint_id
    monkeypatch.setattr(term, "choose", lambda _prompt, options: picked)

    assert backup_commands.cmd_restore(_restore_args(tmp_path, path=None)) == exit_codes.OK

    assert restored == [root / picked]


def test_restore_json_without_a_name_lists_kept_checkpoints(monkeypatch, tmp_path, capsys):
    from datetime import timedelta, timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    root, entries = _kept_checkpoints(tmp_path)
    _engine_stub(monkeypatch, managed_root=root, artifact_census=lambda **_kwargs: _census(root, entries))

    rc = backup_commands.cmd_restore(_restore_args(tmp_path, path=None, json=True))

    payload = json.loads(capsys.readouterr().out)
    assert rc == exit_codes.USAGE
    assert payload["action"] == "list"
    assert payload["selectable"] == [entry.checkpoint_id for entry in entries]
    assert [item["role"] for item in payload["artifacts"]["items"]] == ["managed_backup", "managed_backup"]
    assert [item['created_at'] for item in payload['artifacts']['items']] == [
        '2026-10-14T09:00:00-05:00', '2026-10-14T04:00:00-05:00',
    ]
    assert 'schema_version' not in payload
    assert [entry.created_at.hour for entry in entries] == [14, 9]


@pytest.mark.parametrize('json_mode', [False, True])
def test_restore_preview_shows_local_capture_without_changing_the_plan(monkeypatch, set_clock, tmp_path, capsys, json_mode):
    from datetime import UTC, datetime, timedelta, timezone

    from daecore import time_utils
    from daecore.backup.checkpoint.contracts import RestorePlan
    from daecore.local_zone import tzinfo_zone

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    set_clock(datetime(2026, 11, 1, tzinfo=UTC))
    path = tmp_path / 'checkpoint'
    path.mkdir()
    plan = RestorePlan(
        path=path, checkpoint_id='cp-test', created_at='2026-10-22T02:52:00.123456Z',
        manifest_digest='a' * 64, destination_home=tmp_path / 'destination', destination_home_id=None,
        live_preimage_digest='b' * 64, erasure_generation=0, erasure_marker_count=0,
        meta_included=True, project_count=1, record_count=2, key_envelope_count=1,
        custody_binding_required=False, master_key=None,
    )
    _engine_stub(monkeypatch, render_plan=True, plan_explicit_restore=lambda *_a: plan)

    assert backup_commands.cmd_restore(_restore_args(tmp_path, dry_run=True, yes=False, json=json_mode)) == exit_codes.OK
    output = capsys.readouterr().out
    assert ('2026-10-21T21:52:00-05:00' if json_mode else '21 Oct 21:52') in output
    if json_mode:
        payload = json.loads(output)
        assert 'schema_version' not in payload
        assert payload['captured_at'] == '2026-10-21T21:52:00-05:00'
        assert payload['manifest_digest'] == 'a' * 64
    assert plan.created_at == '2026-10-22T02:52:00.123456Z'
    assert plan.manifest_digest == 'a' * 64


def test_restore_lists_readable_checkpoints_beside_a_damaged_one(monkeypatch, tmp_path, capsys):
    root, entries = _kept_checkpoints(tmp_path)
    damaged = "cp-20261012T090000000000Z-123456abcdef-m: checkpoint manifest is invalid"
    _engine_stub(monkeypatch, managed_root=root, artifact_census=lambda **_kwargs: _census(root, entries[:1], (damaged,)),
                 restore_explicit=lambda *_a: pytest.fail("nothing was picked"))

    rc = backup_commands.cmd_restore(_restore_args(tmp_path, path=None, yes=False))

    captured = capsys.readouterr()
    assert rc == exit_codes.USAGE
    assert entries[0].checkpoint_id in captured.out and entries[1].checkpoint_id not in captured.out
    assert "Checkpoint observation is incomplete" in captured.err and damaged in captured.err


@pytest.mark.parametrize("readable", [1, 0])
def test_restore_json_names_unreadable_checkpoints(monkeypatch, tmp_path, capsys, readable):
    root, entries = _kept_checkpoints(tmp_path)
    _engine_stub(monkeypatch, managed_root=root,
                 artifact_census=lambda **_kwargs: _census(root, entries[:readable], ("cp-x-m: manifest is invalid",)))

    rc = backup_commands.cmd_restore(_restore_args(tmp_path, path=None, json=True))

    payload = json.loads(capsys.readouterr().out)
    assert rc == (exit_codes.USAGE if readable else exit_codes.FAILED)
    assert (payload["action"], payload["artifacts"]["issues"]) == ("list", ["cp-x-m: manifest is invalid"])
    assert payload["selectable"] == [e.checkpoint_id for e in entries[:readable]]
    assert payload["artifacts"]["items"][-1]["compatibility"] == "unknown"
    # A list never carries a restore's checkpoint field, so that field stays a string.
    assert "checkpoint" not in payload


def test_restore_json_without_a_name_refuses_as_its_list(monkeypatch, tmp_path, capsys):
    _engine_stub(monkeypatch, managed_root=tmp_path, artifact_census=lambda **_kwargs: pytest.fail("listed"))

    rc = backup_commands.cmd_restore(_restore_args(tmp_path, path=None, json=True, dry_run=True))

    payload = json.loads(capsys.readouterr().out)
    assert rc == exit_codes.USAGE
    assert (payload["action"], payload["detail"]) == ("list", "--dry-run cannot approve a restore; omit --yes")
    assert "checkpoint" not in payload


def test_a_bare_checkpoint_name_restores_the_kept_checkpoint(monkeypatch, tmp_path, capsys):
    root, entries = _kept_checkpoints(tmp_path)
    restored: list[Path] = []
    _engine_stub(monkeypatch, managed_root=root,
                 restore_explicit=lambda _c, plan: restored.append(plan.path) or _restore_result(plan.path))
    monkeypatch.chdir(tmp_path)

    name = entries[0].checkpoint_id
    assert backup_commands.cmd_restore(_restore_args(tmp_path, path=name)) == exit_codes.OK

    assert restored == [root / name]


def test_restore_without_checkpoints_names_a_backup_folder(monkeypatch, tmp_path, capsys):
    _engine_stub(monkeypatch, managed_root=tmp_path / "kept", artifact_census=lambda **_kwargs: _census(tmp_path / "kept"))

    rc = backup_commands.cmd_restore(_restore_args(tmp_path, path=None))

    assert rc == exit_codes.USAGE
    assert "fix: daecore memory restore <backup folder>" in capsys.readouterr().err


def test_restore_names_where_a_replaced_damaged_store_was_kept(monkeypatch, tmp_path, capsys):
    kept = tmp_path / "home" / "recovery" / "damaged-0"
    _engine_stub(
        monkeypatch,
        restore_explicit=lambda _c, plan_arg: replace(_restore_result(plan_arg.path), kept_aside=kept),
    )

    assert backup_commands.cmd_restore(_restore_args(tmp_path)) == exit_codes.OK

    out = capsys.readouterr().out
    assert "Damaged store kept aside — delete it once you no longer need it" in out
    # The path sits on its own unbroken line so it copies cleanly.
    assert str(kept) in shape(out)


def test_restore_unreadable_checkpoint_refuses_before_the_prompt(
    monkeypatch, tmp_path, capsys
):
    """A checkpoint that cannot be read is not something to approve replacing."""
    from daecore.backup.checkpoint.contracts import CheckpointError

    restored: list[object] = []
    _engine_stub(
        monkeypatch, restore_explicit=lambda *a, **k: restored.append(a) or None
    )

    def _unreadable(*_args, **_kwargs):
        raise CheckpointError("manifest digest does not match")

    monkeypatch.setattr(backup_commands, "_restore_review", _unreadable)

    rc = backup_commands.cmd_restore(_restore_args(tmp_path))

    out = capsys.readouterr().out
    assert rc == exit_codes.FAILED
    assert restored == []
    assert "Checkpoint unreadable" in out
    assert "manifest digest does not match" in out
    assert closing_verdicts(out) == ["Restore did not finish — Nothing was replaced"]


def test_restore_filesystem_refusal_points_to_relocation(monkeypatch, tmp_path, capsys):
    from daecore.storage.database import StoreFsUnsafeError

    def _refuse(*_args, **_kwargs):
        raise StoreFsUnsafeError("rule=unc; remediation: relocate first")

    _engine_stub(monkeypatch, restore_explicit=_refuse)

    rc = backup_commands.cmd_restore(_restore_args(tmp_path))

    out = capsys.readouterr().out
    assert rc == exit_codes.FAILED
    assert "relocate first" in out
    assert "fix: daecore relocate" in out


def test_restore_checkpoint_error_is_a_designed_failure(monkeypatch, tmp_path, capsys):
    def _refuse(*_args, **_kwargs):
        raise BackupRestoreError("checkpoint manifest is not signed")

    _engine_stub(monkeypatch, restore_explicit=_refuse)

    rc = backup_commands.cmd_restore(_restore_args(tmp_path))

    out = capsys.readouterr().out
    assert rc == exit_codes.FAILED
    # Told once, on the row that failed, with its fix; the verdict says what stayed.
    assert out.count("checkpoint manifest is not signed") == 1
    assert "fix: daecore status" in out
    assert closing_verdicts(out) == ["Restore did not finish — The restore was rolled back or refused"]


def test_receipt_rendering_cannot_reopen_a_successful_checkpoint(monkeypatch, tmp_path, capsys):
    """The engine owns verification; displaying its completed result performs no I/O."""
    from daecore.backup.checkpoint import verify

    _engine_stub(monkeypatch, create_explicit=_checkpoint_result)
    monkeypatch.setattr(verify, 'load_manifest', lambda *_: pytest.fail('post-publication manifest read'))
    assert backup_commands.cmd_backup(_backup_args(tmp_path, json=True)) == exit_codes.OK
    payload = json.loads(capsys.readouterr().out)
    assert payload['ok'] and payload['artifact']['verification']['state'] == 'verified'
    assert payload['artifact']['identity'] == payload['manifest_digest']


def test_a_meta_only_checkpoint_reports_canonical_state_captured(
    monkeypatch, tmp_path, capsys
):
    """Zero project stores is not zero canonical state."""
    from daecore.backup.checkpoint.contracts import CheckpointResult

    meta_only = CheckpointResult(
        path=tmp_path / "backup",
        checkpoint_id="cp-test",
        created_at="2026-10-14T14:00:00+00:00",
        manifest_digest="a" * 64,
        source_digest="b" * 64,
        meta_included=True,
        project_count=0,
        record_count=0,
        key_envelope_count=0,
        empty=False,
    )
    _engine_stub(monkeypatch, create_explicit=lambda _p: meta_only)

    assert backup_commands.cmd_backup(_backup_args(tmp_path)) == exit_codes.OK

    assert "0 memory records and Daecore's health records" in capsys.readouterr().out
