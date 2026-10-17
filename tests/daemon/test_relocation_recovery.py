"""Home-relocation recovery drills: the pre-move backup is the evidence."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest

from daecore.daemon.relocation import (
    _relocation_identity_config,
    _write_retired_marker,
)
from daecore.daemon.relocation_recovery import (
    HOME_RELOCATION_RECOVERY_ADAPTER as ADAPTER,
)
from daecore.operations.context import current_operation_context
from daecore.operations.recovery_contracts import (
    OperationRecoveryError,
    OperationRecoveryRequest,
)

pytestmark = pytest.mark.usefixtures("isolated_home_profiles")


_JOURNAL_ID = "a1b2c3d4e5f60718293a4b5c6d7e8f90"


@pytest.fixture
def relocate_authority():
    """Admit the offline relocate operation with its exclusive fence."""
    from daecore.operations.admission import admit_operation
    from daecore.operations.context import activate_operation_context
    from daecore.operations.contract import Initiator
    from daecore.operations.lease import acquire_operation_admission_lease

    context = admit_operation(
        "daecore.cli.store.relocate.apply",
        initiator=Initiator.CLI,
    )
    lease = acquire_operation_admission_lease(exclusive=True)
    assert lease is not None
    context.bind_admission_lease(lease)
    context._set_offline_phase("rollback")
    try:
        with activate_operation_context(context):
            yield
    finally:
        context.close()


def _request():
    return OperationRecoveryRequest(
        operation_type="daecore.cli.store.relocate.apply",
        journal_kind="home-relocation-v1",
        journal_id=_JOURNAL_ID,
        manifest_hash="a" * 64,
        manifest_phase="cutover",
        frozen_identity_sha256="b" * 64,
    )


@pytest.fixture
def interrupted_move(tmp_path: Path):
    """A relocation crashed mid-move: source partially deleted, target holds
    a partial copy, and the retired-marked backup binds the journal."""
    source = tmp_path / "daecore-home"
    source.mkdir()
    (source / "memory").mkdir()
    (source / "memory" / "records.jsonl").write_text(
        '{"id": "r1"}\n',
        encoding="utf-8",
    )
    (source / "workspaces.toml").write_text("schema_version = 1\n", encoding="utf-8")

    backup = tmp_path / "daecore-home.backup-20260718T000000Z"
    from daecore.private_files import create_private_directory
    create_private_directory(backup)
    _write_retired_marker(
        backup,
        source,
        journal_id=_JOURNAL_ID,
        target=tmp_path / "new-home",
    )
    shutil.copytree(source, backup, dirs_exist_ok=True)

    # The crash: the cross-volume move copied workspaces.toml to the target and
    # already deleted it (and the index) from the source.
    target = tmp_path / "new-home"
    target.mkdir()
    shutil.copy2(source / "workspaces.toml", target / "workspaces.toml")
    (source / "workspaces.toml").unlink()

    return _relocation_identity_config(source), source, backup, target


class HomeRelocationRecoveryTests:
    @pytest.mark.skipif(os.name == 'nt', reason='POSIX runtime executable permissions')
    def test_rollback_restores_private_executables(self, interrupted_move, relocate_authority):
        import stat

        config, source, backup, _target = interrupted_move
        runtime = backup / 'runtime/bin'
        runtime.mkdir(parents=True)
        for name, mode in [('python', 0o700), ('settings', 0o600)]:
            (runtime / name).write_bytes(b'runtime payload')
            (runtime / name).chmod(mode)
        plan = ADAPTER.inspect(config, _request())
        ADAPTER.apply(config, plan, operation_context=current_operation_context())
        for name, mode in [('python', 0o700), ('settings', 0o600)]:
            path = source / 'runtime/bin' / name
            assert stat.S_IMODE(path.stat().st_mode) == mode
            assert path.read_bytes() == b'runtime payload'

    def test_rollback_refuses_a_subdirectory_redirected_after_inspection(
        self, interrupted_move, relocate_authority, tmp_path, monkeypatch,
    ):
        from daecore.daemon import relocation_recovery
        from daecore.tree_copy import copy_private_file

        config, source, backup, target = interrupted_move
        # Rollback walks the backup in sorted order; redirect while restoring a
        # file that comes before `memory/`, so the walk still has to cross it.
        (backup / 'daecore.toml').write_text('schema_version = 2\n', encoding='utf-8')
        outside = tmp_path / 'unrelated'
        outside.mkdir()
        plan = ADAPTER.inspect(config, _request())

        def copy_then_redirect(origin, destination):
            copy_private_file(origin, destination)
            if destination == source / 'daecore.toml':
                (source / 'memory').rename(source / 'saved-memory')
                if os.name == 'nt':
                    import _winapi
                    _winapi.CreateJunction(str(outside), str(source / 'memory'))
                else:
                    (source / 'memory').symlink_to(outside, target_is_directory=True)

        monkeypatch.setattr(relocation_recovery, 'copy_private_file', copy_then_redirect)
        with pytest.raises((OSError, RuntimeError)):
            ADAPTER.apply(config, plan, operation_context=current_operation_context())
        assert list(outside.iterdir()) == []
        assert (source / 'saved-memory/records.jsonl').read_bytes() == (backup / 'memory/records.jsonl').read_bytes()

    @pytest.mark.parametrize('damage', ['size', 'depth', 'integer'])
    def test_untrusted_backup_metadata_has_bounded_typed_refusal(self, interrupted_move, damage):
        from daecore.daemon.relocation_state import RELOCATION_BACKUP_METADATA_MAX_BYTES

        config, source, backup, target = interrupted_move
        marker = backup / 'daecore.retired.json'
        if damage == 'size':
            payload = json.loads(marker.read_bytes())
            payload['padding'] = 'x' * RELOCATION_BACKUP_METADATA_MAX_BYTES
            marker.write_text(json.dumps(payload), encoding='utf-8')
        elif damage == 'depth':
            marker.write_bytes(b'[' * 50000 + b']' * 50000)
        else:
            marker.write_bytes(b'{"n":' + b'9' * 5000 + b'}')
        before = marker.read_bytes()
        with pytest.raises(OperationRecoveryError):
            ADAPTER.inspect(config, _request())
        assert marker.read_bytes() == before
        assert source.is_dir() and target.is_dir()

    def test_backup_binding_uses_platform_path_identity(
        self,
        tmp_path: Path,
    ) -> None:
        source = tmp_path / "Daecore-Home"
        source.mkdir()
        backup = tmp_path / "Daecore-Home.backup-20260718T000000Z"
        backup.mkdir()
        recorded_source = Path(str(source).swapcase()) if os.name == "nt" else source
        _write_retired_marker(
            backup,
            recorded_source,
            journal_id=_JOURNAL_ID,
            target=tmp_path / "target",
        )

        plan = ADAPTER.inspect(_relocation_identity_config(source), _request())
        assert plan.disposition == "roll_back"
        assert plan.artifact_sha256

    def test_rollback_restores_missing_files_and_keeps_marker_out(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, source, backup, target = interrupted_move
        context = current_operation_context()
        request = _request()

        plan = ADAPTER.inspect(config, request)
        assert plan.disposition == "roll_back"
        assert plan.expected_identity_sha256 == request.frozen_identity_sha256

        again = ADAPTER.inspect(config, request)
        assert again.evidence_sha256 == plan.evidence_sha256

        ADAPTER.apply(config, plan, operation_context=context)
        assert (source / "workspaces.toml").read_text(encoding="utf-8") == ("schema_version = 1\n")
        assert (source / "memory" / "records.jsonl").is_file()
        assert not (source / "daecore.retired.json").exists()
        # The backup survives. The target is made explicitly inert before the
        # source is restored, then removed only after the finalize recheck.
        assert (backup / "daecore.retired.json").is_file()
        assert (target / "workspaces.toml").is_file()
        assert (target / "daecore.retired.json").is_file()

        post_apply = ADAPTER.inspect(config, request)
        assert post_apply.evidence_sha256 == plan.evidence_sha256

        ADAPTER.finalize(config, plan, operation_context=context)
        assert backup.is_dir()
        assert not target.exists()

    def test_apply_makes_target_inert_before_restoring_source(
        self,
        relocate_authority: None,
        interrupted_move,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from daecore.daemon.relocation_state import read_relocation_marker

        config, source, backup, target = interrupted_move
        plan = ADAPTER.inspect(config, _request())
        from daecore.daemon import relocation_recovery
        real_copy = relocation_recovery.copy_private_file
        restores = []

        def observe_copy(src, dest, *args, **kwargs):
            if Path(src).is_relative_to(backup) and Path(dest).is_relative_to(source):
                restores.append(Path(dest))
                marker = read_relocation_marker(target)
                assert marker is not None and marker.state == "residual"
            return real_copy(src, dest, *args, **kwargs)

        monkeypatch.setattr(relocation_recovery, "copy_private_file", observe_copy)
        ADAPTER.apply(config, plan, operation_context=current_operation_context())

        assert restores == [source / "workspaces.toml"]
        assert (source / "workspaces.toml").read_bytes() == (backup / "workspaces.toml").read_bytes()

    def test_recovery_preserves_extra_legacy_target_paths(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, source, _backup, target = interrupted_move
        (target / "extra.txt").write_text("operator data\n", encoding="utf-8")
        plan = ADAPTER.inspect(config, _request())
        ADAPTER.apply(
            config,
            plan,
            operation_context=current_operation_context(),
        )
        ADAPTER.finalize(
            config,
            plan,
            operation_context=current_operation_context(),
        )

        preserved = list(target.parent.glob(f".{target.name}.daecore-relocate-preserved-*"))
        assert len(preserved) == 1
        assert (preserved[0] / "extra.txt").read_text(encoding="utf-8") == "operator data\n"
        assert (source / "memory" / "records.jsonl").is_file()

    def test_recovery_inerts_and_removes_a_verified_activated_target(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        from daecore.daemon.relocation_state import (
            payload_tree_sha256,
            publish_final_receipt,
        )

        config, source, backup, target = interrupted_move
        shutil.rmtree(target)
        target.mkdir()
        for path in sorted(backup.rglob("*")):
            relative = path.relative_to(backup)
            if relative.parts[0] == "daecore.retired.json":
                continue
            destination = target / relative
            if path.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            elif path.is_file():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
        payload_sha256 = payload_tree_sha256(target)
        publish_final_receipt(
            target,
            source=source,
            target=target,
            journal_id=_JOURNAL_ID,
            payload_sha256=payload_sha256,
            set_env=False,
        )

        plan = ADAPTER.inspect(config, _request())
        ADAPTER.apply(
            config,
            plan,
            operation_context=current_operation_context(),
        )
        assert (target / "daecore.retired.json").is_file()
        ADAPTER.finalize(
            config,
            plan,
            operation_context=current_operation_context(),
        )
        assert not target.exists()

    def test_recovery_preserves_verified_target_bytes_missing_from_backup(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        from daecore.daemon.relocation_state import (
            payload_tree_sha256,
            publish_relocation_marker,
        )

        config, source, _backup, target = interrupted_move
        unique = target / "late-write.jsonl"
        unique_bytes = b'{"id":"late"}\n'
        unique.write_bytes(unique_bytes)
        publish_relocation_marker(
            target,
            source=source,
            target=target,
            journal_id=_JOURNAL_ID,
            state="verified",
            payload_sha256=payload_tree_sha256(target),
        )

        plan = ADAPTER.inspect(config, _request())
        ADAPTER.apply(
            config,
            plan,
            operation_context=current_operation_context(),
        )
        ADAPTER.finalize(
            config,
            plan,
            operation_context=current_operation_context(),
        )

        preserved = list(target.parent.glob(f".{target.name}.daecore-relocate-preserved-*"))
        assert len(preserved) == 1
        assert (preserved[0] / "late-write.jsonl").read_bytes() == unique_bytes
        assert (source / "memory" / "records.jsonl").is_file()
        assert not target.exists()

    def test_recovery_preserves_divergent_target_and_restores_backup(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, source, _backup, target = interrupted_move
        (target / "workspaces.toml").write_text("divergent\n", encoding="utf-8")

        plan = ADAPTER.inspect(config, _request())
        assert "preserv" in plan.reason
        assert target.name in plan.reason
        ADAPTER.apply(
            config,
            plan,
            operation_context=current_operation_context(),
        )
        ADAPTER.finalize(
            config,
            plan,
            operation_context=current_operation_context(),
        )

        preserved = list(target.parent.glob(f".{target.name}.daecore-relocate-preserved-*"))
        assert len(preserved) == 1
        assert (preserved[0] / "workspaces.toml").read_text(encoding="utf-8") == "divergent\n"
        assert (source / "workspaces.toml").read_text(encoding="utf-8") == "schema_version = 1\n"
        assert not target.exists()

    def test_recovery_preserves_a_target_with_a_corrupt_receipt(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, source, _backup, target = interrupted_move
        (target / "relocation.json").write_text("{", encoding="utf-8")

        plan = ADAPTER.inspect(config, _request())
        ADAPTER.apply(
            config,
            plan,
            operation_context=current_operation_context(),
        )
        ADAPTER.finalize(
            config,
            plan,
            operation_context=current_operation_context(),
        )

        preserved = list(target.parent.glob(f".{target.name}.daecore-relocate-preserved-*"))
        assert len(preserved) == 1
        assert (preserved[0] / "relocation.json").read_text(encoding="utf-8") == "{"
        assert (source / "workspaces.toml").is_file()

    @pytest.mark.parametrize("marked", [False, True])
    def test_recovery_preserves_a_target_with_an_unsealed_receipt(
        self,
        relocate_authority: None,
        interrupted_move,
        marked: bool,
    ) -> None:
        from daecore.daemon.relocation_state import payload_tree_sha256, publish_relocation_marker

        config, source, _backup, target = interrupted_move
        # The receipt names this exact move and the payload is a subset of the
        # backup, so only the missing seal decides that the target is kept.
        receipt = json.dumps({"source": str(source), "target": str(target)})
        (target / "relocation.json").write_text(receipt, encoding="utf-8")
        if marked:
            publish_relocation_marker(
                target, source=source, target=target, journal_id=_JOURNAL_ID,
                state="verified", payload_sha256=payload_tree_sha256(target),
            )

        plan = ADAPTER.inspect(config, _request())
        ADAPTER.apply(config, plan, operation_context=current_operation_context())
        ADAPTER.finalize(config, plan, operation_context=current_operation_context())

        preserved = list(target.parent.glob(f".{target.name}.daecore-relocate-preserved-*"))
        assert len(preserved) == 1
        assert (preserved[0] / "relocation.json").read_text(encoding="utf-8") == receipt
        assert (source / "workspaces.toml").read_text(encoding="utf-8") == "schema_version = 1\n"

    def test_recovery_removes_empty_markerless_staging_and_restores_source(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        from daecore.daemon.relocation_state import relocation_staging_path

        config, source, _backup, target = interrupted_move
        shutil.rmtree(target)
        staging = relocation_staging_path(target)
        staging.mkdir()

        plan = ADAPTER.inspect(config, _request())
        ADAPTER.apply(
            config,
            plan,
            operation_context=current_operation_context(),
        )
        ADAPTER.finalize(
            config,
            plan,
            operation_context=current_operation_context(),
        )

        assert not staging.exists()
        assert (source / "workspaces.toml").is_file()

    def test_recovery_reactivates_source_marked_before_same_volume_rename(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        from daecore.daemon.relocation_state import publish_relocation_marker

        config, source, backup, target = interrupted_move
        shutil.rmtree(target)
        shutil.copy2(backup / "workspaces.toml", source / "workspaces.toml")
        publish_relocation_marker(
            source,
            source=source,
            target=target,
            journal_id=_JOURNAL_ID,
            state="copying",
            payload_sha256=None,
            reason="relocate-staging",
        )

        plan = ADAPTER.inspect(config, _request())
        ADAPTER.apply(
            config,
            plan,
            operation_context=current_operation_context(),
        )
        ADAPTER.finalize(
            config,
            plan,
            operation_context=current_operation_context(),
        )

        assert not (source / "daecore.retired.json").exists()
        assert (source / "memory" / "records.jsonl").is_file()

    def test_apply_never_overwrites_a_file_still_present_in_source(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, source, _backup, _target = interrupted_move
        context = current_operation_context()
        plan = ADAPTER.inspect(config, _request())

        before = (source / "memory" / "records.jsonl").read_bytes()
        ADAPTER.apply(config, plan, operation_context=context)
        assert (source / "memory" / "records.jsonl").read_bytes() == before

    def test_apply_refuses_a_divergent_file_still_present_in_source(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, source, _backup, _target = interrupted_move
        context = current_operation_context()
        plan = ADAPTER.inspect(config, _request())
        records = source / "memory" / "records.jsonl"
        records.write_text('{"id": "unexpected"}\n', encoding="utf-8")

        with pytest.raises(OperationRecoveryError, match="conflicts"):
            ADAPTER.apply(config, plan, operation_context=context)

    def test_retry_keeps_live_process_files_and_the_sealed_predecessors(
        self, relocate_authority, interrupted_move,
    ) -> None:
        config, source, backup, _target = interrupted_move
        names = ('daemon.lock', 'daemon_events.jsonl', 'daemon_events.jsonl.1',
                 'command-history.jsonl', 'command-history.jsonl.1')
        for name in names:
            (backup / name).write_bytes(b'before relocation')
            (source / name).write_bytes(b'current recovery')
        (backup / 'daemon_events.jsonl.2').write_bytes(b'older diagnostics')
        plan = ADAPTER.inspect(config, _request())

        ADAPTER.apply(config, plan, operation_context=current_operation_context())

        for name in names:
            assert (source / name).read_bytes() == b'current recovery'
            assert (backup / name).read_bytes() == b'before relocation'
        assert (source / 'daemon_events.jsonl.2').read_bytes() == b'older diagnostics'

    def test_a_recovering_commands_own_record_never_conflicts_with_the_backup(
        self, relocate_authority, interrupted_move, monkeypatch,
    ) -> None:
        # Guards the keep list: every home-root file a command's start record
        # writes changes again while recovery runs, so rollback must keep it live.
        from daecore.operations.trace import emit_operation_event

        config, source, backup, _target = interrupted_move
        monkeypatch.setenv('DAECORE_HOME', str(source))
        context = current_operation_context()
        before = set(source.rglob('*'))
        emit_operation_event('operation.started', context)
        written = [path for path in source.rglob('*') if path.is_file() and path not in before]
        assert {'daemon_events.jsonl', 'command-history.jsonl'} <= {path.name for path in written}
        for path in written:
            shutil.copy2(path, backup / path.relative_to(source))
        emit_operation_event('operation.started', context)
        plan = ADAPTER.inspect(config, _request())

        ADAPTER.apply(config, plan, operation_context=context)

    def test_retry_refuses_a_directory_disguised_as_the_process_lock(
        self, relocate_authority, interrupted_move,
    ) -> None:
        config, _source, backup, _target = interrupted_move
        (backup / 'daemon.lock').mkdir()
        (backup / 'daemon.lock' / 'payload').write_bytes(b'must not be silently discarded')
        plan = ADAPTER.inspect(config, _request())

        with pytest.raises(OperationRecoveryError, match='process lock'):
            ADAPTER.apply(config, plan, operation_context=current_operation_context())

    def test_snapshot_digest_binds_empty_directories(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, _source, backup, _target = interrupted_move
        empty = backup / "empty-state"
        empty.mkdir()
        before = ADAPTER.inspect(config, _request())

        empty.rmdir()
        after = ADAPTER.inspect(config, _request())

        assert after.artifact_sha256 != before.artifact_sha256

    def test_apply_restores_a_directory_symlink_without_following_it(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, source, backup, _target = interrupted_move
        runtime = backup / "runtime"
        target = runtime / "runtime-1"
        target.mkdir(parents=True)
        link = runtime / "current"
        try:
            os.symlink("runtime-1", link, target_is_directory=True)
        except (NotImplementedError, OSError):
            pytest.skip("directory symlinks are unavailable on this host")

        plan = ADAPTER.inspect(config, _request())
        ADAPTER.apply(
            config,
            plan,
            operation_context=current_operation_context(),
        )

        restored = source / "runtime" / "current"
        assert restored.is_symlink()
        assert os.readlink(restored) == os.readlink(link)

    def test_inspect_refuses_without_exactly_one_bound_backup(
        self,
        relocate_authority: None,
        interrupted_move,
        tmp_path: Path,
    ) -> None:
        config, source, backup, _target = interrupted_move

        twin = tmp_path / "daecore-home.backup-20260718T000001Z"
        shutil.copytree(backup, twin)
        with pytest.raises(OperationRecoveryError, match="exactly one"):
            ADAPTER.inspect(config, _request())

        shutil.rmtree(twin)
        shutil.rmtree(backup)
        with pytest.raises(OperationRecoveryError, match="exactly one"):
            ADAPTER.inspect(config, _request())

    def test_inspect_ignores_a_backup_bound_to_another_journal(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        _config, source, backup, _target = interrupted_move
        marker = backup / "daecore.retired.json"
        payload = json.loads(marker.read_text(encoding="utf-8"))
        payload["journal_id"] = "f" * 32
        marker.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(OperationRecoveryError, match="exactly one"):
            ADAPTER.inspect(
                _relocation_identity_config(source),
                _request(),
            )

    def test_inspect_refuses_a_symlinked_backup_root(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, _source, backup, _target = interrupted_move
        real = backup.with_name(backup.name + "-real")
        backup.rename(real)
        try:
            os.symlink(real.name, backup, target_is_directory=True)
        except (NotImplementedError, OSError):
            real.rename(backup)
            pytest.skip("directory symlinks are unavailable on this host")

        with pytest.raises(OperationRecoveryError, match="real directory"):
            ADAPTER.inspect(config, _request())

    def test_recovery_config_resolves_source_through_the_target_marker(
        self,
        interrupted_move,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A sealed target receipt resolves the journal-bound source home."""
        from daecore.daemon.relocation_state import (
            payload_tree_sha256,
            publish_final_receipt,
        )
        from daecore.operations.recovery import operation_recovery_config

        _config, source, _backup, target = interrupted_move
        publish_final_receipt(
            target,
            source=source,
            target=target,
            journal_id=_JOURNAL_ID,
            payload_sha256=payload_tree_sha256(target),
            set_env=False,
        )
        monkeypatch.setenv("DAECORE_HOME", str(target))
        config = operation_recovery_config(
            operation_type="daecore.cli.store.relocate.apply",
            journal_kind="home-relocation-v1",
            journal_id=_JOURNAL_ID,
        )
        assert config.repo_root == source

        monkeypatch.setenv("DAECORE_HOME", str(source))
        config = operation_recovery_config(
            operation_type="daecore.cli.store.relocate.apply",
            journal_kind="home-relocation-v1",
            journal_id=_JOURNAL_ID,
        )
        assert config.repo_root == source

    def test_recovery_config_refuses_an_unsealed_target_receipt(
        self,
        interrupted_move,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from daecore.operations.recovery import operation_recovery_config

        _config, source, _backup, target = interrupted_move
        (target / "relocation.json").write_text(
            json.dumps({"source": str(source), "target": str(target)}),
            encoding="utf-8",
        )
        monkeypatch.setenv("DAECORE_HOME", str(target))

        with pytest.raises(OperationRecoveryError, match="identity evidence is invalid"):
            operation_recovery_config(
                operation_type="daecore.cli.store.relocate.apply",
                journal_kind="home-relocation-v1",
                journal_id=_JOURNAL_ID,
            )

    @pytest.mark.parametrize('evidence', ['valid', 'corrupt', 'other-home', 'ambiguous'])
    def test_preserved_locator_is_bound_before_rebinding_the_process_home(
        self, interrupted_move, monkeypatch, evidence,
    ) -> None:
        from daecore.daemon.relocation_state import payload_tree_sha256, publish_final_receipt

        _config, source, _backup, target = interrupted_move
        publish_final_receipt(
            target, source=source, target=target, journal_id=_JOURNAL_ID,
            payload_sha256=payload_tree_sha256(target), set_env=False,
        )
        preserved = target.with_name(f'.{target.name}.daecore-relocate-preserved-{_JOURNAL_ID}-target')
        target.rename(preserved)
        if evidence == 'corrupt':
            (preserved / 'relocation.json').write_bytes(b'not a receipt')
        elif evidence == 'other-home':
            publish_final_receipt(
                preserved, source=source, target=target.with_name('unrelated'),
                journal_id=_JOURNAL_ID, payload_sha256=payload_tree_sha256(preserved), set_env=False,
            )
        elif evidence == 'ambiguous':
            target.mkdir()
            publish_final_receipt(
                target, source=source.with_name('another-source'), target=target,
                journal_id=_JOURNAL_ID, payload_sha256=payload_tree_sha256(target), set_env=False,
            )
        monkeypatch.setenv('DAECORE_HOME', str(target))

        if evidence == 'valid':
            assert ADAPTER.recovery_config(_JOURNAL_ID).repo_root == source
            assert os.environ['DAECORE_HOME'] == str(source)
            assert not target.exists()
        else:
            with pytest.raises(OperationRecoveryError):
                ADAPTER.recovery_config(_JOURNAL_ID)
            assert os.environ['DAECORE_HOME'] == str(target)

    def test_apply_refuses_a_backup_changed_after_adjudication(
        self,
        relocate_authority: None,
        interrupted_move,
    ) -> None:
        config, source, backup, _target = interrupted_move
        context = current_operation_context()
        plan = ADAPTER.inspect(config, _request())

        (backup / "memory" / "records.jsonl").write_text(
            '{"id": "tampered"}\n',
            encoding="utf-8",
        )
        with pytest.raises(OperationRecoveryError, match="changed after"):
            ADAPTER.apply(config, plan, operation_context=context)
        assert not (source / "workspaces.toml").exists()
