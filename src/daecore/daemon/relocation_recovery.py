"""The crash-recovery adapter for interrupted home relocations."""
from __future__ import annotations

import filecmp
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from daecore.daemon.relocation_state import (
    RelocationStateError,
    classify_relocation_residual,
    normalize_relocation_path,
    payload_tree_sha256,
    publish_relocation_marker,
    read_final_receipt,
    read_relocation_backup_marker,
    read_relocation_marker,
    read_relocation_metadata,
    relocation_paths_equal,
    relocation_staging_path,
    remove_relocation_residual,
)
from daecore.private_files import control_directory, create_private_directory
from daecore.tree_copy import copy_private_file


def _journal_bound_backups(source: Path, journal_id: str) -> list[Path]:
    """Backups next to ``source`` whose retired marker binds this journal."""
    matches: list[Path] = []
    for candidate in sorted(source.parent.glob(f"{source.name}.backup-*")):
        marker = candidate / "daecore.retired.json"
        if not candidate.is_dir() or not marker.is_file():
            continue
        try:
            payload = read_relocation_backup_marker(candidate)
        except RelocationStateError:
            continue
        if (
            isinstance(payload, dict)
            and payload.get("reason") == "relocate-backup"
            and payload.get("journal_id") == journal_id
            and isinstance(payload.get("source"), str)
            and relocation_paths_equal(payload["source"], source)
        ):
            matches.append(candidate)
    return matches


@dataclass(frozen=True)
class _RelocationRecoveryTarget:
    location: str
    path: Path | None
    payload_sha256: str | None
    needs_inert_marker: bool
    preserve: bool = False

    def evidence_dict(self) -> dict[str, object]:
        return {
            "location": self.location,
            "payload_sha256": self.payload_sha256,
            "disposition": (
                "absent" if self.path is None else "preserve" if self.preserve else "remove"
            ),
        }


def _relocation_preserved_path(target: Path, journal_id: str, location: str) -> Path:
    return target.parent / (f".{target.name}.daecore-relocate-preserved-{journal_id}-{location}")


def _backup_relocation_target(
    backup: Path,
    *,
    source: Path,
    journal_id: str,
) -> Path:
    from daecore.operations.recovery_contracts import OperationRecoveryError

    try:
        value = read_relocation_backup_marker(backup)
    except RelocationStateError as exc:
        raise OperationRecoveryError("relocation recovery backup marker is unreadable") from exc
    target = value.get("target") if isinstance(value, dict) else None
    if (
        not isinstance(value, dict)
        or value.get("reason") != "relocate-backup"
        or not isinstance(value.get("source"), str)
        or not relocation_paths_equal(value["source"], source)
        or value.get("journal_id") != journal_id
        or not isinstance(target, str)
        or not target
    ):
        raise OperationRecoveryError("relocation recovery backup marker is invalid")
    return normalize_relocation_path(Path(target))


def _legacy_receipt_matches(target: Path, source: Path) -> bool:
    """Validate an older unsealed relocation receipt when one is present."""
    from daecore.operations.recovery_contracts import OperationRecoveryError

    path = target / "relocation.json"
    try:
        value = read_relocation_metadata(path, label='relocation target receipt')
    except RelocationStateError as exc:
        raise OperationRecoveryError("relocation target receipt is corrupt") from exc
    if value is None:
        return False
    if value.get("schema_version") == 1:
        return False
    if (
        not isinstance(value.get("source"), str)
        or not isinstance(value.get("target"), str)
        or not relocation_paths_equal(value["source"], source)
        or not relocation_paths_equal(value["target"], target)
    ):
        raise OperationRecoveryError("legacy relocation target receipt belongs to another move")
    return True


def _target_payload_is_subset_of_backup(
    backup: Path,
    target_path: Path,
    *,
    error,
) -> bool:
    from daecore.operations.rollback_snapshot import tree_snapshot_entries

    excluded = {"daecore.retired.json", "relocation.json"}
    backup_entries = {
        entry.relative_path: entry
        for entry in tree_snapshot_entries(
            backup,
            label="relocation backup payload",
            error=error,
            excluded_relative_paths=excluded,
            allow_empty=True,
        )
    }
    target_entries = tree_snapshot_entries(
        target_path,
        label="relocation target payload",
        error=error,
        excluded_relative_paths=excluded,
        allow_empty=True,
    )
    return all(backup_entries.get(entry.relative_path) == entry for entry in target_entries)


def _recovery_target_state(
    backup: Path,
    *,
    source: Path,
    journal_id: str,
) -> _RelocationRecoveryTarget:
    from daecore.operations.recovery_contracts import OperationRecoveryError

    target = _backup_relocation_target(
        backup,
        source=source,
        journal_id=journal_id,
    )
    staging = relocation_staging_path(target)
    present: list[tuple[str, Path, bool]] = []
    for location, path in (("staging", staging), ("target", target)):
        preserved = _relocation_preserved_path(target, journal_id, location)
        original_present = os.path.lexists(path)
        preserved_present = os.path.lexists(preserved)
        if original_present and preserved_present:
            raise OperationRecoveryError(
                f"relocation recovery found both live and preserved {location} state"
            )
        if original_present:
            present.append((location, path, False))
        elif preserved_present:
            present.append((location, preserved, True))
    if len(present) > 1:
        raise OperationRecoveryError("relocation recovery found multiple target-side copies")
    if not present:
        return _RelocationRecoveryTarget("absent", None, None, False)

    location, path, already_preserved = present[0]
    if already_preserved:
        return _RelocationRecoveryTarget(
            location,
            path,
            None,
            False,
            preserve=True,
        )
    if path.is_symlink() or path.is_junction() or not path.is_dir():
        return _RelocationRecoveryTarget(
            location,
            path,
            None,
            False,
            preserve=True,
        )

    try:
        marker = read_relocation_marker(path)
        payload_sha256 = payload_tree_sha256(path)
        payload_subset = _target_payload_is_subset_of_backup(
            backup,
            path,
            error=OperationRecoveryError,
        )
    except (OperationRecoveryError, RelocationStateError, OSError):
        return _RelocationRecoveryTarget(
            location,
            path,
            None,
            False,
            preserve=True,
        )

    if marker is not None:
        if (
            not relocation_paths_equal(marker.source, source)
            or not relocation_paths_equal(marker.target, target)
            or marker.journal_id != journal_id
        ):
            raise OperationRecoveryError("relocation target marker belongs to another operation")
        if marker.payload_sha256 is not None and marker.payload_sha256 != payload_sha256:
            return _RelocationRecoveryTarget(
                location,
                path,
                None,
                False,
                preserve=True,
            )
        receipt_path = path / "relocation.json"
        if receipt_path.exists():
            try:
                value = read_relocation_metadata(receipt_path, label='relocation target receipt')
            except RelocationStateError:
                return _RelocationRecoveryTarget(
                    location,
                    path,
                    None,
                    False,
                    preserve=True,
                )
            if isinstance(value, dict) and value.get("schema_version") == 1:
                try:
                    receipt = read_final_receipt(path)
                except RelocationStateError:
                    return _RelocationRecoveryTarget(
                        location,
                        path,
                        None,
                        False,
                        preserve=True,
                    )
                if receipt is None or (
                    not relocation_paths_equal(receipt.source, source)
                    or not relocation_paths_equal(receipt.target, target)
                    or receipt.journal_id != journal_id
                    or receipt.payload_sha256 != payload_sha256
                ):
                    return _RelocationRecoveryTarget(
                        location,
                        path,
                        None,
                        False,
                        preserve=True,
                    )
            else:
                try:
                    _legacy_receipt_matches(path, source)
                except OperationRecoveryError:
                    return _RelocationRecoveryTarget(
                        location,
                        path,
                        None,
                        False,
                        preserve=True,
                    )
        return _RelocationRecoveryTarget(
            location,
            path,
            payload_sha256 if payload_subset else None,
            False,
            preserve=not payload_subset,
        )

    receipt = None
    receipt_path = path / "relocation.json"
    if receipt_path.exists():
        try:
            value = read_relocation_metadata(receipt_path, label='relocation target receipt')
        except RelocationStateError:
            return _RelocationRecoveryTarget(
                location,
                path,
                None,
                False,
                preserve=True,
            )
        if isinstance(value, dict) and value.get("schema_version") == 1:
            try:
                receipt = read_final_receipt(path)
            except RelocationStateError:
                return _RelocationRecoveryTarget(
                    location,
                    path,
                    None,
                    False,
                    preserve=True,
                )
        else:
            try:
                _legacy_receipt_matches(path, source)
            except OperationRecoveryError:
                return _RelocationRecoveryTarget(
                    location,
                    path,
                    None,
                    False,
                    preserve=True,
                )

    if receipt is not None:
        if (
            not relocation_paths_equal(receipt.source, source)
            or not relocation_paths_equal(receipt.target, target)
            or receipt.journal_id != journal_id
            or receipt.payload_sha256 != payload_sha256
        ):
            return _RelocationRecoveryTarget(
                location,
                path,
                None,
                False,
                preserve=True,
            )
    return _RelocationRecoveryTarget(
        location,
        path,
        payload_sha256 if payload_subset else None,
        payload_subset,
        preserve=not payload_subset,
    )


def _relocation_recovery_artifact(
    backup: Path,
    *,
    source: Path,
    journal_id: str,
    rollback_family,
) -> tuple[str, _RelocationRecoveryTarget]:
    backup_sha256 = rollback_family.snapshot_sha256(backup)
    target_state = _recovery_target_state(
        backup,
        source=source,
        journal_id=journal_id,
    )
    encoded = json.dumps(
        {
            "schema_version": 1,
            "backup_sha256": backup_sha256,
            "target": target_state.evidence_dict(),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest(), target_state


def _restore_backup_if_absent(backup: Path, source: Path) -> None:
    """Restore missing backup paths and refuse any divergent survivor.

    The fence barred writers between the identity freeze and the backup
    copy. A path present on both sides must therefore still match exactly;
    silently retaining different payload would reopen an unproved state. The
    retired marker must not travel into the live home. Recovery itself owns
    the current daemon lock and appends/rotates its diagnostic log and command
    record; preserve those live process files. Their old bytes remain in the
    sealed backup.
    """
    from daecore.observability.event_log import DAEMON_EVENTS_FILENAME
    from daecore.observability.operation_status import COMMAND_HISTORY_FILENAME
    from daecore.observability.rotate import rotated_log_paths

    current_diagnostics = {
        *rotated_log_paths(source / DAEMON_EVENTS_FILENAME),
        *rotated_log_paths(source / COMMAND_HISTORY_FILENAME),
    }
    for path in sorted(backup.rglob("*")):
        relative = path.relative_to(backup)
        if relative == Path("daecore.retired.json"):
            continue
        destination = source / relative
        destination_present = os.path.lexists(destination)
        if relative == Path("daemon.lock"):
            # The current recovery owner acquired and released daemon.lock;
            # its process identity must never be restored from the backup.
            if (
                path.is_symlink() or not path.is_file()
                or (destination_present and (destination.is_symlink() or not destination.is_file()))
            ):
                raise RuntimeError("relocation recovery process lock is not a regular file")
            continue
        if path.is_symlink():
            target = os.readlink(path)
            if destination_present:
                if not destination.is_symlink() or os.readlink(destination) != target:
                    raise RuntimeError(
                        f"relocation recovery path conflicts with the sealed backup: {relative}"
                    )
                continue
            with control_directory(destination.parent, trusted=True) as parent:
                os.symlink(target, destination if parent is None else destination.name, dir_fd=parent,
                           target_is_directory=bool(getattr(path.lstat(), 'st_file_attributes', 0) & 0x10))
            continue
        if path.is_dir():
            if destination_present:
                if destination.is_symlink() or not destination.is_dir():
                    raise RuntimeError(
                        f"relocation recovery path conflicts with the sealed backup: {relative}"
                    )
                with control_directory(destination, trusted=True):
                    pass
                continue
            create_private_directory(destination)
            continue
        if not path.is_file():
            raise RuntimeError(
                f"relocation recovery snapshot contains an unsupported path: {relative}"
            )
        if destination_present:
            if (
                destination.is_symlink()
                or not destination.is_file()
                or (
                    destination not in current_diagnostics
                    and not filecmp.cmp(path, destination, shallow=False)
                )
            ):
                raise RuntimeError(
                    f"relocation recovery path conflicts with the sealed backup: {relative}"
                )
            continue
        copy_private_file(path, destination)


def _reactivate_restored_source(
    source: Path,
    *,
    target: Path,
    journal_id: str,
) -> None:
    """Remove only the exact relocation marker owned by this rollback."""
    marker = source / "daecore.retired.json"
    if not marker.exists():
        return
    record = read_relocation_marker(source)
    if (
        record is None
        or record.journal_id != journal_id
        or not relocation_paths_equal(record.source, source)
        or not relocation_paths_equal(record.target, target)
    ):
        raise RuntimeError("relocation recovery source marker belongs to another operation")
    from daecore.storage.database import invalidate_path

    marker.unlink()
    invalidate_path(source)


class _HomeRelocationRecoveryAdapter:
    """Restore the journal-bound pre-move backup of an interrupted relocate.

    A crash mid-move leaves the current home matching neither the frozen
    pre-move nor the selected post-move identity. The pre-move backup and
    exact target-side payload are the durable evidence. Apply makes any
    surviving target inert before restoring the source; finalize rechecks
    both artifacts and removes the owned residual before reopening.
    """

    @staticmethod
    def _rollback_family():
        from daecore.operations.recovery_contracts import OperationRecoveryError
        from daecore.operations.rollback_snapshot import RollbackSnapshotFamily

        return RollbackSnapshotFamily(
            label="relocation",
            operation_type="daecore.cli.store.relocate.apply",
            error=OperationRecoveryError,
        )

    @staticmethod
    def requires_journal_recovery(
        request, *, selected_identity_sha256: str | None,
        recovery_started_fenced: bool, journal_recovery_started: bool,
    ) -> bool:
        # Before cutover, no home/profile mutation was authorized. Later, a
        # matching data identity cannot prove external activation or cleanup.
        if request.manifest_phase == 'fenced':
            return False
        # A pre-cutover cancellation can die while verifying/reopening the
        # unchanged source. Relocation's identity binds its home paths, so a
        # forward move always selects a different identity. A rollback can
        # select the source too, but its persisted journal adoption rules out
        # this shortcut until external settings and residue have converged.
        # Adoption itself can die before selecting the unchanged source;
        # its sealed prior FENCED phase preserves that cancellation proof.
        cancelled = (
            request.manifest_phase in {'verifying', 'reopening', 'recovery_required'}
            and (
                selected_identity_sha256 == request.frozen_identity_sha256
                or (selected_identity_sha256 is None and recovery_started_fenced)
            )
            and not journal_recovery_started
        )
        return not cancelled

    @staticmethod
    def recovery_config(journal_id: str):
        """Reconstruct the source-home identity without CLI-layer help."""
        from daecore.operations.recovery_contracts import OperationRecoveryError
        from daecore.paths import home as daecore_home

        current = daecore_home()
        candidates = [current]
        records = []
        preserved_locator = False
        try:
            # Rollback may already have preserved the destination under its
            # deterministic journal-owned name. Its sealed receipt still
            # locates the source, even after the original path has vanished.
            for location in (
                current,
                _relocation_preserved_path(current, journal_id, 'target'),
                _relocation_preserved_path(current, journal_id, 'staging'),
            ):
                if location != current and location.is_symlink():
                    continue
                for record in (read_final_receipt(location), read_relocation_marker(location)):
                    if record is None or record.journal_id != journal_id:
                        continue
                    if not (
                        relocation_paths_equal(record.target, current)
                        or (location == current and relocation_paths_equal(record.source, current))
                    ):
                        raise OperationRecoveryError('relocation recovery locator belongs to another home')
                    records.append(record)
                    preserved_locator = preserved_locator or location != current
        except RelocationStateError as exc:
            raise OperationRecoveryError(
                "relocation recovery identity evidence is invalid"
            ) from exc
        sources = {
            normalize_relocation_path(Path(record.source))
            for record in records
            if record.journal_id == journal_id
        }
        if len(sources) > 1:
            raise OperationRecoveryError(
                "relocation recovery identity evidence names multiple source homes"
            )
        candidates.extend(sources)
        root = next(
            (
                candidate
                for candidate in candidates
                if _journal_bound_backups(candidate, journal_id)
            ),
            current,
        )
        root = normalize_relocation_path(root)
        if preserved_locator and root != current:
            # The destination has already been retired by an earlier rollback.
            # Bind before admission/event writers or a local daemon lock can
            # recreate it. The durable maintenance barrier still bars content.
            os.environ['DAECORE_HOME'] = str(root)
        return SimpleNamespace(
            repo_root=root,
            memory_root=root / "memory",
            index_path=root / "index.db",
        )

    @staticmethod
    def _bound_backup(config, request) -> Path:
        from daecore.operations.recovery_contracts import OperationRecoveryError

        source_root = getattr(config, "repo_root", None)
        if source_root is None:
            raise OperationRecoveryError(
                "relocation recovery requires the relocation identity config"
            )
        source = Path(source_root)
        backups = _journal_bound_backups(source, request.journal_id)
        if len(backups) != 1:
            raise OperationRecoveryError(
                "relocation recovery requires exactly one journal-bound "
                f"pre-move backup next to {source}; found {len(backups)} — "
                "restore the pre-move backup manually if the marker was lost"
            )
        return backups[0]

    @classmethod
    def inspect(cls, config, request):
        from daecore.operations.recovery_contracts import (
            OperationRecoveryError,
            OperationRecoveryPlan,
        )

        if (
            request.operation_type != "daecore.cli.store.relocate.apply"
            or request.journal_kind != "home-relocation-v1"
        ):
            raise OperationRecoveryError("home relocation recovery lineage is invalid")
        backup = cls._bound_backup(config, request)
        source = Path(config.repo_root)
        artifact_sha256, target_state = _relocation_recovery_artifact(
            backup,
            source=source,
            journal_id=request.journal_id,
            rollback_family=cls._rollback_family(),
        )
        if target_state.preserve:
            target = _backup_relocation_target(
                backup,
                source=source,
                journal_id=request.journal_id,
            )
            preserved = _relocation_preserved_path(
                target,
                request.journal_id,
                target_state.location,
            )
            reason = (
                "target-side state not represented by the sealed backup will "
                f"be preserved at {preserved} before rollback"
            )
        else:
            reason = (
                "the journal-bound pre-move backup and target-side state prove "
                "one safe rollback to the sealed entry identity"
            )
        return OperationRecoveryPlan(
            request=request,
            disposition="roll_back",
            resume_phase="rollback",
            expected_identity_sha256=request.frozen_identity_sha256,
            artifact_sha256=artifact_sha256,
            reason=reason,
        )

    @classmethod
    def apply(
        cls,
        config,
        plan,
        *,
        operation_context,
        recovery_fence=None,
    ) -> None:
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery_contracts import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError(
                "home relocation recovery context belongs to another operation"
            )
        try:
            operation_context.require(Authority.CONFIGURATION, Effect.REPLACE)
            operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
            operation_context.require(
                Authority.RECOVERY_ARTIFACT,
                Effect.MUTATE,
            )
            backup = cls._bound_backup(config, plan.request)
            source = Path(config.repo_root)
            target = _backup_relocation_target(
                backup,
                source=source,
                journal_id=plan.request.journal_id,
            )
            artifact_sha256, target_state = _relocation_recovery_artifact(
                backup,
                source=source,
                journal_id=plan.request.journal_id,
                rollback_family=cls._rollback_family(),
            )
            if artifact_sha256 != plan.artifact_sha256:
                raise OperationRecoveryError(
                    "the relocation recovery evidence changed after adjudication"
                )
            from daecore import home_activation

            try:
                marker = read_relocation_backup_marker(backup)
            except RelocationStateError as exc:
                raise OperationRecoveryError('relocation recovery backup marker is unreadable') from exc
            if marker is None:
                raise OperationRecoveryError('relocation recovery backup marker is missing')
            activation = (
                home_activation.activation_plan_from_payload(marker['activation'], target=target)
                if 'activation' in marker else None
            )
            if activation is None and home_activation.read_activation() == str(target):
                raise OperationRecoveryError('relocation backup lacks the original home activation evidence')
            if recovery_fence is not None:
                # Recovery can start from the activated destination. Its local
                # daemon.lock prevents moving that directory on Windows, just
                # as it does during forward relocation. External admission and
                # the durable recovery barrier still exclude every new writer.
                recovery_fence.release_home_local_daemon_lock()
            if target_state.preserve:
                if target_state.path is None:
                    raise OperationRecoveryError("relocation target evidence is incomplete")
                preserved = _relocation_preserved_path(
                    target,
                    plan.request.journal_id,
                    target_state.location,
                )
                if target_state.path != preserved:
                    if os.path.lexists(preserved):
                        raise OperationRecoveryError(
                            "relocation preserved-target path is already occupied"
                        )
                    os.replace(target_state.path, preserved)
            elif target_state.needs_inert_marker:
                if target_state.path is None or target_state.payload_sha256 is None:
                    raise OperationRecoveryError("relocation target evidence is incomplete")
                publish_relocation_marker(
                    target_state.path,
                    source=source,
                    target=target,
                    journal_id=plan.request.journal_id,
                    state="residual",
                    payload_sha256=target_state.payload_sha256,
                )
            if recovery_fence is not None:
                # Any later rollback failure emits events too. Rebind as soon
                # as the target is retired, before locks or profile writes.
                os.environ['DAECORE_HOME'] = str(source)
            with control_directory(source.parent, create=True, trusted=True):
                try:
                    create_private_directory(source)
                except FileExistsError:
                    with control_directory(source, trusted=True):
                        pass
            from daecore.memory.canonical.access_lock import store_access

            with store_access(source, operation="store relocate recovery"):
                _restore_backup_if_absent(backup, source)
                _reactivate_restored_source(
                    source,
                    target=target,
                    journal_id=plan.request.journal_id,
                )
            if activation is not None:
                operation_context.require(Authority.HOST_INTEGRATION, Effect.MUTATE)
                home_activation.restore_activation(activation)
        except (OperationAuthorityError, OSError, RuntimeError) as exc:
            raise OperationRecoveryError(
                f"home relocation rollback could not be applied: {exc}"
            ) from exc

    @classmethod
    def finalize(cls, config, plan, *, operation_context) -> None:
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery_contracts import OperationRecoveryError

        try:
            # The restored source has already passed identity verification.
            # Only sealed, inert destination residue may be discarded here.
            operation_context.require(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
            backup = cls._bound_backup(config, plan.request)
            source = Path(config.repo_root)
            artifact_sha256, target_state = _relocation_recovery_artifact(
                backup,
                source=source,
                journal_id=plan.request.journal_id,
                rollback_family=cls._rollback_family(),
            )
            if artifact_sha256 != plan.artifact_sha256:
                raise OperationRecoveryError(
                    "the relocation recovery evidence changed before finalize"
                )
            if target_state.path is not None and not target_state.preserve:
                target = _backup_relocation_target(
                    backup,
                    source=source,
                    journal_id=plan.request.journal_id,
                )
                residual = classify_relocation_residual(source, target, journal_id=plan.request.journal_id)
                if residual is None or residual.path != target_state.path:
                    raise OperationRecoveryError("relocation target is not inert at finalize")
                remove_relocation_residual(
                    residual,
                    source=source,
                    target=target,
                    journal_id=plan.request.journal_id,
                )
        except (OperationAuthorityError, OSError, RuntimeError) as exc:
            raise OperationRecoveryError(
                f"home relocation rollback could not be finalized: {exc}"
            ) from exc


HOME_RELOCATION_RECOVERY_ADAPTER = _HomeRelocationRecoveryAdapter()
