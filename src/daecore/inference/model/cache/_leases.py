"""Runtime protection and the lifetime of ownership evidence."""
from __future__ import annotations

import os
from pathlib import Path

from daecore import exception_text, paths
from daecore.relay_support.protocol import MODEL_REPAIR_COMMAND

from ._records import (
    ParsedLease,
    _absence_path,
    _bundle_record,
    _lease_path,
    _parse_lease,
    _read_absence,
    _runtime_path,
    _write_absence,
)
from ._storage import (
    _lease_files,
    _safe_file_remove,
)
from ._types import (
    ModelCacheScanError,
    RemovalRecorder,
    RuntimeTargets,
)


def _protected_runtime_paths(runtime_targets: RuntimeTargets) -> tuple[Path, ...]:
    paths = {_runtime_path(), *(Path(target).resolve() for target in runtime_targets())}
    return tuple(sorted(paths, key=lambda value: os.path.normcase(str(value))))


def _lease_lapsed(lease: ParsedLease, *, mandatory: set[Path], now: float, grace: float) -> bool:
    """Whether an unmanaged environment's lease stopped protecting bundles.

    Managed runtimes keep their leases while they exist, and the selected and
    rollback runtimes always do. Another environment, such as a development
    checkout, keeps its lease only while it loads models: it lapses once no
    load has renewed it for the full grace period."""
    from daecore import runtime_use

    return (lease.runtime_path not in mandatory
            and not runtime_use.is_managed_runtime_location(lease.runtime_path)
            and now - lease.recorded_at >= grace)


def _read_lease(runtime_path: Path) -> tuple[tuple[Path, str], ...] | None:
    parsed = _parse_lease(_lease_path(runtime_path))
    if parsed is None or parsed[0] != runtime_path.resolve():
        return None
    return parsed[1]


def _runtime_path_posture(path: Path) -> bool | None:
    """True when present, False when absent, None when unreadable."""
    try:
        path.stat()
    except FileNotFoundError:
        return False
    except OSError:
        return None
    return True


def _protect_bundle_entries(runtime_path, lease, protected, blockers):
    """Apply the same manifest proof to selected and independently owned runtimes."""
    for bundle_path, manifest in lease:
        record = _bundle_record(bundle_path)
        if record is None or record.manifest_sha256.lower() != manifest:
            blockers.append(
                f"runtime {runtime_path} references a missing or changed model bundle"
            )
            continue
        protected.add(bundle_path.resolve())


def _protection_state(runtime_targets: RuntimeTargets, *, now: float,
                      grace: float) -> tuple[set[Path], tuple[str, ...]]:
    protected: set[Path] = set()
    blockers: list[str] = []
    try:
        runtime_paths = _protected_runtime_paths(runtime_targets)
    except Exception as exc:  # noqa: BLE001 - ambiguity must block deletion
        return set(), (
            "runtime current/rollback state could not be read; model collection "
            f"is blocked ({exception_text.reason(exc)})",
        )
    mandatory = set(runtime_paths)
    for runtime_path in runtime_paths:
        lease = _read_lease(runtime_path)
        if lease is None:
            blockers.append(
                f"runtime {runtime_path} has no valid model lease; collection stays "
                f"paused. Run `{MODEL_REPAIR_COMMAND}` if this is the active "
                "runtime; an older rollback runtime remains protected until it "
                "is replaced"
            )
            continue
        _protect_bundle_entries(runtime_path, lease, protected, blockers)

    # A relocated model home may be shared by multiple Daecore installations.
    # Every still-existing runtime with a valid lease therefore protects its
    # bundles, even when it is not named by this installation's pointers.
    try:
        lease_files = _lease_files()
    except ModelCacheScanError as exc:
        blockers.append(str(exc))
        return protected, tuple(blockers)
    for lease_path in lease_files:
        parsed = _parse_lease(lease_path)
        if parsed is None:
            blockers.append(
                f"model lease is invalid or unreadable: {lease_path}; run "
                f"`{MODEL_REPAIR_COMMAND}` from each runtime sharing this model "
                "home, then remove this file only after confirming no installed "
                "runtime owns it"
            )
            continue
        runtime_path, lease = parsed.runtime_path, parsed.bundles
        if runtime_path in mandatory or _lease_lapsed(parsed, mandatory=mandatory, now=now, grace=grace):
            continue
        posture = _runtime_path_posture(runtime_path)
        if posture is None:
            blockers.append(
                f"leased runtime path could not be inspected: {runtime_path}"
            )
            continue
        # A valid lease remains ownership proof during a transiently absent
        # runtime. Collection records the first absence separately and removes
        # the lease only after absence itself survives the grace period.
        _protect_bundle_entries(runtime_path, lease, protected, blockers)
    return protected, tuple(blockers)


def _clear_stale_absence(absence: Path, lease_root: Path) -> str | None:
    """Remove absence evidence a runtime left before it reappeared; report a failure."""
    try:
        absence.stat()
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"could not inspect stale runtime-absence evidence {absence}: {exception_text.reason(exc)}"
    try:
        _safe_file_remove(absence, allowed_root=lease_root)
    except Exception as exc:  # noqa: BLE001 - stale evidence must block
        return f"could not clear stale runtime-absence evidence {absence}: {exception_text.reason(exc)}"
    return None


class _LeaseReconciliation:
    """Keep presence, absence timing and removal accounting in one pass."""

    def __init__(self, now: float, grace: float, record_removal: RemovalRecorder):
        self.now = now
        self.grace = grace
        self.record_removal = record_removal
        self.root = paths.models_home() / 'leases'
        self.deleted = self.removed_bytes = self.skipped = 0
        self.blockers: list[str] = []
        self.errors: list[str] = []

    def blocked(self, message: str) -> None:
        self.skipped += 1
        self.blockers.append(message)
        self.errors.append(message)

    def present(self, lease_path: Path, parsed: ParsedLease, mandatory: set[Path] | None) -> None:
        problem = _clear_stale_absence(_absence_path(lease_path), self.root)
        if problem is not None:
            self.blocked(problem)
            return
        if mandatory is None or not _lease_lapsed(parsed, mandatory=mandatory, now=self.now, grace=self.grace):
            return
        try:
            size = _safe_file_remove(lease_path, allowed_root=self.root)
        except Exception as exc:  # noqa: BLE001 - retain and continue
            self.skipped += 1
            self.errors.append(f'{lease_path}: {exception_text.reason(exc)}')
        else:
            self.deleted += 1
            self.removed_bytes += size
            self.record_removal('model_runtime_lease', lease_path, size,
                'the environment outside the managed runtime folder loaded no model for the full grace period')

    def absence_time(self, absence: Path, runtime_path: Path) -> float | None:
        try:
            observed = _read_absence(absence, runtime_path)
        except FileNotFoundError:
            observed = None
        except (OSError, ValueError) as exc:
            self.blocked(f'runtime-absence evidence is invalid or unreadable: {absence} ({exception_text.reason(exc)})')
            return None
        if observed is not None:
            return observed
        # No record, or another version's: the clock starts now, so cleanup only waits longer.
        try:
            _write_absence(absence, runtime_path, self.now)
        except Exception as exc:  # noqa: BLE001 - no clock means no deletion
            self.blocked(f'could not record absent runtime {runtime_path}: {exception_text.reason(exc)}')
        return None

    def absent(self, lease_path: Path, runtime_path: Path) -> None:
        absence = _absence_path(lease_path)
        first_absent = self.absence_time(absence, runtime_path)
        if first_absent is None or self.now - first_absent < self.grace:
            return
        try:
            _safe_file_remove(absence, allowed_root=self.root)
            size = _safe_file_remove(lease_path, allowed_root=self.root)
            self.deleted += 1
            self.removed_bytes += size
            self.record_removal('model_runtime_lease', lease_path, size,
                                'runtime remained absent for the full grace period')
        except Exception as exc:  # noqa: BLE001 - retain and continue
            self.skipped += 1
            self.errors.append(f'{lease_path}: {exception_text.reason(exc)}')


def _reconcile_absent_leases(
    lease_files: tuple[Path, ...], *, now: float, grace: float,
    record_removal: RemovalRecorder, runtime_targets: RuntimeTargets,
) -> tuple[int, int, int, tuple[str, ...], tuple[str, ...]]:
    """Age absence itself; lapse only unmanaged environments that stopped loading."""
    result = _LeaseReconciliation(now, grace, record_removal)
    try:
        mandatory = set(_protected_runtime_paths(runtime_targets))
    except Exception:  # noqa: BLE001 - an unreadable selection never lapses a lease
        mandatory = None
    for lease_path in lease_files:
        parsed = _parse_lease(lease_path)
        if parsed is None:
            continue
        posture = _runtime_path_posture(parsed.runtime_path)
        if posture is True:
            result.present(lease_path, parsed, mandatory)
        elif posture is False:
            result.absent(lease_path, parsed.runtime_path)
    return result.deleted, result.removed_bytes, result.skipped, tuple(result.blockers), tuple(result.errors)
