"""Runtime staging and recovery of recorded runtime/index pairs.

Normal update stages an inert candidate here, then synchronously dispatches its
versioned request to ``update_transaction``. The candidate owns the maintenance
fence, canonical checkpoint, data convergence, decision, and reopening.

The schema-4 journal and paired completion below remain the recovery owner for
predecessor installations that already recorded a pending runtime/index pair.
Normal updates create no new schema-4 transition. These recorded predecessor
states must be resolved before starting the candidate-owned protocol; malformed
journals or unrelated pointer states preserve evidence and refuse recovery.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import json
import os
import re
import stat
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

from packaging.version import InvalidVersion, Version

from daecore import paths
from daecore._atomic_file import atomic_write_bytes
from daecore.operations.contract import Authority, Effect
from daecore.work import sync_parent

JOURNAL_FILENAME = "runtime-activation.json"
_JOURNAL_SCHEMA = 4
_PHASES = ("runtime-flip", "pair-activation")
_STATUSES = ("activating", "restoring")
_JOURNAL_KEYS = frozenset({
    "schema",
    "phase",
    "status",
    "owner_pid",
    "daemon_was_running",
    "relay_replacement_started",
    "old_runtime_target",
    "old_runtime_executable",
    "new_runtime_target",
    "index_base",
    "old_index_target",
    "new_index_target",
    "new_record",
    "previous_record",
    "new_update_state",
    "previous_update_state",
    "previous_pending_update_state",
    "created_at",
})

_DAEMON_DOWN_ATTEMPTS = 20
_DAEMON_DOWN_INTERVAL_SEC = 0.1
# A loopback connect answers at once either way; the short probe keeps the
# whole wait inside its ~2 s budget when a listener lingers.
_DAEMON_DOWN_TCP_PROBE_SEC = 0.5

#: Distinguishes "no source-change check requested" from an explicit ``None``
#: nonce, which means the served index carries no change marker and must
#: refuse a pair activation rather than skip the staleness proof.
_NO_SOURCE_REBUILD_NONCE: object = object()


class ActivationError(RuntimeError):
    """A transition journal or recovery invariant refused to proceed."""


#: Every authority a runtime/index pair move exercises: the runtime pointer
#: and the index generation are replaced, and the relay and launcher seed the
#: activation republishes are host integration. An operation that completes a
#: transition from inside a maintenance fence (the offline refresh) must
#: permit all of these, because a nested scope is refused by the fence's own
#: durable artifacts.
TRANSITION_AUTHORITY_CLAIMS: tuple[tuple[Authority, Effect], ...] = (
    (Authority.RUNTIME, Effect.REPLACE),
    (Authority.INDEX_GENERATION, Effect.REPLACE),
    (Authority.HOST_INTEGRATION, Effect.MUTATE),
)


def _transition_authority():
    """Use the caller's sufficient grant or admit the narrow transition grant.

    Callers already inside an operation that permits every claim in
    :data:`TRANSITION_AUTHORITY_CLAIMS` (the update descriptor, the offline
    refresh completing a staged profile, a boot-recovery scope) keep their
    context; everything else — the live completion route, the operator
    rollback — enters the internal execution-profile-transition operation.
    """
    import contextlib

    from daecore.operations.context import current_operation_context
    from daecore.operations.contract import Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    current = current_operation_context()
    if current is not None and all(
        current.descriptor.permits(authority, effect)
        for authority, effect in TRANSITION_AUTHORITY_CLAIMS
    ):
        return contextlib.nullcontext(current)
    return operation_scope(
        INTERNAL_OPERATION_TYPES["execution-profile-transition"],
        initiator=Initiator.INTERNAL,
    )


class DowngradeRefusedError(RuntimeError):
    """The running daemon refused replacement by an older candidate runtime."""


def journal_path(home: Path | None = None) -> Path:
    return (home if home is not None else paths.home()) / JOURNAL_FILENAME


def update_lock_path(home: Path | None = None) -> Path:
    """The update lock every runtime transition serializes on.

    Host launchers and relays refuse to spawn daemons while a live process
    owns this lock, so a transition never races a demand start against a
    half-moved runtime. The lock is OS-held for the owner's lifetime, which
    also makes it the liveness authority for the transition journal: a
    journal whose lock is free was left by a dead owner, regardless of
    whether its recorded pid has been recycled.
    """
    return (home if home is not None else paths.home()) / "update.lock"


@dataclass(frozen=True)
class TransitionJournal:
    phase: str
    status: str
    owner_pid: int
    daemon_was_running: bool
    old_runtime_target: str | None
    new_runtime_target: str
    new_record: dict
    previous_record: dict | None
    new_update_state: dict | None = None
    previous_update_state: dict | None = None
    previous_pending_update_state: dict | None = None
    relay_replacement_started: bool = False
    old_runtime_executable: str | None = None
    index_base: str | None = None
    old_index_target: str | None = None
    new_index_target: str | None = None

    def payload(self) -> dict:
        return {
            "schema": _JOURNAL_SCHEMA,
            "phase": self.phase,
            "status": self.status,
            "owner_pid": self.owner_pid,
            "daemon_was_running": self.daemon_was_running,
            "relay_replacement_started": self.relay_replacement_started,
            "old_runtime_target": self.old_runtime_target,
            "old_runtime_executable": self.old_runtime_executable,
            "new_runtime_target": self.new_runtime_target,
            "index_base": self.index_base,
            "old_index_target": self.old_index_target,
            "new_index_target": self.new_index_target,
            "new_record": dict(self.new_record),
            "previous_record": (
                dict(self.previous_record)
                if self.previous_record is not None
                else None
            ),
            "new_update_state": (
                dict(self.new_update_state)
                if self.new_update_state is not None
                else None
            ),
            "previous_update_state": (
                dict(self.previous_update_state)
                if self.previous_update_state is not None
                else None
            ),
            "previous_pending_update_state": (
                dict(self.previous_pending_update_state)
                if self.previous_pending_update_state is not None
                else None
            ),
            "created_at": _dt.datetime.now(_dt.UTC).isoformat(),
        }


def _validate_transition_journal(journal: TransitionJournal) -> None:
    from daecore.inference.profile import state as profile_state

    if journal.phase not in _PHASES:
        raise ValueError(f"unknown transition phase: {journal.phase}")
    if journal.status not in _STATUSES:
        raise ValueError(f"unknown transition status: {journal.status}")
    if isinstance(journal.owner_pid, bool) or not isinstance(journal.owner_pid, int):
        raise ValueError("transition owner_pid must be an integer")
    if journal.owner_pid <= 0:
        raise ValueError("transition owner_pid must be positive")
    if not isinstance(journal.daemon_was_running, bool):
        raise ValueError("transition daemon_was_running must be a boolean")
    if not isinstance(journal.relay_replacement_started, bool):
        raise ValueError("transition relay_replacement_started must be a boolean")
    if not journal.new_runtime_target:
        raise ValueError("transition requires a new runtime target")
    if (
        journal.old_runtime_executable is not None
        and not journal.old_runtime_executable.strip()
    ):
        raise ValueError("old runtime executable cannot be empty")
    new_record = profile_state.record_from_payload(journal.new_record)
    if not _paths_match(
        str(new_record.active_runtime.get("runtime_target") or ""),
        Path(journal.new_runtime_target),
    ):
        raise ValueError("new profile record does not name the new runtime")
    from daecore.daemon import update as daemon_update

    if journal.new_update_state is None:
        if (
            journal.previous_update_state is not None
            or journal.previous_pending_update_state is not None
        ):
            raise ValueError(
                "previous update provenance requires new update provenance"
            )
    else:
        new_update = daemon_update.update_state_from_payload(
            journal.new_update_state,
        )
        if not _paths_match(new_update.runtime_target, Path(journal.new_runtime_target)):
            raise ValueError("new update provenance does not name the new runtime")
        if journal.previous_update_state is not None:
            daemon_update.update_state_from_payload(journal.previous_update_state)
        if journal.previous_pending_update_state is not None:
            daemon_update.update_state_from_payload(
                journal.previous_pending_update_state,
            )
    # The previous record and old pointer are captured independently and
    # restored independently; they are deliberately NOT cross-checked. A
    # repair transition legitimately starts from an inconsistent predecessor
    # (a broken pointer beside a floor record), and restoration's duty is to
    # put back exactly what was read, not a consistency the system never had.
    previous = (
        profile_state.record_from_payload(journal.previous_record)
        if journal.previous_record is not None
        else None
    )
    index_fields = (
        journal.index_base,
        journal.old_index_target,
        journal.new_index_target,
    )
    if journal.phase == "pair-activation":
        if any(value is None for value in index_fields) or previous is None:
            raise ValueError("pair activation requires old and new pair state")
        if journal.new_update_state is None:
            raise ValueError("pair activation requires candidate update provenance")
        base = Path(str(journal.index_base))
        for value in (journal.old_index_target, journal.new_index_target):
            target = Path(str(value))
            if target.parent.resolve() != base.parent.resolve() or not target.name.startswith(
                base.name + ".gen-"
            ):
                raise ValueError("pair activation index target is not a generation")
    elif any(value is not None for value in index_fields):
        raise ValueError("runtime-only transition cannot carry index targets")


def write_transition_journal(
    journal: TransitionJournal, home: Path | None = None,
) -> None:
    # Prove the records and pointer relationships before the journal exists.
    try:
        _validate_transition_journal(journal)
    except ValueError as exc:
        raise ActivationError(f"invalid transition journal: {exc}") from exc
    path = journal_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        journal.payload(), ensure_ascii=False, indent=2, sort_keys=True,
    ).encode("utf-8")
    if not atomic_write_bytes(path, payload):
        raise ActivationError(f"could not write the transition journal at {path}")


def read_transition_journal(home: Path | None = None) -> TransitionJournal | None:
    path = journal_path(home)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ActivationError(
            f"transition journal at {path} is unreadable: {exc}"
        ) from exc
    if not isinstance(payload, dict) or set(payload) != _JOURNAL_KEYS:
        raise ActivationError(f"transition journal at {path} has an invalid shape")
    if payload.get("schema") != _JOURNAL_SCHEMA:
        raise ActivationError(f"transition journal at {path} has an unknown schema")

    def mapping(key: str, *, required: bool = False) -> dict | None:
        value = payload.get(key)
        if value is None:
            if required:
                raise ActivationError(
                    f"transition journal at {path} is missing {key}"
                )
            return None
        if not isinstance(value, dict):
            raise ActivationError(
                f"transition journal at {path} has a non-object {key}"
            )
        return dict(value)

    journal = TransitionJournal(
        phase=str(payload.get("phase") or ""),
        status=str(payload.get("status") or ""),
        owner_pid=payload.get("owner_pid"),
        daemon_was_running=payload.get("daemon_was_running"),
        relay_replacement_started=payload.get("relay_replacement_started"),
        old_runtime_target=(
            str(payload["old_runtime_target"])
            if payload.get("old_runtime_target") is not None
            else None
        ),
        old_runtime_executable=(
            str(payload["old_runtime_executable"])
            if payload.get("old_runtime_executable") is not None
            else None
        ),
        new_runtime_target=str(payload.get("new_runtime_target") or ""),
        index_base=(
            str(payload["index_base"])
            if payload.get("index_base") is not None
            else None
        ),
        old_index_target=(
            str(payload["old_index_target"])
            if payload.get("old_index_target") is not None
            else None
        ),
        new_index_target=(
            str(payload["new_index_target"])
            if payload.get("new_index_target") is not None
            else None
        ),
        new_record=mapping("new_record", required=True),
        previous_record=mapping("previous_record"),
        new_update_state=mapping("new_update_state"),
        previous_update_state=mapping("previous_update_state"),
        previous_pending_update_state=mapping("previous_pending_update_state"),
    )
    try:
        _validate_transition_journal(journal)
    except (OSError, ValueError) as exc:
        raise ActivationError(
            f"transition journal at {path} has invalid values: {exc}"
        ) from exc
    return journal


def clear_transition_journal(home: Path | None = None) -> None:
    _unlink_durably(journal_path(home))


def _unlink_durably(path: Path) -> None:
    """Remove one transaction artifact and persist its directory entry."""
    try:
        path.unlink()
    except FileNotFoundError:
        return
    sync_parent(path)


def journal_owned_by_live_process(
    journal: TransitionJournal, home: Path | None = None,
) -> bool:
    """Whether a still-running transition owns this journal.

    Liveness is decided by the update lock, not the recorded pid: every
    transition holds the OS-level lock for its whole life, so a held lock
    means a live owner and a free lock means the owner died — a recycled
    pid can never wedge recovery. The recorded ``owner_pid`` remains as
    forensic detail for messages only.
    """
    if journal.owner_pid == os.getpid():
        return False
    from daecore.daemon import update as daemon_update

    probe = daemon_update.acquire_update_lock(update_lock_path(home))
    if probe is None:
        return True
    probe.release()
    return False


def _paths_match(candidate: str | None, target: Path | None) -> bool:
    if not candidate or target is None:
        return False
    try:
        return Path(candidate).resolve() == Path(target).resolve()
    except OSError:
        return False


def _mark_restoring(
    journal: TransitionJournal, home: Path | None,
) -> TransitionJournal:
    """Durably record that restoration began, adopting ownership."""
    marked = replace(journal, status="restoring", owner_pid=os.getpid())
    write_transition_journal(marked, home)
    return marked


# === Recovery =================================================================


def recover_incomplete_transition(
    home: Path | None = None,
    *,
    update_lock_held: bool = False,
    stop_serving_daemon: bool = True,
    recover_predecessor_service: bool = True,
    relay_restore: Callable[[Path], None] | None = None,
    runtime_current: Callable[[], Path | None] | None = None,
    runtime_restore: Callable[[Path | None], None] | None = None,
    index_current: Callable[[Path], Path | None] | None = None,
    index_restore: Callable[[Path, Path], None] | None = None,
) -> str | None:
    """Converge a crashed transition; returns the action taken or ``None``.

    An interrupted transition never committed, so recovery always returns to
    the exact predecessor pair: when nothing moved the journal is abandoned;
    when anything moved, the moved pointers and the previous record are
    restored under a durable ``restoring`` status so a second interruption
    resumes idempotently. Recovery serializes on the same update lock every
    transition holds for its whole life: a held lock refuses recovery (the
    owner is alive), so a recycled pid can never wedge a retry. Callers
    already inside a locked transition pass ``update_lock_held=True``.
    Malformed journals and unrelated pointer states refuse recovery —
    discarding them would destroy the only evidence needed to repair the
    transition safely.
    """
    lock = None
    if not update_lock_held:
        from daecore.daemon import update as daemon_update

        lock = daemon_update.acquire_update_lock(update_lock_path(home))
        if lock is None:
            raise ActivationError(
                "a runtime transition is in progress (the update lock is "
                "held by its owner)"
            )
    try:
        # The lock, not the journal's recorded pid, is the serialization
        # boundary. Reading before this point lets an owner commit and clear
        # the journal while recovery waits, after which the stale in-memory
        # document would roll that committed transition back.
        journal = read_transition_journal(home)
        if journal is None:
            return None
        return _recover_incomplete_transition_locked(
            journal,
            home,
            stop_serving_daemon=stop_serving_daemon,
            recover_predecessor_service=recover_predecessor_service,
            relay_restore=relay_restore,
            runtime_current=runtime_current,
            runtime_restore=runtime_restore,
            index_current=index_current,
            index_restore=index_restore,
        )
    finally:
        if lock is not None:
            lock.release()


def _recover_incomplete_transition_locked(
    journal: TransitionJournal,
    home: Path | None,
    *,
    stop_serving_daemon: bool,
    recover_predecessor_service: bool,
    relay_restore,
    runtime_current,
    runtime_restore,
    index_current,
    index_restore,
) -> str | None:
    using_default_runtime_reader = runtime_current is None
    runtime_current, runtime_restore, index_current, index_restore = _recovery_seams(
        runtime_current, runtime_restore, index_current, index_restore,
    )
    current = runtime_current()
    if (
        using_default_runtime_reader
        and current is None
        and _runtime_pointer_artifact_exists(home)
    ):
        raise ActivationError(
            "runtime transition recovery found an unreadable runtime pointer"
        )
    runtime_is_new = _paths_match(journal.new_runtime_target, current)
    runtime_is_old = (
        current is None and journal.old_runtime_target is None
    ) or _paths_match(journal.old_runtime_target, current)
    if not runtime_is_old and not runtime_is_new:
        raise ActivationError(
            "runtime transition recovery found an unrelated runtime target"
        )
    if journal.phase == "pair-activation":
        base = Path(str(journal.index_base))
        index_target = index_current(base)
        index_is_new = _paths_match(journal.new_index_target, index_target)
        index_is_old = _paths_match(journal.old_index_target, index_target)
        if not index_is_old and not index_is_new:
            raise ActivationError(
                "runtime transition recovery found an unrelated index target"
            )
        moved = runtime_is_new or index_is_new
    else:
        moved = runtime_is_new
    predecessor_already_restored = False
    if journal.status == "restoring" and not moved:
        try:
            _verify_restored_pair_state(
                journal,
                home,
                runtime_current=runtime_current,
                index_current=index_current,
            )
            predecessor_already_restored = True
        except Exception:  # noqa: BLE001 - incomplete state still needs restoration
            pass
    if journal.status == "activating" and not moved:
        # Nothing authoritative moved: the old pair is intact. A runtime-flip
        # journal staged a transient pending marker for a candidate that is
        # now dead — drop it so a rebuild-gated transition is not falsely
        # reported. A pair activation's pending marker is the DURABLE staging
        # a later `daecore refresh` retries; abandoning one interrupted
        # completion attempt must keep it. The pending marker clears before
        # the journal: a crash between the two leaves the journal, and the
        # next recovery abandons again and retries the clear — the reverse
        # order would leave an orphaned marker that reads as a rebuild-gated
        # transition.
        with _transition_authority():
            journal = _mark_restoring(journal, home)
            # For runtime staging this removes the transient pending marker
            # and any first-adoption baseline. For pair activation the
            # previous record contains the durable pending marker, so the same
            # exact restore deliberately preserves it.
            _restore_previous_record(journal, home)
            _restore_update_provenance(journal, home)
            _verify_restored_update_provenance(journal, home)
            _restore_recovered_predecessor_relay(journal, home, relay_restore)
            _ensure_recovered_predecessor_service(
                journal,
                home,
                enabled=recover_predecessor_service,
            )
            clear_transition_journal(home)
        return "abandoned-pair" if journal.phase == "pair-activation" else "abandoned"
    if (
        home is None
        and stop_serving_daemon
        and not predecessor_already_restored
    ):
        # Something authoritative moved, so a daemon may still be serving the
        # moved pair — a crash after verification leaves a live, verified
        # candidate. Restoring pointers beneath a live process would serve an
        # incoherent pair; stop and prove it down first. Explicit-home calls
        # operate on state the ambient daemon does not serve, and a booting
        # daemon (`stop_serving_daemon=False`) must never stop itself.
        from daecore.daemon.status import build_snapshot

        try:
            daemon_alive = bool(build_snapshot().get("alive"))
        except Exception as exc:  # noqa: BLE001 - uncertainty must block a move
            raise ActivationError(
                f"daemon state could not be inspected before restoration: {exc}"
            ) from exc
        if daemon_alive:
            try:
                request_daemon_stop(replacement_version=None)
                wait_for_daemon_absence()
            except (RuntimeError, OSError) as exc:
                raise ActivationError(
                    f"the daemon serving the interrupted transition could "
                    f"not be stopped: {exc}"
                ) from exc
    with _transition_authority():
        journal = (
            _mark_restoring(journal, home)
            if journal.status == "activating"
            else journal
        )
        if predecessor_already_restored:
            _verify_restored_pair_state(
                journal,
                home,
                runtime_current=runtime_current,
                index_current=index_current,
            )
        else:
            _restore_pair_state(
                journal,
                home,
                runtime_current=runtime_current,
                runtime_restore=runtime_restore,
                index_current=index_current,
                index_restore=index_restore,
            )
        _restore_recovered_predecessor_relay(journal, home, relay_restore)
        _ensure_recovered_predecessor_service(
            journal,
            home,
            enabled=recover_predecessor_service,
        )
        if home is None:
            # Explicit-home recovery operates on state the ambient event log
            # does not describe, so only ambient recovery records the event.
            _emit_rollback_event(
                target_dir=journal.old_runtime_target,
                prior_dir=journal.new_runtime_target,
            )
        clear_transition_journal(home)
    return "restored-pair" if journal.phase == "pair-activation" else "restored"


def recover_at_daemon_boot() -> tuple[str | None, str | None]:
    """Boot-time convergence policy; returns ``(action, deferred_reason)``.

    A booting daemon converges an interrupted transition only when it can do
    so coherently: the journal is dead-owned and the runtime pointer sits at
    the OLD target, so this process is presumably the predecessor runtime
    (launchers start whatever the pointer names) and abandoning or finishing
    the restoration is safe. Every other journaled state defers — a live
    owner is mid-transition (the normal verify window spawns this very
    daemon), and a dead-owned journal whose pointer sits at the NEW target
    means this process is the uncommitted candidate; restoring the pointer
    underneath itself would churn the launcher into replacing it. The
    explicit transition owner (`daecore update`) resumes that recovery.
    """
    try:
        journal = read_transition_journal()
    except ActivationError as exc:
        return None, f"{exc}; run `daecore doctor`"
    if journal is None:
        return None, None
    if journal_owned_by_live_process(journal):
        return None, (
            f"a runtime transition is in progress (pid {journal.owner_pid})"
        )
    from daecore.daemon.runtime import current_target

    if _paths_match(journal.new_runtime_target, current_target()):
        return None, (
            "an interrupted runtime transition awaits recovery; run "
            "`daecore update` to resume it"
        )
    try:
        # A booting daemon never stops a daemon: the only process a stop
        # could find is itself.
        return recover_incomplete_transition(
            stop_serving_daemon=False,
            recover_predecessor_service=False,
        ), None
    except Exception as exc:  # noqa: BLE001 - a boot must defer, not abort
        return None, f"{exc}; run `daecore doctor`"


def _recovery_seams(runtime_current, runtime_restore, index_current, index_restore):
    if runtime_current is None:
        from daecore.daemon.runtime import current_target

        runtime_current = current_target
    if runtime_restore is None:
        from daecore.daemon.runtime import restore_current_target

        runtime_restore = restore_current_target
    if index_current is None:
        from daecore.storage.index.pointer import read_pointer

        def index_current(base: Path) -> Path | None:
            pointer = read_pointer(base)
            return pointer.path if pointer is not None else None
    if index_restore is None:
        from daecore.storage.index.generations import commit_generation

        def index_restore(base: Path, target: Path) -> None:
            commit_generation(base, target)
    return runtime_current, runtime_restore, index_current, index_restore


def _restore_pair_state(
    journal: TransitionJournal,
    home: Path | None,
    *,
    runtime_current,
    runtime_restore,
    index_current,
    index_restore,
) -> None:
    """Return every moved pointer and the record to the journaled predecessor.

    Idempotent: each pointer is restored only when it still sits at the new
    target, so resuming after an interrupted restoration converges. The index
    moves back before the runtime, mirroring the forward direction's order,
    so an interrupted restoration only ever produces intermediate states the
    recovery table already converges.
    """
    if journal.phase == "pair-activation":
        base = Path(str(journal.index_base))
        if _paths_match(journal.new_index_target, index_current(base)):
            index_restore(base, Path(str(journal.old_index_target)))
    if _paths_match(journal.new_runtime_target, runtime_current()):
        runtime_restore(
            Path(journal.old_runtime_target)
            if journal.old_runtime_target is not None
            else None
        )
    _restore_previous_record(journal, home)
    _restore_update_provenance(journal, home)
    _verify_restored_pair_state(
        journal,
        home,
        runtime_current=runtime_current,
        index_current=index_current,
    )


def _verify_restored_pair_state(
    journal: TransitionJournal,
    home: Path | None,
    *,
    runtime_current,
    index_current,
) -> None:
    """Read back every restored authority before recovery evidence clears."""
    current_runtime = runtime_current()
    runtime_is_old = (
        current_runtime is None and journal.old_runtime_target is None
    ) or _paths_match(journal.old_runtime_target, current_runtime)
    if not runtime_is_old:
        raise ActivationError("the predecessor runtime pointer did not read back")
    _verify_restored_update_provenance(journal, home)
    if journal.phase == "pair-activation":
        base = Path(str(journal.index_base))
        if not _paths_match(journal.old_index_target, index_current(base)):
            raise ActivationError("the predecessor index pointer did not read back")
    from daecore.inference.profile import state as profile_state

    restored = profile_state.load_state_strict(home)
    if journal.previous_record is None:
        if restored is not None:
            raise ActivationError("the predecessor profile absence did not read back")
        return
    if restored is None or not _profile_payload_matches(
        restored.payload(), journal.previous_record,
    ):
        raise ActivationError("the predecessor profile record did not read back")


def _profile_payload_matches(actual: dict, expected: dict) -> bool:
    """Compare profile authority while allowing recovery's write timestamp."""
    left = dict(actual)
    right = dict(expected)
    left.pop("updated_at", None)
    right.pop("updated_at", None)
    return left == right


def _predecessor_runtime_root(journal: TransitionJournal) -> Path | None:
    if journal.old_runtime_target is not None:
        target = Path(journal.old_runtime_target)
        if target.exists():
            return target
    if journal.old_runtime_executable is None:
        return (
            Path(journal.old_runtime_target)
            if journal.old_runtime_target is not None
            else None
        )
    try:
        return Path(journal.old_runtime_executable).resolve().parent.parent
    except OSError:
        return None


def _journal_predecessor_executable(
    journal: TransitionJournal,
) -> str | None:
    if journal.old_runtime_target is not None:
        managed = _candidate_exe(Path(journal.old_runtime_target))
        if Path(managed).is_file():
            return managed
    return journal.old_runtime_executable


def _restore_recovered_predecessor_relay(
    journal: TransitionJournal,
    home: Path | None,
    relay_restore,
) -> None:
    """Restore the stable relay for an uncommitted ambient transition."""
    if home is not None or not journal.relay_replacement_started:
        return
    predecessor = _predecessor_runtime_root(journal)
    if predecessor is None:
        raise ActivationError(
            "the predecessor runtime is not recorded; its stable relay cannot "
            "be restored"
        )
    if relay_restore is None:
        from daecore.daemon import runtime

        relay_restore = runtime.publish_relay
    try:
        relay_restore(predecessor)
    except Exception as exc:  # noqa: BLE001 - journal remains for retry
        raise ActivationError(
            f"the predecessor stable relay could not be restored: {exc}"
        ) from exc


def _publish_candidate_relay(
    journal: TransitionJournal,
    seams: ActivationSeams,
    candidate: Path,
) -> TransitionJournal:
    """Journal relay replacement intent before publishing candidate bytes."""
    marked = replace(
        journal,
        relay_replacement_started=True,
        owner_pid=os.getpid(),
    )
    write_transition_journal(marked)
    seams.publish_relay(candidate)
    return marked


def _runtime_pointer_artifact_exists(home: Path | None) -> bool:
    """Whether ``runtime/current`` exists even though its target did not resolve."""
    root = home if home is not None else paths.home()
    pointer = root / "runtime" / "current"
    return pointer.exists() or pointer.is_symlink()


def _restore_previous_record(
    journal: TransitionJournal, home: Path | None,
) -> None:
    from daecore.inference.profile import state as profile_state

    if journal.previous_record is None:
        profile_state.remove_state(home)
        return
    previous = profile_state.record_from_payload(journal.previous_record)
    profile_state.restore_record(previous, home)


def _restore_update_provenance(
    journal: TransitionJournal, home: Path | None,
) -> None:
    """Restore active and pending provenance captured before the transaction."""
    if journal.new_update_state is None:
        return
    from daecore.daemon import update as daemon_update

    previous = (
        daemon_update.update_state_from_payload(journal.previous_update_state)
        if journal.previous_update_state is not None
        else None
    )
    daemon_update.restore_update_state(previous, home)
    if journal.previous_pending_update_state is None:
        daemon_update.clear_pending_update_state(home)
    else:
        pending = daemon_update.update_state_from_payload(
            journal.previous_pending_update_state,
        )
        daemon_update.write_pending_update_state(pending, home)


def _commit_update_provenance(
    journal: TransitionJournal, home: Path | None = None,
) -> None:
    """Publish candidate provenance while the recovery journal still exists."""
    if journal.new_update_state is None:
        return
    from daecore.daemon import update as daemon_update
    from daecore.testing.crashpoints import crashpoint

    candidate = daemon_update.update_state_from_payload(journal.new_update_state)
    daemon_update.write_update_state(candidate, daemon_update.update_state_path(home))
    crashpoint("activation-update-provenance-published")
    daemon_update.clear_pending_update_state(home)
    crashpoint("activation-pending-provenance-cleared")


def _verify_restored_update_provenance(
    journal: TransitionJournal, home: Path | None,
) -> None:
    if journal.new_update_state is None:
        return
    from daecore.daemon import update as daemon_update

    active = daemon_update.read_update_state(daemon_update.update_state_path(home))
    active_payload = (
        daemon_update.update_state_payload(active) if active is not None else None
    )
    if active_payload != journal.previous_update_state:
        raise ActivationError("the predecessor update provenance did not read back")
    pending = daemon_update.read_pending_update_state(home)
    pending_payload = (
        daemon_update.update_state_payload(pending) if pending is not None else None
    )
    if pending_payload != journal.previous_pending_update_state:
        raise ActivationError(
            "the predecessor pending-update provenance did not read back"
        )


def _ensure_recovered_predecessor_service(
    journal: TransitionJournal,
    home: Path | None,
    *,
    enabled: bool,
) -> None:
    """Restore the pre-transaction service before recovery can commit.

    Explicit-home recovery never controls the ambient daemon. Boot recovery
    also disables this step because the predecessor process performing the
    recovery is itself the service being restored. Every other production
    recovery keeps the journal until a daemon that had been running before the
    transition is running again and proves both its exact runtime and profile.
    """
    if not enabled or home is not None or not journal.daemon_was_running:
        return
    from daecore.daemon.status import build_snapshot

    executable = _journal_predecessor_executable(journal)
    if executable is None:
        raise ActivationError(
            "the predecessor executable was not recorded; the restored daemon "
            "cannot be verified"
        )
    previous_profile = (
        str(journal.previous_record.get("active_profile"))
        if journal.previous_record is not None
        and journal.previous_record.get("active_profile")
        else None
    )
    try:
        alive = bool(build_snapshot().get("alive"))
    except Exception as exc:  # noqa: BLE001 - uncertainty preserves the journal
        raise ActivationError(
            f"the restored daemon state could not be inspected: {exc}"
        ) from exc
    if alive and verify_activated_daemon(executable, previous_profile):
        return
    if alive:
        try:
            request_daemon_stop(replacement_version=None)
            wait_for_daemon_absence()
        except (RuntimeError, OSError) as exc:
            raise ActivationError(
                f"the unverified daemon could not be stopped: {exc}"
            ) from exc
    if not restart_runtime_daemon(executable):
        raise ActivationError("the previous daemon did not restart")
    if not verify_activated_daemon(executable, previous_profile):
        raise ActivationError("the previous daemon did not verify its profile state")


# === Pending completion plan ==================================================


@dataclass(frozen=True)
class PendingCompletionPlan:
    """What finishing a staged embedding-contract transition requires.

    The staged candidate re-embeds the served chunks into an unserved
    generation. At publication, one journal binds the old and new runtime,
    index, and profile record; the daemon is stopped while both pointers
    move. Recovery restores any uncommitted pair to the old one. The daemon
    is then restarted and verified; failed verification restores both old
    pointers. ``daecore refresh`` retries the same bounded completion.
    """

    candidate: Path
    candidate_version: str
    update_state: dict
    profile_id: str
    mode: str
    requested_mode: str
    requested_source: str
    selection_reason: str
    onnx_runtime_version: str
    served_generation: int | None

    def activation_record(self):
        from daecore.inference.profile import state as profile_state
        from daecore.inference.profile.registry import get_profile

        return profile_state.build_activation_record(
            requested_mode=self.requested_mode,
            requested_source=self.requested_source,
            profile=get_profile(self.profile_id),
            runtime_target=str(self.candidate),
            onnx_runtime_version=self.onnx_runtime_version,
            selection_reason=self.selection_reason,
            verification_detail=(
                "candidate provider and models verified; matching index rebuilt"
            ),
        )


def plan_pending_completion(
    home: Path | None = None,
) -> PendingCompletionPlan | None:
    """The completion plan for a recorded pending transition, or ``None``.

    Raises :class:`ProfileError` when the pending record names a candidate
    runtime that is no longer on disk or a profile this release does not
    register — both mean the transition must be re-staged with
    ``daecore update --accelerator``.
    """
    from daecore.inference.profile import state as profile_state
    from daecore.inference.profile.contracts import ProfileError
    from daecore.inference.profile.registry import get_profile

    record = profile_state.load_state_strict(home)
    if record is None or record.pending is None:
        return None
    pending = record.pending
    reason = str(pending.get("reason") or "")
    if reason != "corpus-execution-change":
        # Only a rebuild-gated staging hands completion to `daecore refresh`.
        # Any other reason is residue of an interrupted runtime transition
        # whose cleanup did not finish; completing it forward would activate
        # a candidate outside its owning transaction.
        raise ProfileError(
            f"the pending marker records reason {reason!r}, not a "
            "rebuild-gated corpus execution change; run `daecore update` to "
            "converge the interrupted transition"
        )
    profile = get_profile(str(pending.get("profile") or ""))
    if profile is None:
        raise ProfileError(
            f"pending profile {pending.get('profile')!r} is not registered by "
            "this release; re-run `daecore update --accelerator auto`"
        )
    candidate_raw = pending.get("runtime_target")
    candidate = Path(str(candidate_raw)) if candidate_raw else None
    if candidate is None or not candidate.exists():
        raise ProfileError(
            f"staged candidate runtime {candidate_raw!r} is not on disk; "
            f"re-run `daecore update --accelerator {profile.mode}`"
        )
    from daecore.daemon.identity import runtime_version_for_install

    candidate_version = runtime_version_for_install(candidate)
    if candidate_version is None:
        raise ProfileError(
            f"staged candidate runtime {candidate} has no verifiable Daecore "
            "package identity; re-run `daecore update --accelerator auto`"
        )
    from daecore.daemon import update as daemon_update

    try:
        pending_update = daemon_update.read_pending_update_state(home)
    except daemon_update.UpdateStateError as exc:
        raise ProfileError(
            f"pending update provenance is unreadable ({exc}); re-run "
            "`daecore update --accelerator auto`"
        ) from exc
    if (
        pending_update is None
        or not _paths_match(pending_update.runtime_target, candidate)
        or not _same_public_version(
            pending_update.installed_version, candidate_version,
        )
    ):
        raise ProfileError(
            "pending update provenance does not match the staged candidate; "
            "re-run `daecore update --accelerator auto`"
        )
    return PendingCompletionPlan(
        candidate=candidate,
        candidate_version=candidate_version,
        update_state=daemon_update.update_state_payload(pending_update),
        profile_id=profile.profile_id,
        mode=profile.mode,
        requested_mode=str(pending["requested_mode"]),
        requested_source=str(pending["requested_source"]),
        selection_reason=str(pending["selection_reason"]),
        onnx_runtime_version=str(pending["onnx_runtime_version"]),
        served_generation=(
            int(pending["served_generation"])
            if pending.get("served_generation") is not None
            else None
        ),
    )


# === Daemon control ==========================================================


@dataclass(frozen=True)
class PendingCompletionResult:
    """The candidate's verdict, including unresolved drift after the build."""

    status: Literal['completed', 'drift', 'failed']
    label: str
    detail: str = ''


def complete_pending_profile(
    *, cold: bool = False, on_start: Callable[[str], None] | None = None,
) -> PendingCompletionResult | None:
    """Run a recorded candidate or leave an ordinary rebuild to its caller.

    The candidate owns pair publication. A failed candidate can only recover
    the previous pair; this parent never completes a partial swap forward.
    """
    from daecore.inference import profile as execution_profile
    from daecore.subprocesses import no_window_kwargs

    def failed(label, detail=''):
        return PendingCompletionResult('failed', label, detail)

    try:
        journal = read_transition_journal()
    except ActivationError as exc:
        return failed('runtime transition journal is unreadable', str(exc))
    if journal is not None:
        detail = (
            f'owned by live process {journal.owner_pid}; wait for it to finish'
            if journal_owned_by_live_process(journal) else
            'the prior owner stopped; run `daecore update` to recover it'
        )
        return failed('a runtime transition is already journaled', detail)
    try:
        if execution_profile.active_profile().provenance == 'pending-candidate':
            return None
        plan = plan_pending_completion()
    except execution_profile.ProfileStateError as exc:
        return failed('execution-profile state is unreadable', str(exc))
    except execution_profile.ProfileError as exc:
        return failed('pending profile transition cannot be completed', str(exc))
    if plan is None:
        return None
    if cold:
        return failed(
            '--cold cannot run while a profile transition is pending',
            'a cold build would rebuild under the old active profile and '
            'still leave the transition pending; run `daecore refresh`',
        )
    if on_start is not None:
        on_start(plan.profile_id)
    candidate_python = plan.candidate / (
        'Scripts/python.exe' if os.name == 'nt' else 'bin/python'
    )
    try:
        from daecore.daemon.status import build_snapshot

        daemon_was_running = bool(build_snapshot().get('alive'))
    except Exception as exc:  # noqa: BLE001 - recovery needs the prior posture
        return failed('daemon state could not be inspected', str(exc))
    try:
        child = subprocess.run(
            [str(candidate_python), '-m', 'daecore.cli', 'refresh', '--reembed-only',
             '--_complete-profile-transition'],
            check=False, **no_window_kwargs(),
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return failed('candidate rebuild could not start', str(exc))
    # The public refresh command's stable completion verdicts are 0 and 3.
    # Other child statuses require the activation owner's recovery rules.
    if child.returncode not in (0, 3):
        detail = _recover_failed_candidate_completion(
            daemon_was_running=daemon_was_running,
        )
        return failed('candidate rebuild failed', f'exit {child.returncode}; {detail}')
    return PendingCompletionResult(
        'completed' if child.returncode == 0 else 'drift',
        f'profile {plan.profile_id} and its rebuilt index are active',
    )


def _installed_runtime_cli() -> str | None:
    """The active runtime's own CLI executable, preferred over PATH lookup.

    The parent recovery restart must reach the restored runtime even on
    hosts where the pipx apps directory is not on PATH.
    """
    try:
        from daecore.daemon.runtime import current_target

        target = current_target()
    except Exception:  # noqa: BLE001 - PATH fallback is acceptable
        return None
    if target is None:
        return None
    exe = target / ('Scripts' if os.name == 'nt' else 'bin') / (
        'daecore.exe' if os.name == 'nt' else 'daecore'
    )
    return str(exe) if exe.exists() else None


def _recover_failed_candidate_completion(*, daemon_was_running: bool) -> str:
    """Converge a candidate crash and describe the restored state.

    An interrupted pair activation never commits: recovery restores the
    previous complete pair (or finds nothing moved and abandons the journal),
    and the staged candidate remains durably pending for the next
    ``daecore refresh``. There is no forward completion here — only the
    activation owner's verified commit makes the new pair durable — so this
    always reports a failed completion; the return value is the exact
    recovered-state detail for that failure line.
    """
    from daecore.subprocesses import no_window_kwargs

    try:
        journal = read_transition_journal()
        outcome = (
            recover_incomplete_transition()
            if journal is not None
            else None
        )
    except Exception as exc:  # noqa: BLE001 - preserve the journal for Doctor
        return (
            f'transition recovery failed ({exc}); preserve the journal and '
            'run `daecore doctor`'
        )
    # A journaled activation owns its own predecessor restart and verification.
    # Only a candidate that failed before publishing any journal needs the
    # parent's captured pre-fence posture to restore service here.
    if journal is None and daemon_was_running:
        try:
            restarted = subprocess.run(
                [_installed_runtime_cli() or 'daecore', 'restart'],
                check=False, **no_window_kwargs(),
            ).returncode == 0
        except (OSError, subprocess.SubprocessError):
            restarted = False
        if not restarted:
            return (
                f'transition recovery was {outcome or "not needed"}, but the '
                'previous daemon did not restart; run `daecore restart`'
            )
    return (
        f'transition recovery was {outcome or "not needed"}; the previous '
        'pair remains authoritative and the candidate remains pending'
    )


def request_daemon_stop(*, replacement_version: str | None = None) -> bool:
    """Stop the daemon only after pidfile and live health prove one identity.

    A pidfile PID alone is not process ownership: after a crash the operating
    system may reuse it for an unrelated process. The current and
    promotion-handoff pidfile shapes therefore have to agree with a live
    Daecore health response, including the PID, before a signal is sent.

    ``replacement_version`` is the validated identity of the runtime this
    stop clears the way for. When supplied, it rides the versioned admin
    replacement request and is checked twice: against the pidfile's recorded
    daemon version before any drain, and by the daemon itself before it
    honors the drain. A strictly older candidate raises
    :class:`DowngradeRefusedError` with the daemon untouched. A restoration
    stop passes ``None`` — recovering the journaled predecessor is transaction
    recovery under this owner's authority, not a candidate replacement claim.
    """
    from daecore import relay
    from daecore.daemon import process_control as control
    from daecore.daemon.pidfile import read_pidfile, remove_pidfile

    pidfile = paths.home() / "daemon.pid"
    record = read_pidfile(pidfile)
    if (
        record is None
        or record.kind != "current"
        or record.pid is None
        or record.pid <= 0
    ):
        # Missing metadata is harmless only when the managed endpoint is also
        # absent. A live listener that cannot be tied to a process must block
        # activation; status intentionally hides untrusted listeners, so the
        # caller's later `alive` check cannot make this distinction here.
        try:
            _url, host, port, explicit = control.resolve_endpoint()
        except (TypeError, ValueError, OSError):
            return False
        if not explicit and relay.tcp_alive(host, port):
            # No verb of this runtime terminates a process it cannot tie to
            # the pidfile, so the remedy is the runtime that started it.
            raise RuntimeError(
                f"{host}:{port} is live but daemon ownership cannot be proven "
                "from the installation pidfile; stop that daemon with the "
                "runtime that started it, then update again"
            )
        return False
    try:
        host = str(record.fields["host"])
        raw_port = record.fields["port"]
        if isinstance(raw_port, bool):
            raise ValueError("boolean port")
        port = int(raw_port)
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "daemon pidfile does not carry a valid endpoint; run "
            "`daecore restart` before updating"
        ) from exc
    if not host or not (0 < port <= 65535):
        raise RuntimeError(
            "daemon pidfile does not carry a valid endpoint; run "
            "`daecore restart` before updating"
        )
    recorded_version = record.fields.get("version")
    if replacement_version:
        try:
            candidate_version = Version(replacement_version)
        except InvalidVersion as exc:
            raise RuntimeError(
                f"candidate runtime version is invalid: {replacement_version!r}"
            ) from exc
        if isinstance(recorded_version, str) and recorded_version:
            try:
                running_version = Version(recorded_version)
            except InvalidVersion:
                # A partially imported daemon can publish ``unknown`` in its
                # diagnostic pidfile.  Defer that case to the authenticated
                # replacement endpoint instead of making repair impossible.
                running_version = None
            if running_version is not None and candidate_version < running_version:
                raise DowngradeRefusedError(
                    f"the running daemon is {recorded_version} and the candidate "
                    f"runtime is {replacement_version}; a replacement never selects "
                    "an older release. Publish and update to a newer release instead"
                )
    if not relay.tcp_alive(host, port):
        if control.process_alive(record.pid):
            raise RuntimeError(
                f"daemon pid {record.pid} is still alive without its listener; "
                "stop it before updating"
            )
        if not remove_pidfile(pidfile, expected_pid=record.pid):
            raise RuntimeError(
                "stale daemon pidfile changed ownership during cleanup; "
                "run `daecore restart` before updating"
            )
        return False
    health = control.daemon_health(host, port)
    if not relay.health_identifies_daecore(health):
        raise RuntimeError(
            f"{host}:{port} is live but does not prove Daecore identity; no "
            "process was stopped and the runtime was not activated"
        )
    try:
        raw_health_pid = health["pid"]
        if isinstance(raw_health_pid, bool) or int(raw_health_pid) != record.pid:
            raise ValueError("pid mismatch")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            "daemon health and pidfile identify different processes; no "
            "process was stopped and the runtime was not activated"
        ) from exc
    drain = control.request_replacement(
        host, port, expected_pid=record.pid, target_version=replacement_version,
    )
    if drain == "unproven":
        raise RuntimeError(
            "daemon identity could not be authenticated; no process was "
            "stopped and the runtime was not activated"
        )
    if drain == "refused":
        claimed = (
            f"the older candidate runtime {replacement_version}"
            if replacement_version
            else "a replacement carrying no version claim"
        )
        raise DowngradeRefusedError(
            f"the running daemon refused replacement by {claimed}; no "
            "process was stopped and the runtime was not activated"
        )
    if not control.terminate(record.pid):
        raise RuntimeError(f"daemon pid {record.pid} did not terminate")
    if not control.wait_for_endpoint_down(host, port):
        raise RuntimeError(f"{host}:{port} remained live after daemon shutdown")
    # A forced process exit cannot run the daemon's own finally block. Remove
    # only the record still owned by that stopped PID; a concurrent successor
    # must never lose its publication.
    if not remove_pidfile(pidfile, expected_pid=record.pid):
        raise RuntimeError("daemon pidfile changed ownership during shutdown")
    return True


def wait_for_daemon_absence() -> None:
    """Prove the daemon is down before any pointer moves; raise otherwise.

    Down means both that the status snapshot reports no live daemon and that
    nothing accepts TCP on the installation's daemon endpoint. A daemon in its
    last shutdown moments has already unpublished its pidfile, so status alone
    reports absence while the listener still answers; the steps after the flip
    would then meet a listener they cannot prove. An explicit remote endpoint
    is not this installation's daemon and is not waited on.
    """
    from daecore import relay
    from daecore.daemon import process_control as control
    from daecore.daemon.status import build_snapshot

    try:
        _url, host, port, explicit = control.resolve_endpoint()
    except Exception as exc:  # noqa: BLE001 - uncertainty blocks a flip
        raise RuntimeError(
            f"daemon shutdown could not be verified before the runtime flip: {exc}"
        ) from exc
    still_alive = True
    for _attempt in range(_DAEMON_DOWN_ATTEMPTS):
        try:
            still_alive = bool(build_snapshot().get("alive"))
        except Exception as exc:  # noqa: BLE001 - uncertainty blocks a flip
            raise RuntimeError(
                f"daemon shutdown could not be verified before the runtime flip: {exc}"
            ) from exc
        if not still_alive and (
            explicit or not relay.tcp_alive(host, port, timeout=_DAEMON_DOWN_TCP_PROBE_SEC)
        ):
            return
        time.sleep(_DAEMON_DOWN_INTERVAL_SEC)
    if not still_alive:
        # The status snapshot reports no daemon while something still accepts
        # TCP on its endpoint: a listener in its last shutdown moments, or an
        # unrelated process squatting the port. Either way the flip cannot
        # prove the endpoint is this installation's, so it names the endpoint.
        raise RuntimeError(
            f"{host}:{port} still accepts connections after the daemon "
            "reported absent; free the daemon endpoint before the runtime flip"
        )
    raise RuntimeError("the daemon stayed live before the runtime flip")


def _same_public_version(actual: str, expected: str) -> bool:
    """Compare installed package releases while ignoring build-local labels."""
    try:
        return Version(Version(actual).public) == Version(Version(expected).public)
    except InvalidVersion:
        return False


def _current_runtime_version(seams: ActivationSeams, target: Path) -> str | None:
    """Read package metadata, then the exact-target committed update receipt."""
    observed = seams.runtime_version(target)
    if observed is not None:
        return observed
    from daecore.daemon import update as daemon_update

    try:
        receipt = daemon_update.read_update_state()
    except (OSError, daemon_update.UpdateStateError, ValueError):
        return None
    if receipt is None or not _paths_match(receipt.runtime_target, target):
        return None
    return receipt.installed_version


def verify_activated_daemon(exe: str, expected_profile: str | None) -> bool:
    """Prove a freshly started daemon serves the activated pair.

    Bounded to a few internal-snapshot polls — the restart command already
    verified liveness; this confirms the REALIZED state: the reported
    execution profile matches what was activated and the health snapshot
    (which carries generation and per-role state) is being served. The public
    ``status --json`` contract deliberately omits runtime fingerprints and
    drain internals, so activation must never depend on that product surface.
    The snapshot is produced through the candidate interpreter, preserving
    the installed-runtime boundary without publishing activation internals.

    The window is generous relative to a normal boot (five polls over ~12s of
    sleep, each probe itself bounded at 30s) because a false negative here
    triggers a full automatic restoration of a runtime that installed
    successfully.
    ``expected_profile=None`` accepts any served profile — used when the
    restored predecessor never recorded one.
    """
    from daecore.daemon.identity import runtime_fingerprint_for_install
    from daecore.subprocesses import no_window_kwargs

    try:
        candidate_root = Path(exe).resolve().parent.parent
    except OSError:
        return False
    expected_fingerprint = runtime_fingerprint_for_install(candidate_root)
    if expected_fingerprint is None:
        return False
    candidate_python = _candidate_exe(candidate_root, "python")
    probe_code = (
        "import json\n"
        "from daecore.daemon.status import build_snapshot\n"
        "print(json.dumps(build_snapshot(), sort_keys=True))\n"
    )
    env = {**os.environ}
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)

    for attempt in range(5):
        if attempt:
            time.sleep(3.0)
        try:
            probe = subprocess.run(
                [candidate_python, "-c", probe_code],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=30.0,
                check=False,
                **no_window_kwargs(),
            )
            payload = json.loads(probe.stdout) if probe.returncode == 0 else None
        except (OSError, subprocess.SubprocessError, ValueError):
            payload = None
        if not isinstance(payload, dict) or not payload.get("alive"):
            continue
        if payload.get("health_error"):
            continue
        if payload.get("drain_state") in {"draining", "drained", "forced"}:
            continue
        if payload.get("runtime_fingerprint") != expected_fingerprint:
            continue
        if expected_profile is None:
            return True
        reported = payload.get("execution_profile")
        if (
            isinstance(reported, dict)
            and reported.get("active_profile") == expected_profile
        ):
            return True
    return False


_RUNTIME_RETIREMENT_SCHEMA_VERSION = 1
_RUNTIME_GROUP_SIZE = 16


def gc_runtimes(runtime_root: Path, *, keep: set[Path]) -> list[str]:
    """Remove stale ``runtime/daecore-*`` dirs, keeping ``keep``.

    Retired directories share one leased work group, so deletion has one
    bounded pass even when several old installations remain. Windows may refuse a rename while a
    process still imports from that runtime; POSIX permits it, so the
    transaction separately retains its immediate predecessor for one later
    successful commit. Residue from a prior rename-then-crash is retried on
    every collection. Returns paths that could not be reclaimed."""
    from daecore.daemon.runtime import pointer_target
    from daecore.work import WorkError

    runtime_root = Path(runtime_root).absolute()
    try:
        root_info = runtime_root.lstat()
    except FileNotFoundError:
        return []
    except OSError as exc:
        return [f'{runtime_root}: {exc}']
    try:
        if not stat.S_ISDIR(root_info.st_mode) or getattr(root_info, 'st_file_attributes', 0) & 0x400:
            return [str(runtime_root)]
        keep_resolved = {p.resolve() for p in keep if p is not None}
        selected = pointer_target(runtime_root)
        if selected is None and os.path.lexists(runtime_root / 'current'):
            raise WorkError('runtime pointer is unreadable; retirement is deferred')
        pending = durable_pending_target(runtime_root.parent)
        keep_resolved.update(path.resolve() for path in (selected, pending) if path is not None)
        deadline = time.monotonic() + 2.0
        results, pending_names, complete = _retry_runtime_retirements(runtime_root.parent, deadline)
        candidates = []
        if complete:
            with os.scandir(runtime_root) as children:
                for count, child in enumerate(children):
                    if count >= 4096 or time.monotonic() >= deadline:
                        from daecore.work import WorkResult

                        results.append(WorkResult(runtime_root, 'deferred', 'runtime inventory budget exhausted'))
                        break
                    path = runtime_root / child.name
                    if (child.name.startswith('daecore-') and child.name not in pending_names
                            and path.resolve() not in keep_resolved):
                        candidates.append(path)
        results.extend(_release_runtime_trees(
            runtime_root.parent, tuple(candidates), root_identity=(root_info.st_dev, root_info.st_ino),
            deadline=deadline,
        ))
        return [str(result.path) for result in results if result.status not in {'removed', 'absent'}]
    except (OSError, RuntimeError) as exc:
        # Protection uncertainty prevents deletion, not the reporting of a
        # successfully committed activation. Scheduled collection retries saved
        # intents; a later successful update can authorize new retirements.
        return [f'{runtime_root}: {exc}']


def _release_runtime_trees(home: Path, paths: tuple[Path, ...], *, root_identity: tuple[int, int], deadline: float):
    from daecore._exclusive_lock import LockHeldError
    from daecore.inference.profile import ProfileStateError
    from daecore.work import WorkArea, WorkError, WorkResult

    root = home / 'runtime'
    results = []
    if not paths:
        return ()
    jobs = []
    try:
        area = WorkArea.for_publication(home, root / 'current')
        for start in range(0, len(paths), _RUNTIME_GROUP_SIZE):
            if time.monotonic() >= deadline:
                results.append(WorkResult(root, 'deferred', 'runtime retirement budget reached'))
                break
            members = []
            for path in paths[start:start + _RUNTIME_GROUP_SIZE]:
                try:
                    info = path.lstat()
                    if (path.parent != root or not _runtime_retirement_name(path.name) or not stat.S_ISDIR(info.st_mode)
                            or getattr(info, 'st_file_attributes', 0) & 0x400):
                        results.append(WorkResult(path, 'retained', 'runtime entry is outside its physical owner boundary'))
                        continue
                    members.append([path.name, info.st_dev, info.st_ino])
                except FileNotFoundError:
                    results.append(WorkResult(path, 'absent', 'runtime was already removed'))
                except OSError as exc:
                    results.append(WorkResult(path, 'failed', str(exc)))
            if not members:
                continue
            selected = _runtime_retirement_selection(root)
            reference = json.dumps({'schema': _RUNTIME_RETIREMENT_SCHEMA_VERSION, 'root': root_identity,
                                    'selected': selected, 'members': members})
            with area.allocate('runtime-prune', state='resumable', reason='runtime retirement is awaiting its final rename',
                               reference=reference, cleanup_on_exit=False, timeout=0) as work:
                jobs.append(work.path)
                results.extend(_retire_runtime_group(home, work, deadline=deadline))
        for path in jobs:
            if time.monotonic() >= deadline:
                results.append(WorkResult(path, 'deferred', 'runtime removal budget reached'))
                break
            results.append(area.collect_released(path, seconds=deadline - time.monotonic()))
    except (OSError, WorkError, LockHeldError, ProfileStateError) as exc:
        results.append(WorkResult(root, 'deferred' if isinstance(exc, LockHeldError) else 'failed', str(exc)))
    return tuple(results)


def _runtime_retirement_name(name):
    return isinstance(name, str) and len(name) <= 240 and re.fullmatch(r'daecore-[A-Za-z0-9](?:[A-Za-z0-9._+-]*[A-Za-z0-9])?', name) is not None


def _runtime_retirement_selection(root):
    """Distinguish an unchanged selection from leaving it and selecting it again."""
    from daecore.daemon.runtime import pointer_target
    from daecore.work import WorkError

    pointer = root / 'current'
    try:
        before = pointer.lstat()
    except FileNotFoundError:
        if pointer_target(root) is None:
            return None
        raise WorkError('runtime selection changed during retirement') from None
    selected = pointer_target(root)
    after = pointer.lstat()
    identity = (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size)
    if selected is None or identity != (after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size):
        raise WorkError('runtime selection is unreadable or changed during retirement')
    return [str(selected), *identity]


def _runtime_retirement_intent(group):
    from daecore.work import WorkError

    try:
        intent = json.loads(group.reference)
    except (ValueError, TypeError) as exc:
        raise WorkError('runtime retirement reference is unreadable') from exc
    if (not isinstance(intent, dict) or set(intent) != {'schema', 'root', 'selected', 'members'}
            or type(intent['schema']) is not int or intent['schema'] != _RUNTIME_RETIREMENT_SCHEMA_VERSION
            or not isinstance(intent['root'], list) or len(intent['root']) != 2
            or any(type(value) is not int or value < 0 for value in intent['root'])
            or intent['selected'] is not None and (
                not isinstance(intent['selected'], list) or len(intent['selected']) != 5
                or not isinstance(intent['selected'][0], str) or not Path(intent['selected'][0]).is_absolute()
                or any(type(value) is not int or value < 0 for value in intent['selected'][1:]))
            or not isinstance(intent['members'], list) or not 0 < len(intent['members']) <= _RUNTIME_GROUP_SIZE):
        raise WorkError('runtime retirement reference has an invalid format')
    names = set()
    for member in intent['members']:
        if (not isinstance(member, list) or len(member) != 3 or not _runtime_retirement_name(member[0])
                or member[0] in names or any(type(value) is not int or value < 0 for value in member[1:])):
            raise WorkError('runtime retirement contains an invalid file identity')
        names.add(member[0])
    return intent


def _retire_runtime_group(home, group, *, deadline):
    """Retry exact directory identities recorded before the first rename."""
    from daecore.testing.crashpoints import crashpoint
    from daecore.work import WorkError, WorkResult

    intent = _runtime_retirement_intent(group)
    group.payload.mkdir(exist_ok=True)
    payload_info = group.payload.lstat()
    if not stat.S_ISDIR(payload_info.st_mode) or getattr(payload_info, 'st_file_attributes', 0) & 0x400:
        raise WorkError('runtime retirement payload was replaced or linked')
    root = home / 'runtime'
    results = []
    remaining = []
    for name, device, inode in intent['members']:
        path, destination = root / name, group.payload / name
        try:
            selected = _runtime_retirement_selection(root)
            if selected != intent['selected']:
                group.release(reason='a later runtime selection cancelled the remaining retirements')
                return (*results, WorkResult(root, 'retained', 'a later runtime selection owns the remaining directories'))
            pending = durable_pending_target(home)
            if (selected is not None and path.resolve() == Path(selected[0]).resolve()
                    or pending is not None and path.resolve() == pending.resolve()):
                results.append(WorkResult(path, 'retained', 'the current or pending activation cancelled this retirement'))
                continue
            if os.path.lexists(destination):
                info = destination.lstat()
                if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400
                        or (info.st_dev, info.st_ino) != (device, inode)):
                    raise WorkError('staged runtime identity changed')
                continue
            try:
                parent = root.lstat()
            except FileNotFoundError:
                results.append(WorkResult(path, 'absent', 'the released runtime directory is already absent'))
                continue
            if (not stat.S_ISDIR(parent.st_mode) or getattr(parent, 'st_file_attributes', 0) & 0x400
                    or (parent.st_dev, parent.st_ino) != tuple(intent['root'])):
                raise WorkError('runtime directory changed during retirement')
            try:
                info = path.lstat()
            except FileNotFoundError:
                results.append(WorkResult(path, 'absent', 'the released runtime is already absent'))
                continue
            if (not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400
                    or (info.st_dev, info.st_ino) != (device, inode)):
                results.append(WorkResult(path, 'changed', 'the retired directory was replaced; its successor is preserved'))
                continue
            if time.monotonic() >= deadline:
                remaining.append([name, device, inode])
                results.append(WorkResult(path, 'deferred', 'runtime retirement budget reached'))
                continue
            path.rename(destination)
            crashpoint('runtime-prune-detached')
        except (OSError, WorkError) as exc:
            remaining.append([name, device, inode])
            results.append(WorkResult(path, 'failed', str(exc)))
    if remaining:
        group.retain('resumable', reason='runtime retirement is awaiting its final rename',
                     reference=json.dumps({**intent, 'members': remaining}))
    else:
        group.release(reason='runtime retirement finished; the detached installations are disposable')
    return tuple(results)


def _retry_runtime_retirements(home, deadline):
    """Retry existing intents before allocating more work for the same files."""
    from daecore._exclusive_lock import LockHeldError
    from daecore.inference.profile import ProfileStateError
    from daecore.work import WorkArea, WorkError, WorkResult

    primary = WorkArea(home)
    results, pending_names = [], set()
    complete = True
    try:
        for area in (primary, *primary.publication_areas()):
            if not area.root.exists():
                continue
            with os.scandir(area.root) as groups:
                for entry in groups:
                    if time.monotonic() >= deadline:
                        results.append(WorkResult(area.root, 'deferred', 'runtime retirement retry budget reached'))
                        return results, pending_names, False
                    if not re.fullmatch(r'runtime-prune-[0-9a-f]{32}', entry.name):
                        continue
                    path = area.root / entry.name
                    try:
                        if area.retention(path) == 'ready':
                            results.append(area.collect_released(path, seconds=deadline - time.monotonic()))
                            continue
                        with area.open(path, timeout=0) as group:
                            intent = _runtime_retirement_intent(group)
                            results.extend(_retire_runtime_group(home, group, deadline=deadline))
                            # A partially detached batch may still name files
                            # at the source. Never allocate duplicate intents.
                            pending_names.update(member[0] for member in intent['members'])
                        if group.cleanup is not None:
                            results.append(group.cleanup)
                    except FileNotFoundError:
                        continue
                    except (OSError, WorkError, LockHeldError, ProfileStateError) as exc:
                        complete = False
                        results.append(WorkResult(path, 'deferred' if isinstance(exc, LockHeldError) else 'failed', str(exc)))
    except (OSError, WorkError) as exc:
        complete = False
        results.append(WorkResult(primary.root, 'failed', f'runtime retirement inspection: {exc}'))
    return results, pending_names, complete


def collect_runtime_artifacts(home: Path):
    """Retry retired runtime removal; selecting live predecessors stays in update."""
    from daecore.held_lock import acquire_held_lock
    from daecore.operations.context import require_operation_authority
    from daecore.work import WorkResult

    require_operation_authority(Authority.RECOVERY_ARTIFACT, Effect.DESTROY)
    home = Path(home).absolute()
    root = home / 'runtime'
    try:
        root_info = root.lstat()
    except FileNotFoundError:
        root_info = None
        if not (home / 'work').exists():
            return ()
    except OSError as exc:
        return (WorkResult(root, 'failed', str(exc)),)
    if root_info is not None and (not stat.S_ISDIR(root_info.st_mode) or getattr(root_info, 'st_file_attributes', 0) & 0x400):
        return (WorkResult(root, 'failed', 'runtime directory was replaced or linked'),)
    with contextlib.ExitStack() as locks:
        for path in (update_lock_path(home), home / 'runtime-update.lock'):
            lock = acquire_held_lock(path, purpose='retired-runtime-cleanup')
            if lock is None:
                return (WorkResult(root, 'deferred', 'a runtime transition is active'),)
            locks.enter_context(lock)
        if any(os.path.lexists(path) for path in (
            home / JOURNAL_FILENAME, home / 'runtime-update.json', root / 'current.rollback',
        )):
            return (WorkResult(root, 'retained', 'a runtime transition still has recovery references'),)
        from daecore.daemon.runtime import pointer_target

        selected = pointer_target(root)
        if selected is None and os.path.lexists(root / 'current'):
            return (WorkResult(root, 'failed', 'runtime pointer is unreadable'),)
        deadline = time.monotonic() + 2.0
        results, pending_names, complete = _retry_runtime_retirements(home, deadline)
        if not complete or root_info is None:
            return tuple(results)
        candidates = []
        try:
            with os.scandir(root) as children:
                for count, child in enumerate(children):
                    if count >= 4096 or time.monotonic() >= deadline:
                        results.append(WorkResult(root, 'deferred', 'runtime inventory budget exhausted'))
                        break
                    if (child.name.startswith('daecore-') and child.name.endswith('.gc-tmp')
                            and child.name not in pending_names):
                        path = root / child.name
                        if selected is not None and path.resolve() == selected.resolve():
                            results.append(WorkResult(path, 'retained', 'the current pointer still selects this runtime'))
                            continue
                        candidates.append(path)
        except OSError as exc:
            results.append(WorkResult(root, 'failed', str(exc)))
        results.extend(_release_runtime_trees(home, tuple(candidates), root_identity=(root_info.st_dev, root_info.st_ino), deadline=deadline))
        return tuple(results)


def _emit_flip_event(
    *,
    target_version: str,
    target_dir: Path,
    prior_dir: Path | None,
) -> None:
    """Record a runtime promotion to daemon_events.jsonl.

    Best-effort: a failed write does not roll back the flip — the on-disk
    pointer is the durable artifact. ``prior_dir`` surfaces the replaced
    target on the event record.
    """
    try:
        from daecore.observability.event_log import append_daemon_event

        append_daemon_event(
            "update.installed",
            "info",
            target_version=target_version,
            target_dir=str(target_dir),
            prior_dir=str(prior_dir) if prior_dir is not None else None,
        )
    except Exception:  # noqa: BLE001 untriaged
        pass


def _emit_rollback_event(
    *,
    target_dir: object,
    prior_dir: object,
) -> None:
    """Record a verified predecessor restoration to daemon_events.jsonl.

    Best-effort diagnostic evidence, like :func:`_emit_flip_event`: the
    restored pointer is the durable artifact, and a failed write never
    changes the restoration outcome. ``target_dir`` is the predecessor the
    installation returned to; ``prior_dir`` is the abandoned candidate.
    Nothing fires when no predecessor target is recorded (a first adoption
    has nothing to return to).
    """
    if target_dir is None:
        return
    try:
        from daecore.observability.event_log import append_daemon_event

        append_daemon_event(
            "update.rollback",
            "info",
            target_version=None,
            target_dir=str(target_dir),
            prior_dir=str(prior_dir) if prior_dir is not None else None,
        )
    except Exception:  # noqa: BLE001 untriaged
        pass


# === Transactions =============================================================


@dataclass(frozen=True)
class UpdateActivationRequest:
    """One resolved update transition, as planned by the CLI adapter.

    The CLI selects artifact, version, and operator options. The candidate
    resolves its own registered profile and data migrations.
    """

    target_version: str
    candidate_version: str
    requirement_version: str
    runtime_root: Path
    requested_mode: str
    requested_source: str
    skip_models: bool
    restart_daemon: bool
    predecessor_exe: str | None
    new_update_state: dict
    pip_install: Callable[[Path, str], None] | None = None
    explicit_accelerator: bool = False


@dataclass(frozen=True)
class ActivationOutcome:
    """Typed result of one runtime-activation transaction.

    ``status`` values and their guarantees:

    - ``committed`` — the new pair is active, verified, and durable; every
      transition-only predecessor artifact (journal, rollback marker) is
      cleared. Ordinary collection runs afterward while retaining the
      immediate predecessor for one later successful commit.
    - ``committed-incomplete`` — data is committed and admission reopened;
      startup or cleanup needs a forward retry. It cannot restore old data.
    - ``failed`` — the transition stopped before any authoritative change;
      the active pair never moved.
    - ``failed-restored`` — the transition failed after an authoritative
      change and the exact predecessor pair was restored (and, where a daemon
      had been running, restarted and verified).
    - ``restoration-failed`` — the transition failed AND automatic
      restoration could not complete; the transition journal remains, marked
      ``restoring``, and re-running the transition resumes recovery. This is
      never an ordinary failure and must never be rendered as one.
    - ``refused-downgrade`` — the candidate is older than the running daemon;
      nothing was stopped or moved.
    - ``refused-busy`` / ``refused-maintenance`` / ``refused-state`` — the
      transition could not begin (concurrent transition, lifecycle
      maintenance, or invalid current state); nothing changed.
    """

    status: str
    detail: str
    target_dir: Path | None = None
    reused_existing: bool = False
    daemon_restarted: bool = False
    recovered_at_start: str | None = None
    maintenance_payload: dict | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ActivationSeams:
    """Injection points for the transaction's process boundaries.

    Production defaults spawn real subprocesses and touch the real daemon;
    tests inject these to drive every failure class without a live system.
    Real-process crash drills use the defaults.
    """

    install: Callable | None = None
    validate_candidate: Callable | None = None
    runtime_version: Callable | None = None
    snapshot_alive: Callable | None = None
    stop_daemon: Callable | None = None
    wait_down: Callable | None = None
    publish_relay: Callable | None = None
    restart_daemon: Callable | None = None
    verify_daemon: Callable | None = None


def _noop_notify(kind: str, label: str, detail: str | None = None) -> None:
    return None


def _guarded_notify(notify):
    """Progress reporting must never abort a transaction mid-move.

    A notifier writes to a stream the transaction does not control; a closed
    pipe raising between a pointer flip and its verification would abandon
    authoritative state over a cosmetic failure. Interrupts still propagate —
    only ordinary exceptions are swallowed.
    """
    def _notify(kind: str, label: str, detail: str | None = None) -> None:
        try:
            notify(kind, label, detail)
        except Exception:  # noqa: BLE001 - reporting must not abort the move
            return None

    return _notify


def restart_runtime_daemon(exe: str) -> bool:
    """Start a verified daemon through ``exe restart``; True on success.

    The default restart seam. Like the other process boundaries
    (:func:`request_daemon_stop`, :func:`wait_for_daemon_absence`,
    :func:`verify_activated_daemon`) it resolves through this module's
    namespace at transaction time, so tests reach it as a module attribute
    when they cannot inject :class:`ActivationSeams` directly.
    """
    from daecore.subprocesses import no_window_kwargs

    env = {**os.environ}
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    try:
        return (
            subprocess.run(
                [exe, "restart"],
                capture_output=True,
                env=env,
                timeout=120.0,
                check=False,
                **no_window_kwargs(),
            ).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        return False


def _default_snapshot_alive() -> bool:
    from daecore.daemon.status import build_snapshot

    return bool(build_snapshot().get("alive"))


def _resolved_seams(seams: ActivationSeams | None) -> ActivationSeams:
    from daecore.daemon import runtime
    from daecore.daemon import update as daemon_update
    from daecore.daemon.identity import runtime_version_for_install

    seams = seams or ActivationSeams()
    return ActivationSeams(
        install=seams.install or daemon_update.install_side_by_side,
        validate_candidate=(
            seams.validate_candidate or daemon_update.validate_runtime_candidate
        ),
        runtime_version=seams.runtime_version or runtime_version_for_install,
        snapshot_alive=seams.snapshot_alive or _default_snapshot_alive,
        stop_daemon=seams.stop_daemon or request_daemon_stop,
        wait_down=seams.wait_down or wait_for_daemon_absence,
        publish_relay=seams.publish_relay or runtime.publish_relay,
        restart_daemon=seams.restart_daemon or restart_runtime_daemon,
        verify_daemon=seams.verify_daemon or verify_activated_daemon,
    )


def _candidate_exe(candidate: Path, name: str = "daecore") -> str:
    sub = "Scripts" if os.name == "nt" else "bin"
    suffix = ".exe" if os.name == "nt" else ""
    return str(candidate / sub / f"{name}{suffix}")


def _classify_current_pointer(runtime_root: Path) -> tuple[Path | None, str | None]:
    """Read and classify the current runtime pointer before any staging.

    Returns ``(target, refusal)``. A missing pointer is a valid first
    adoption. A pointer whose target escapes the runtime root is foreign; a
    pointer that resolves to itself is self-targeting; both refuse with the
    exact repair. A pointer whose target no longer exists is a repairable
    BROKEN state and proceeds — activation repairs it, and restoration
    restores the exact prior pointer bytes.
    """
    from daecore.daemon import runtime as runtime_mod

    pointer = runtime_root / "current"
    target = runtime_mod.pointer_target(runtime_root)
    if target is None:
        if pointer.exists() or pointer.is_symlink():
            return None, (
                "the runtime pointer exists but cannot be read; run "
                "`daecore doctor` before updating"
            )
        return None, None
    try:
        resolved = Path(target).resolve()
        if resolved == pointer.resolve():
            return target, (
                "the runtime pointer targets itself; run `daecore doctor` "
                "before updating"
            )
        resolved.relative_to(runtime_root.resolve())
    except ValueError:
        return target, (
            f"the runtime pointer targets {target}, outside the managed "
            "runtime directory; run `daecore doctor` before updating"
        )
    except OSError:
        return target, (
            "the runtime pointer could not be resolved; run `daecore doctor` "
            "before updating"
        )
    return target, None


def run_update_transition(
    request: UpdateActivationRequest,
    *,
    notify: Callable[[str, str, str | None], None] | None = None,
    seams: ActivationSeams | None = None,
    update_lock=None,
) -> ActivationOutcome:
    """Stage only, then let the exact candidate own fenced activation and data."""
    from daecore.daemon import update as daemon_update
    from daecore.daemon import update_transaction

    notify = _guarded_notify(notify or _noop_notify)
    resolved = _resolved_seams(seams)
    owns_lock = update_lock is None
    lock = update_lock or daemon_update.acquire_update_lock(update_lock_path())
    if lock is None:
        return ActivationOutcome('refused-busy', 'another update holds update.lock')
    try:
        if not lock.is_held or not _paths_match(str(lock.path), update_lock_path()):
            return ActivationOutcome('refused-state', 'the supplied update lock is not held')
        if update_transaction.active_path().exists():
            return update_transaction.recover_pending(update_lock=lock)
        with _transition_authority():
            from daecore.inference.profile import load_state_strict

            load_state_strict()
            recovered = recover_incomplete_transition(update_lock_held=True, relay_restore=resolved.publish_relay)
            if request.runtime_root.resolve() != (paths.home() / 'runtime').resolve():
                return ActivationOutcome('refused-state', 'candidate runtime root is outside this installation')
            current, refusal = _classify_current_pointer(request.runtime_root)
            if refusal:
                return ActivationOutcome('refused-state', refusal)
            if current is not None and current.exists():
                from daecore.daemon.version_policy import is_downgrade
                version = _current_runtime_version(resolved, current)
                if version is None:
                    return ActivationOutcome('refused-state', 'active package identity is unreadable')
                if is_downgrade(request.candidate_version, version):
                    return ActivationOutcome('refused-downgrade', f'the active runtime is {version}; candidate {request.candidate_version} is older')

            def validate(candidate):
                resolved.validate_candidate(candidate)
                version = resolved.runtime_version(candidate)
                if version is None or not _same_public_version(version, request.candidate_version):
                    raise RuntimeError('candidate package version does not match the selected artifact')
                provenance = daemon_update.update_state_from_payload(request.new_update_state)
                if not _paths_match(provenance.runtime_target, candidate) or not _same_public_version(provenance.installed_version, version):
                    raise RuntimeError('candidate provenance does not match its installed payload')
                update_transaction.verify_protocol(candidate)

            notify('stage', 'Installing the updated runtime', 'the current installation stays available')
            staged = resolved.install(
                target_version=request.target_version, requirement_version=request.requirement_version,
                runtime_root=request.runtime_root, pip_install=request.pip_install, validate=validate,
            )
            if staged.status == 'error' or staged.target_dir is None:
                return ActivationOutcome('failed', staged.detail)
            journal_id = update_transaction.prepare_request(
                request, staged.target_dir, explicit_accelerator=request.explicit_accelerator,
            )
        notify('stage', 'Starting the update', 'progress follows below')
        outcome = update_transaction.dispatch(update_lock=lock, journal_id=journal_id)
        return replace(outcome, reused_existing=staged.reused_existing, recovered_at_start=recovered)
    except Exception as exc:  # noqa: BLE001 untriaged
        return ActivationOutcome(
            'restoration-failed' if update_transaction.active_path().exists() else 'failed',
            f'{type(exc).__name__}: {exc}',
        )
    finally:
        if owns_lock:
            lock.release()


def _release_once(lease) -> Callable[[], None]:
    """Wrap a lease so its release runs exactly once across every path.

    The lifecycle lease must be released before the daemon restarts (a spawn
    under an active maintenance lease is refused), but the surrounding
    transaction also releases on its error paths; one guard keeps both honest.
    """
    state = {"released": False}

    def _release() -> None:
        if state["released"]:
            return
        state["released"] = True
        try:
            lease.release()
        except Exception:  # noqa: BLE001 - a release failure must not mask outcomes
            pass

    return _release


class _PairSwap:
    """The authoritative window for a recorded predecessor pair completion.

    Owns the sequence between the journal write and the commit: stop the
    daemon, move the pair, restart and verify, then commit — with one
    restoration engine for every clean failure inside the window.
    """

    def __init__(
        self,
        *,
        journal: TransitionJournal,
        notify,
        seams: ActivationSeams,
        release_lease,
        predecessor_exe: str | None,
        restart_requested: bool,
    ) -> None:
        self.journal = journal
        self.notify = notify
        self.seams = seams
        self.release_lease = release_lease
        self.predecessor_exe = predecessor_exe
        self.restart_requested = restart_requested

    def verify_and_commit(
        self,
        *,
        candidate: Path,
        expected_profile: str,
        gc_root: Path | None,
        extra_keep: set[Path] | None = None,
        candidate_already_running: bool = False,
    ) -> ActivationOutcome:
        """Prove the moved pair before committing.

        With a restart the proof is the restarted daemon's verified identity
        and profile; without one (declined, or no daemon had been running) it
        is the pointer readback and the strict record read naming the
        candidate. Either proof failing restores the predecessor.
        """
        from daecore.testing.crashpoints import crashpoint

        try:
            self.release_lease()
            restarted = False
            if self.restart_requested:
                if candidate_already_running:
                    restarted = True
                else:
                    self.notify(
                        "stage", "Restarting daemon", "new runtime serves immediately",
                    )
                    restarted = self.seams.restart_daemon(_candidate_exe(candidate))
                if restarted and not self.seams.verify_daemon(
                    _candidate_exe(candidate), expected_profile,
                ):
                    restarted = False
                if restarted and not self._verify_moved_pair(
                    candidate, expected_profile,
                ):
                    restarted = False
                if not restarted:
                    return self.restore_pair(
                        "runtime installed but verified startup did not succeed; "
                        "the previous runtime was restored",
                    )
            else:
                # Restart was explicitly declined or no daemon had been running:
                # commit rests on the non-daemon reads — the pointer readback and
                # the strict record read naming the candidate.
                if not self._verify_moved_pair(candidate, expected_profile):
                    return self.restore_pair(
                        "the moved pair did not read back consistently; the "
                        "previous runtime was restored",
                    )
        except BaseException as exc:
            outcome = self.restore_pair(
                f"activation verification failed: {exc}",
            )
            if not isinstance(exc, Exception):
                raise
            return outcome
        try:
            crashpoint("activation-daemon-verified")
            self._commit(candidate, gc_root, extra_keep or set())
        except BaseException as exc:
            outcome = self.restore_pair(
                f"activation verified but could not commit: {exc}",
            )
            if not isinstance(exc, Exception):
                raise
            return outcome
        return ActivationOutcome(
            status="committed",
            detail="runtime updated and current",
            daemon_restarted=restarted,
        )

    def _verify_moved_pair(self, candidate: Path, expected_profile: str) -> bool:
        from daecore.daemon import runtime as runtime_mod
        from daecore.inference import profile as execution_profile

        current = runtime_mod.current_target()
        if current is None or not _paths_match(str(candidate), current):
            return False
        try:
            record = execution_profile.load_state_strict()
        except execution_profile.ProfileError:
            return False
        if record is None:
            return False
        if (
            record.active_profile != expected_profile
            or not _profile_payload_matches(record.payload(), self.journal.new_record)
            or not _paths_match(
                str(record.active_runtime.get("runtime_target") or ""), candidate,
            )
        ):
            return False
        if self.journal.phase == "pair-activation":
            from daecore.storage.index.pointer import read_pointer

            pointer = read_pointer(Path(str(self.journal.index_base)))
            return pointer is not None and _paths_match(
                self.journal.new_index_target, pointer.path,
            )
        return True

    def _commit(
        self, candidate: Path, gc_root: Path | None, extra_keep: set[Path],
    ) -> None:
        """Make the new pair durable and clear transition-only state.

        Order matters: verification has decided the pair, but the journal stays
        until transition-only cleanup succeeds. The rollback marker clears
        first; then clearing the journal is the final commit point. A crash or
        write failure before that point still leaves the exact predecessor in
        the journal, so recovery can restore it. Runtime collection is
        post-commit best effort.
        """
        rollback_marker = (
            gc_root / "current.rollback"
            if gc_root is not None
            else paths.home() / "runtime" / "current.rollback"
        )
        _commit_update_provenance(self.journal)
        _unlink_durably(rollback_marker)
        from daecore.testing.crashpoints import crashpoint

        crashpoint("activation-rollback-marker-cleared")
        clear_transition_journal()
        if gc_root is not None:
            try:
                keep = {candidate} | extra_keep
                # A just-stopped predecessor may still have short-lived console
                # or relay processes importing from it. Windows commonly refuses
                # the rename, but POSIX permits renaming and deleting open files;
                # keep one predecessor generation explicitly and let the next
                # committed update collect it. This is a safety grace, not an
                # operator rollback window: the marker is already gone.
                if self.journal.old_runtime_target is not None:
                    keep.add(Path(self.journal.old_runtime_target))
                pending_target = durable_pending_target()
                if pending_target is not None:
                    keep.add(pending_target)
                locked = gc_runtimes(gc_root, keep=keep)
            except Exception as exc:  # noqa: BLE001 - committed; retain all
                self.notify(
                    "warn",
                    "runtime gc",
                    f"collection skipped; runtime custody was unreadable ({exc})",
                )
                return
            if locked:
                self.notify(
                    "warn",
                    "runtime gc",
                    f"{len(locked)} dir(s) still in use — kept",
                )

    def restore_pair(self, reason: str) -> ActivationOutcome:
        """Restore and verify the exact predecessor pair, or say so truthfully."""
        from daecore.testing.crashpoints import crashpoint

        self.notify("warn", "activation rollback", reason)
        notes: list[str] = []
        try:
            self.journal = _mark_restoring(self.journal, None)
            crashpoint("activation-restoring")
            # A failed verification can leave a candidate daemon half up;
            # restoring under a live daemon would move pointers beneath it.
            try:
                if self.seams.snapshot_alive():
                    self.seams.stop_daemon(replacement_version=None)
                    self.seams.wait_down()
            except (RuntimeError, OSError) as exc:
                raise RuntimeError(
                    f"the candidate daemon could not be stopped: {exc}"
                ) from exc
            runtime_current, runtime_restore, index_current, index_restore = (
                _recovery_seams(None, None, None, None)
            )
            _restore_pair_state(
                self.journal,
                None,
                runtime_current=runtime_current,
                runtime_restore=runtime_restore,
                index_current=index_current,
                index_restore=index_restore,
            )
            if self.journal.relay_replacement_started:
                predecessor_root = _predecessor_runtime_root(self.journal)
                if predecessor_root is None:
                    raise RuntimeError(
                        "the predecessor runtime was not recorded for relay restoration"
                    )
                self.seams.publish_relay(predecessor_root)
            restored_ok = True
            # The pointer moves are done; release the lifecycle lease before
            # any restart, or the spawned daemon refuses its own startup
            # against the maintenance gate this transaction still holds.
            self.release_lease()
            # Compensation restores the state that existed before the
            # transaction. Declining a candidate restart does not authorize a
            # failed transition to leave a previously running predecessor down.
            if self.journal.daemon_was_running:
                exe = self._predecessor_executable()
                if exe is None:
                    notes.append(
                        "no predecessor executable is recorded; start the "
                        "daemon with `daecore restart`"
                    )
                else:
                    if not self.seams.restart_daemon(exe):
                        restored_ok = False
                        notes.append(
                            "the previous daemon did not restart; run "
                            "`daecore restart`"
                        )
                    elif not self.seams.verify_daemon(
                        exe, self._previous_profile_id(),
                    ):
                        restored_ok = False
                        notes.append(
                            "the restored daemon did not verify its profile "
                            "state; run `daecore doctor`"
                        )
            if not restored_ok:
                # The pair state is back, but the restored service is not
                # proven. Keep the journal so the next run re-verifies.
                return ActivationOutcome(
                    status="restoration-failed",
                    detail=(
                        f"{reason}; the predecessor pair was restored but its "
                        "daemon could not be verified. The transition journal "
                        "was preserved; re-run `daecore update` to resume "
                        "recovery"
                    ),
                    notes=tuple(notes),
                )
            _emit_rollback_event(
                target_dir=self.journal.old_runtime_target,
                prior_dir=self.journal.new_runtime_target,
            )
            clear_transition_journal()
            return ActivationOutcome(
                status="failed-restored",
                detail=(
                    f"{reason}; the exact previous runtime and profile record "
                    "are active again"
                ),
                notes=tuple(notes),
            )
        except BaseException as exc:  # noqa: BLE001 - restoration must report truthfully
            notes.append(str(exc))
            outcome = ActivationOutcome(
                status="restoration-failed",
                detail=(
                    f"{reason}; automatic restoration could not complete "
                    f"({exc}). The transition journal was preserved; re-run "
                    "`daecore update` to resume recovery, or run "
                    "`daecore doctor`"
                ),
                notes=tuple(notes),
            )
            if not isinstance(exc, Exception):
                raise
            return outcome

    def _predecessor_executable(self) -> str | None:
        return (
            _journal_predecessor_executable(self.journal)
            or self.predecessor_exe
        )

    def _previous_profile_id(self) -> str | None:
        if self.journal.previous_record is None:
            return None
        value = self.journal.previous_record.get("active_profile")
        return str(value) if value else None


# === Pair completion (staged embedding-contract transitions) ==================


class PairActivationSession:
    """Commit one candidate runtime and index generation as a recoverable pair.

    Runs inside the staged candidate (the sealed completion route). The build
    core invokes :meth:`activate` at its publication boundary — one journal
    then binds the runtime pointer, index generation, and profile record
    while the daemon is stopped, and every clean failure inside restores the
    complete previous pair before the exception surfaces. The build's caller
    invokes :meth:`verify_or_rollback` after any offline fence has released:
    the candidate daemon is started and verified, and only then does the
    transition commit — clearing the journal and rollback marker, then
    collecting older runtimes while keeping one immediate predecessor as a
    process-safety grace. A failed verification restores and verifies the
    predecessor pair instead.
    """

    def __init__(
        self,
        plan: PendingCompletionPlan,
        previous_record,
        *,
        notify: Callable[[str, str, str | None], None] | None = None,
        seams: ActivationSeams | None = None,
    ) -> None:
        self.plan = plan
        self.previous_record = previous_record
        self.notify = _guarded_notify(notify or _noop_notify)
        self.seams = _resolved_seams(seams)
        self.journal: TransitionJournal | None = None
        self.daemon_was_running: bool | None = None
        self.outcome: ActivationOutcome | None = None
        self._lock = None
        self._release_lease: Callable[[], None] = lambda: None

    @property
    def activated(self) -> bool:
        return self.journal is not None

    def capture_daemon_state(self) -> None:
        if self.daemon_was_running is not None:
            return
        try:
            self.daemon_was_running = bool(self.seams.snapshot_alive())
        except Exception as exc:  # noqa: BLE001 - uncertainty must block a flip
            raise RuntimeError(
                f"daemon state could not be inspected before pair activation: {exc}"
            ) from exc

    def _acquire_authorities(self) -> None:
        from daecore.daemon import update as daemon_update
        from daecore.lifecycle_gate import (
            LifecycleGateError,
            LifecycleMode,
            acquire_lifecycle_lease,
        )

        self._lock = daemon_update.acquire_update_lock(update_lock_path())
        if self._lock is None:
            raise RuntimeError(
                "another runtime transition is already in progress; retry "
                "after it finishes"
            )
        try:
            attempt = acquire_lifecycle_lease(
                LifecycleMode.MAINTENANCE, operation="update",
            )
        except (LifecycleGateError, OSError) as exc:
            self._release_lock()
            raise RuntimeError(
                f"lifecycle control unavailable: {type(exc).__name__}: {exc}"
            ) from exc
        if attempt.lease is None:
            decision = attempt.decision
            if (
                decision.owner_pid == os.getpid()
                and decision.mode is LifecycleMode.MAINTENANCE
            ):
                # The offline maintenance fence in this process already owns
                # the exclusion this lease provides and releases it on scope
                # exit; a second in-process acquisition can only refuse
                # itself.
                self._release_lease = lambda: None
                return
            self._release_lock()
            raise RuntimeError(
                "lifecycle maintenance is active; the pair activation was "
                "refused"
            )
        self._release_lease = _release_once(attempt.lease)

    def _release_lock(self) -> None:
        handle = self._lock
        self._lock = None
        if handle is not None:
            handle.release()

    def activate(
        self,
        base: Path,
        target: Path,
        encryption_key: bytes | None,
        *,
        expected_source_rebuild_nonce=_NO_SOURCE_REBUILD_NONCE,
        source_drift_validator: Callable[[], object] | None = None,
    ):
        """Move runtime pointer, index generation, and record as one pair.

        Invoked by the build core at its publication boundary in place of a
        plain generation commit. Returns the committed index pointer; any
        clean failure restores the previous complete pair and re-raises.
        """
        self._acquire_authorities()
        entered = False
        try:
            with _transition_authority():
                entered = True
                return self._activate_under_authority(
                    base,
                    target,
                    encryption_key,
                    expected_source_rebuild_nonce=expected_source_rebuild_nonce,
                    source_drift_validator=source_drift_validator,
                )
        except BaseException:
            # ``_activate_under_authority`` settles its own failures, but an
            # operation-scope entry failure happens before that owner runs.
            if not entered:
                self.rollback()
            raise

    def _activate_under_authority(
        self,
        base: Path,
        target: Path,
        encryption_key: bytes | None,
        *,
        expected_source_rebuild_nonce,
        source_drift_validator,
    ):
        from daecore.daemon import runtime as runtime_mod
        from daecore.inference.profile import state as profile_state
        from daecore.storage.index import generations
        from daecore.storage.index import pointer as _pointer
        from daecore.testing.crashpoints import crashpoint

        stopped = False
        old_runtime = None
        try:
            self.capture_daemon_state()
            authoritative = profile_state.load_state_strict()
            if authoritative is None or not _profile_payload_matches(
                authoritative.payload(), self.previous_record.payload(),
            ):
                raise RuntimeError(
                    "the pending execution-profile record changed before "
                    "activation; rerun `daecore refresh`"
                )
            candidate_version = self.seams.runtime_version(self.plan.candidate)
            if candidate_version is None or not _same_public_version(
                candidate_version, self.plan.candidate_version,
            ):
                raise RuntimeError(
                    "the staged candidate identity changed before activation; "
                    "rerun `daecore update --accelerator auto`"
                )
            old_pointer = _pointer.read_pointer(base)
            if old_pointer is None:
                raise RuntimeError(
                    "pending profile transition has no served generation"
                )
            old_runtime = runtime_mod.current_target()
            if old_runtime is not None and old_runtime.exists():
                from daecore.daemon.version_policy import is_downgrade

                current_version = _current_runtime_version(
                    self.seams, old_runtime,
                )
                if current_version is None:
                    raise RuntimeError(
                        "the active runtime has no verifiable Daecore package "
                        "identity; run `daecore doctor` before completing the "
                        "profile transition"
                    )
                if is_downgrade(
                    self.plan.candidate_version, current_version,
                ):
                    raise DowngradeRefusedError(
                        f"the active runtime is {current_version} and the "
                        f"staged candidate is {self.plan.candidate_version}; "
                        "rerun `daecore update --accelerator auto`"
                    )
            from daecore.daemon import update as daemon_update

            candidate_update = daemon_update.update_state_from_payload(
                self.plan.update_state,
            )
            pending_update = daemon_update.read_pending_update_state()
            if (
                pending_update is None
                or daemon_update.update_state_payload(pending_update)
                != self.plan.update_state
                or not _paths_match(
                    candidate_update.runtime_target, self.plan.candidate,
                )
                or not _same_public_version(
                    candidate_update.installed_version,
                    self.plan.candidate_version,
                )
            ):
                raise RuntimeError(
                    "pending update provenance changed before activation; "
                    "rerun `daecore update --accelerator auto`"
                )
            previous_update = daemon_update.read_update_state()
            new_record = self.plan.activation_record()
            journal = TransitionJournal(
                phase="pair-activation",
                status="activating",
                owner_pid=os.getpid(),
                daemon_was_running=bool(self.daemon_was_running),
                old_runtime_target=(
                    str(old_runtime) if old_runtime is not None else None
                ),
                old_runtime_executable=(
                    _candidate_exe(old_runtime) if old_runtime is not None else None
                ),
                new_runtime_target=str(self.plan.candidate),
                new_record=new_record.payload(),
                previous_record=self.previous_record.payload(),
                new_update_state=self.plan.update_state,
                previous_update_state=(
                    daemon_update.update_state_payload(previous_update)
                    if previous_update is not None
                    else None
                ),
                previous_pending_update_state=(
                    daemon_update.update_state_payload(pending_update)
                ),
                index_base=str(base),
                old_index_target=str(old_pointer.path),
                new_index_target=str(target),
            )
            write_transition_journal(journal)
            self.journal = journal
            crashpoint("profile-pair-journal-written")
            stopped = self.seams.stop_daemon(
                replacement_version=self.plan.candidate_version,
            )
            self.seams.wait_down()
            if stopped and not journal.daemon_was_running:
                journal = replace(journal, daemon_was_running=True)
                write_transition_journal(journal)
                self.daemon_was_running = True
            # The rebuild ran while sources could still change; prove the
            # served inputs are exactly what the candidate re-embedded
            # before any pointer moves. The daemon is stopped, so nothing
            # can race these reads.
            if source_drift_validator is not None:
                drift = source_drift_validator()
                if drift is not None:
                    raise RuntimeError(
                        f"corpus sources changed while the profile index was "
                        f"being rebuilt ({drift}); the old runtime and index "
                        "remain active. Rerun `daecore refresh`"
                    )
            self._verify_source_generation(
                base,
                _pointer.read_pointer(base),
                expected_source_rebuild_nonce=expected_source_rebuild_nonce,
            )
        except BaseException:
            # The pair has not moved, but shutdown may already have completed.
            # Use the same restoration owner as post-move failures so the
            # durable pending record survives and the journal clears only
            # after a previously running predecessor is restarted and proved.
            self.rollback()
            raise
        try:
            self.journal = _publish_candidate_relay(
                self.journal, self.seams, self.plan.candidate,
            )
            runtime_mod.flip_to(self.plan.candidate)
            crashpoint("profile-pair-runtime-flipped")
            pointer = generations.commit_generation(
                base, target, encryption_key=encryption_key,
            )
            crashpoint("profile-pair-index-flipped")
            profile_state.restore_record(new_record)
            crashpoint("profile-pair-state-recorded")
        except BaseException:
            # A live exception has not reached daemon verification, so it
            # always returns to the previous complete pair. Crash recovery
            # uses pointer observation because no process remains to make
            # this explicit choice.
            self.rollback()
            raise
        self._release_lease()
        return pointer

    def _verify_source_generation(
        self,
        base: Path,
        old_pointer,
        *,
        expected_source_rebuild_nonce,
    ) -> None:
        if old_pointer is None:
            raise RuntimeError(
                "pending profile transition has no served generation"
            )
        if (
            self.plan.served_generation is not None
            and old_pointer.generation != self.plan.served_generation
        ):
            raise RuntimeError(
                "served index changed after profile staging; rerun "
                "`daecore update --accelerator auto`"
            )
        if expected_source_rebuild_nonce is _NO_SOURCE_REBUILD_NONCE:
            return
        if not isinstance(expected_source_rebuild_nonce, str) or not (
            expected_source_rebuild_nonce
        ):
            raise RuntimeError(
                "the served index has no change marker; run "
                "`daecore refresh --all` before switching profiles"
            )
        from daecore.storage.index import connections, metadata

        # Exclusion here comes from the daemon stop above, not from an empty
        # WAL. A predecessor that had to be terminated leaves an
        # uncheckpointed WAL behind, and refusing to read it would abandon a
        # finished rebuild over a sidecar the stop already made safe. The
        # committed snapshot is the nonce the build core compared against.
        connection = connections.open_db_readonly(base, allow_wal=True)
        try:
            current_nonce = metadata.get_meta(connection, "rebuild_nonce")
        finally:
            connection.close()
        if current_nonce != expected_source_rebuild_nonce:
            raise RuntimeError(
                "the served index changed while its replacement was being "
                "built; the old runtime and index remain active. Rerun "
                "`daecore refresh`"
            )

    def _restart_runtime(self, runtime_dir: Path | None) -> bool:
        exe = (
            _candidate_exe(Path(str(runtime_dir)))
            if runtime_dir is not None
            else "daecore"
        )
        restarted = self.seams.restart_daemon(exe)
        if not restarted:
            self.notify(
                "warn", "previous daemon did not restart", "run `daecore restart`",
            )
        return restarted

    def verify_or_rollback(
        self, *, candidate_already_running: bool = False,
    ) -> bool:
        """Verify the restarted candidate daemon and commit, or restore.

        Called after any offline fence has released. Returns ``True`` on a
        committed pair; ``False`` leaves either the restored predecessor pair
        (``outcome.status == 'failed-restored'``) or, when restoration itself
        could not complete, a preserved ``restoring`` journal
        (``outcome.status == 'restoration-failed'``).
        """
        journal = self.journal
        if journal is None:
            self._release_lock()
            return False
        swap = _PairSwap(
            journal=journal,
            notify=self.notify,
            seams=self.seams,
            release_lease=self._release_lease,
            predecessor_exe=None,
            restart_requested=bool(journal.daemon_was_running),
        )
        try:
            with _transition_authority():
                result = swap.verify_and_commit(
                    candidate=self.plan.candidate,
                    expected_profile=self.plan.profile_id,
                    gc_root=paths.home() / "runtime",
                    candidate_already_running=candidate_already_running,
                )
        finally:
            self._release_lock()
        self.outcome = result
        if result.status == "committed":
            update_state = self.plan.update_state
            from daecore.daemon import update as daemon_update

            committed = daemon_update.update_state_from_payload(update_state)
            _emit_flip_event(
                target_version=committed.installed_version,
                target_dir=self.plan.candidate,
                prior_dir=(
                    Path(journal.old_runtime_target)
                    if journal.old_runtime_target is not None
                    else None
                ),
            )
        # Only a preserved journal (a failed restoration) keeps this session
        # pointing at transition state; committed and restored transitions
        # both settled it.
        self.journal = (
            swap.journal if result.status == "restoration-failed" else None
        )
        return result.status == "committed"

    def rollback(self) -> bool:
        """Restore the previous pair and, when needed, its daemon."""
        journal = self.journal
        if journal is None:
            self._release_lease()
            self._release_lock()
            return True
        swap = _PairSwap(
            journal=journal,
            notify=self.notify,
            seams=self.seams,
            release_lease=self._release_lease,
            predecessor_exe=None,
            restart_requested=bool(journal.daemon_was_running),
        )
        try:
            with _transition_authority():
                result = swap.restore_pair("the pair activation was abandoned")
        finally:
            self._release_lease()
            self._release_lock()
        self.outcome = result
        self.journal = (
            swap.journal if result.status == "restoration-failed" else None
        )
        return result.status == "failed-restored"


def durable_pending_target(home: Path | None = None) -> Path | None:
    """The staged pending candidate's runtime dir, protected from collection.

    Raises when the pending state cannot be read: collection is the one
    destructive step of a commit, so an unreadable protection list must skip
    collection rather than proceed without it.
    """
    from daecore.inference import profile as execution_profile

    record = execution_profile.load_state(home).record
    if record is None or record.pending is None:
        return None
    target = record.pending.get("runtime_target")
    return Path(str(target)) if target else None


__all__ = [
    "ActivationError",
    "ActivationOutcome",
    "ActivationSeams",
    "DowngradeRefusedError",
    "JOURNAL_FILENAME",
    "PairActivationSession",
    "PendingCompletionPlan",
    "PendingCompletionResult",
    "complete_pending_profile",
    "TransitionJournal",
    "UpdateActivationRequest",
    "clear_transition_journal",
    "durable_pending_target",
    "gc_runtimes",
    "journal_owned_by_live_process",
    "journal_path",
    "plan_pending_completion",
    "read_transition_journal",
    "recover_at_daemon_boot",
    "recover_incomplete_transition",
    "request_daemon_stop",
    "restart_runtime_daemon",
    "run_update_transition",
    "update_lock_path",
    "verify_activated_daemon",
    "wait_for_daemon_absence",
    "write_transition_journal",
]
