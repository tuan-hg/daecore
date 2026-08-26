"""Journaled runtime-activation transactions.

One owner controls every transition that moves the runtime pointer and the
persisted execution-profile record — an explicit update, the staged
embedding-contract completion, and the recorded-predecessor rollback. The
complete sequence lives here: acquire the update and lifecycle authorities,
capture and validate the exact current pair, stage and prove the candidate,
write a durable transition journal before the first authoritative change,
stop and prove shutdown of the owned daemon, publish the candidate stable
relay, move the pair, and commit only
after the post-move reads succeed: a restarted daemon's verified identity and
profile, or — when a restart was declined or no daemon had been running — the
pointer readback and the strict record read naming the candidate.
Transition-only predecessor state — the journal and the runtime rollback
marker — clears only after either the candidate commits or the exact
predecessor has been restored and verified.

An uncommitted candidate never becomes authoritative: any clean pre-commit
failure or interrupt restores and verifies the exact predecessor pair, and
crash recovery converges an interrupted transition back to that predecessor
by observed pointer position. No recovery actor completes a transition
forward, so a served new pair always carries the owner's commit-time
verification. When restoration itself cannot complete, the journal remains —
marked ``restoring`` — and the outcome is reported as a failed restoration,
never as an ordinary update failure or success.

The journal carries the intended and previous profile records, active and
pending installation provenance, exact pointer targets on both sides, daemon
posture, and stable-relay publication state. Recovery decides by where the
runtime (and, for a pair activation, index) pointer actually is; re-running
recovery is idempotent, and every actor serializes on the OS-held update lock —
a journal whose lock is still held belongs to a live owner and is never acted
on. Malformed journals and unrelated pointer states refuse recovery rather
than destroy the only evidence needed to repair the transition safely.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from packaging.version import InvalidVersion, Version

from daecore import paths
from daecore._atomic_file import _fsync_parent, atomic_write_bytes

JOURNAL_FILENAME = "profile-transition.json"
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

#: Distinguishes "no source-change check requested" from an explicit ``None``
#: nonce, which means the served index carries no change marker and must
#: refuse a pair activation rather than skip the staleness proof.
_NO_SOURCE_REBUILD_NONCE: object = object()


class ActivationError(RuntimeError):
    """A transition journal or recovery invariant refused to proceed."""


def _transition_authority():
    """Use the caller's sufficient grant or admit the narrow transition grant.

    Every authoritative move here requires runtime-replace and
    index-generation-replace authority. Callers already inside a permitting
    operation (the update descriptor, a boot-recovery scope) keep their
    context; everything else — the sealed completion route, the operator
    rollback — enters the internal execution-profile-transition operation.
    """
    import contextlib

    from daecore.operations.context import current_operation_context
    from daecore.operations.contract import Authority, Effect, Initiator
    from daecore.operations.registry import INTERNAL_OPERATION_TYPES
    from daecore.operations.runtime import operation_scope

    current = current_operation_context()
    if (
        current is not None
        and current.descriptor.permits(Authority.RUNTIME, Effect.REPLACE)
        and current.descriptor.permits(Authority.INDEX_GENERATION, Effect.REPLACE)
        and current.descriptor.permits(Authority.HOST_INTEGRATION, Effect.MUTATE)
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
    _fsync_parent(path)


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


def _managed_runtime_target(target: Path) -> Path:
    """Return an existing direct child of this installation's runtime root."""
    runtime_root = (paths.home() / "runtime").resolve()
    try:
        resolved = Path(target).resolve()
    except OSError as exc:
        raise ActivationError(f"rollback target cannot be resolved: {target}") from exc
    if resolved.parent != runtime_root:
        raise ActivationError(
            f"rollback target is outside the managed runtime root: {target}"
        )
    if not resolved.is_dir():
        raise ActivationError(f"rollback target is unavailable: {target}")
    return resolved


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
        from daecore.storage.index_generations import read_pointer

        def index_current(base: Path) -> Path | None:
            pointer = read_pointer(base)
            return pointer.path if pointer is not None else None
    if index_restore is None:
        from daecore.storage.index_generations import commit_generation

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
        from daecore.daemon.update import refresh_stable_relay

        relay_restore = refresh_stable_relay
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
    from daecore.daemon.pidfile import read_pidfile, remove_pidfile
    from daecore.scripts.mcp_launcher import (
        _health_claims_daecore,
        _process_alive,
        _read_daemon_health,
        _request_daemon_replace,
        _resolve_daemon_url,
        _tcp_alive,
        _terminate_pid,
        _wait_for_tcp_down,
    )

    pidfile = paths.home() / "daemon.pid"
    record = read_pidfile(pidfile)
    if (
        record is None
        or record.kind not in {"current", "legacy"}
        or record.pid is None
        or record.pid <= 0
    ):
        # Missing metadata is harmless only when the managed endpoint is also
        # absent. A live listener that cannot be tied to a process must block
        # activation; status intentionally hides untrusted listeners, so the
        # caller's later `alive` check cannot make this distinction here.
        try:
            _url, host, port, explicit = _resolve_daemon_url()
        except (TypeError, ValueError, OSError):
            return False
        if not explicit and _tcp_alive(host, port):
            raise RuntimeError(
                f"{host}:{port} is live but daemon ownership cannot be proven "
                "from the installation pidfile; run `daecore doctor --fix` "
                "before updating"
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
            "`daecore doctor --fix` before updating"
        ) from exc
    if not host or not (0 < port <= 65535):
        raise RuntimeError(
            "daemon pidfile does not carry a valid endpoint; run "
            "`daecore doctor --fix` before updating"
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
    if not _tcp_alive(host, port):
        if _process_alive(record.pid):
            raise RuntimeError(
                f"daemon pid {record.pid} is still alive without its listener; "
                "stop it before updating"
            )
        if not remove_pidfile(pidfile, expected_pid=record.pid):
            raise RuntimeError(
                "stale daemon pidfile changed ownership during cleanup; "
                "run `daecore doctor --fix` before updating"
            )
        return False
    health = _read_daemon_health(host, port)
    if not _health_claims_daecore(health):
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
    drain = _request_daemon_replace(host, port, target_version=replacement_version)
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
    if not _terminate_pid(record.pid):
        raise RuntimeError(f"daemon pid {record.pid} did not terminate")
    if not _wait_for_tcp_down(host, port):
        raise RuntimeError(f"{host}:{port} remained live after daemon shutdown")
    # A forced process exit cannot run the daemon's own finally block. Remove
    # only the record still owned by that stopped PID; a concurrent successor
    # must never lose its publication.
    if not remove_pidfile(pidfile, expected_pid=record.pid):
        raise RuntimeError("daemon pidfile changed ownership during shutdown")
    return True


def wait_for_daemon_absence() -> None:
    """Prove the daemon is down before any pointer moves; raise otherwise."""
    from daecore.daemon.status import build_snapshot

    for _attempt in range(_DAEMON_DOWN_ATTEMPTS):
        try:
            still_alive = bool(build_snapshot().get("alive"))
        except Exception as exc:  # noqa: BLE001 - uncertainty blocks a flip
            raise RuntimeError(
                f"daemon shutdown could not be verified before the runtime flip: {exc}"
            ) from exc
        if not still_alive:
            return
        time.sleep(_DAEMON_DOWN_INTERVAL_SEC)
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

    Bounded to a few status polls — the restart command already verified
    liveness; this confirms the REALIZED state: the reported execution
    profile matches what was activated and the health snapshot (which carries
    generation and per-role state) is being served. The window is generous
    relative to a normal boot (five polls over ~12s of sleep, each probe
    itself bounded at 30s) because a false negative here triggers a full
    automatic restoration of a runtime that installed successfully.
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

    for attempt in range(5):
        if attempt:
            time.sleep(3.0)
        try:
            probe = subprocess.run(
                [exe, "status", "--json"],
                capture_output=True,
                text=True,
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


def gc_runtimes(runtime_root: Path, *, keep: set[Path]) -> list[str]:
    """Remove stale ``runtime/daecore-*`` dirs, keeping ``keep``.

    Rename-first (``dir -> dir.gc-tmp``) keeps a partially removed directory
    outside runtime discovery. Windows normally refuses the rename while a
    process still imports from that runtime; POSIX permits it, so the
    transaction separately retains its immediate predecessor for one later
    successful commit. Residue from a prior rename-then-crash is retried on
    every collection. Returns names that could not be reclaimed."""
    import shutil

    notes: list[str] = []
    if not runtime_root.exists():
        return notes
    for residue in sorted(runtime_root.glob("daecore-*.gc-tmp")):
        try:
            shutil.rmtree(residue)
        except OSError:
            notes.append(residue.name)
    keep_resolved = {p.resolve() for p in keep if p is not None}
    for cand in sorted(runtime_root.glob("daecore-*")):
        if not cand.is_dir() or cand.name.endswith(".gc-tmp"):
            continue
        try:
            if cand.resolve() in keep_resolved:
                continue
        except OSError:
            continue
        tmp = cand.with_name(cand.name + ".gc-tmp")
        try:
            cand.rename(tmp)  # atomic; fails if a process holds the dir open
        except OSError:
            notes.append(cand.name)
            continue
        try:
            shutil.rmtree(tmp)
        except OSError:
            notes.append(tmp.name)
    return notes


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
    except Exception:  # noqa: BLE001
        pass


# === Transactions =============================================================


@dataclass(frozen=True)
class UpdateActivationRequest:
    """One resolved update transition, as planned by the CLI adapter.

    The CLI resolves WHAT should activate — artifact, version, target
    profile, and options; this owner resolves and validates the STATE and
    controls the complete transition.
    """

    target_version: str
    candidate_version: str
    requirement_version: str
    runtime_root: Path
    profile_id: str
    requested_mode: str
    requested_source: str
    selection_reason: str
    embedding_execution_change: bool
    served_generation: int | None
    skip_models: bool
    restart_daemon: bool
    predecessor_exe: str | None
    new_update_state: dict
    pip_install: Callable[[Path, str], None] | None = None


@dataclass(frozen=True)
class ActivationOutcome:
    """Typed result of one runtime-activation transaction.

    ``status`` values and their guarantees:

    - ``committed`` — the new pair is active, verified, and durable; every
      transition-only predecessor artifact (journal, rollback marker) is
      cleared. Ordinary collection runs afterward while retaining the
      immediate predecessor for one later successful commit.
    - ``staged-pending`` — the candidate is built, proven, and durably
      recorded pending; no pointer moved. ``daecore refresh`` completes it.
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
    ensure_provider: Callable | None = None
    validate_candidate: Callable | None = None
    runtime_version: Callable | None = None
    prepare_models: Callable | None = None
    snapshot_alive: Callable | None = None
    stop_daemon: Callable | None = None
    wait_down: Callable | None = None
    publish_relay: Callable | None = None
    restart_daemon: Callable | None = None
    verify_daemon: Callable | None = None
    lock_touch: Callable | None = None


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


def _default_prepare_models(candidate_python: str) -> int:
    """Run model preparation through the candidate interpreter.

    ``-m daecore.cli`` is the private direct-dispatch boundary. It deliberately
    bypasses the public console/module redirect so model preparation continues
    to run inside the staged candidate after public ``python -m daecore`` gains
    runtime-current parity.
    """
    from daecore.subprocesses import no_window_kwargs

    env = {**os.environ}
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    proc = subprocess.run(
        [candidate_python, "-m", "daecore.cli", "models", "prepare"],
        capture_output=True,
        env=env,
        check=False,
        **no_window_kwargs(),
    )
    return proc.returncode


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
    from daecore.daemon import update as daemon_update
    from daecore.daemon.identity import runtime_version_for_install

    seams = seams or ActivationSeams()
    return ActivationSeams(
        install=seams.install or daemon_update.install_side_by_side,
        ensure_provider=seams.ensure_provider,
        validate_candidate=(
            seams.validate_candidate or daemon_update.validate_runtime_candidate
        ),
        runtime_version=seams.runtime_version or runtime_version_for_install,
        prepare_models=seams.prepare_models or _default_prepare_models,
        snapshot_alive=seams.snapshot_alive or _default_snapshot_alive,
        stop_daemon=seams.stop_daemon or request_daemon_stop,
        wait_down=seams.wait_down or wait_for_daemon_absence,
        publish_relay=seams.publish_relay or daemon_update.refresh_stable_relay,
        restart_daemon=seams.restart_daemon or restart_runtime_daemon,
        verify_daemon=seams.verify_daemon or verify_activated_daemon,
        lock_touch=seams.lock_touch or (lambda: None),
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
    on_candidate_ready: Callable[[Path], None] | None = None,
    seams: ActivationSeams | None = None,
    update_lock=None,
) -> ActivationOutcome:
    """Execute one complete update transition and return its typed outcome.

    The transaction acquires the update lock and the lifecycle maintenance
    lease, converges any prior interrupted transition, captures and validates
    the current pair, stages and proves the candidate (provider, import,
    dependency, and model preparation through the candidate itself), journals
    the transition, stops and proves the daemon down, moves the runtime
    pointer and profile record as one recoverable pair, restarts and verifies
    the daemon against the exact candidate, and commits. Any clean failure
    after the first authoritative change restores and verifies the exact
    predecessor pair automatically.
    """
    notify = _guarded_notify(notify or _noop_notify)
    resolved = _resolved_seams(seams)
    from daecore.daemon import update as daemon_update

    owns_lock = update_lock is None
    lock = update_lock
    if lock is None:
        lock = daemon_update.acquire_update_lock(update_lock_path())
        if lock is None:
            return ActivationOutcome(
                status="refused-busy",
                detail=(
                    "another daecore update is already in flight (update.lock is "
                    "held); wait for it to finish, then re-run `daecore update`"
                ),
            )
    elif (
        not getattr(lock, "is_held", False)
        or not _paths_match(str(getattr(lock, "path", "")), update_lock_path())
    ):
        return ActivationOutcome(
            status="refused-state",
            detail="the supplied update lock is not the live installation lock",
        )
    try:
        with _transition_authority():
            try:
                # Recover before taking the new transition's maintenance
                # lease. Recovery may need to restart and verify the exact
                # predecessor; a daemon started while this process owns a
                # maintenance lease would correctly refuse its own boot.
                recovered = recover_incomplete_transition(
                    update_lock_held=True,
                    relay_restore=resolved.publish_relay,
                )
            except Exception as exc:  # noqa: BLE001 - preserve recovery evidence
                return ActivationOutcome(
                    status="refused-state",
                    detail=(
                        f"{exc}; no new transition was started. Preserve the "
                        "journal and run `daecore doctor` before retrying the "
                        "update"
                    ),
                )
        from daecore.daemon.lifecycle_gate import (
            LifecycleGateError,
            LifecycleMode,
            acquire_lifecycle_lease,
        )

        try:
            lifecycle_attempt = acquire_lifecycle_lease(
                LifecycleMode.MAINTENANCE,
                operation="update",
            )
        except (LifecycleGateError, OSError) as exc:
            return ActivationOutcome(
                status="refused-maintenance",
                detail=f"lifecycle control unavailable: {type(exc).__name__}: {exc}",
                maintenance_payload={
                    "active": True,
                    "mode": None,
                    "operation": "update",
                    "retryable": True,
                    "reason": (
                        f"lifecycle control unavailable: {type(exc).__name__}: {exc}"
                    ),
                },
            )
        if lifecycle_attempt.lease is None:
            return ActivationOutcome(
                status="refused-maintenance",
                detail="lifecycle maintenance is active; the update was refused",
                maintenance_payload=dict(lifecycle_attempt.decision.as_dict()),
            )
        release_lease = _release_once(lifecycle_attempt.lease)
        try:
            with _transition_authority():
                return _run_update_transition_locked(
                    request,
                    notify=notify,
                    on_candidate_ready=on_candidate_ready,
                    seams=resolved,
                    release_lease=release_lease,
                    recovered=recovered,
                )
        finally:
            release_lease()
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


def _run_update_transition_locked(
    request: UpdateActivationRequest,
    *,
    notify,
    on_candidate_ready,
    seams: ActivationSeams,
    release_lease,
    recovered: str | None,
) -> ActivationOutcome:
    from daecore.inference import profile as execution_profile
    from daecore.testing.crashpoints import crashpoint

    if recovered:
        notify("info", "runtime transition recovery", recovered)

    profile = execution_profile.get_profile(request.profile_id)
    if profile is None:
        return ActivationOutcome(
            status="refused-state",
            detail=f"target profile {request.profile_id!r} is not registered",
        )
    try:
        managed_root = (paths.home() / "runtime").resolve()
        root_matches = request.runtime_root.resolve() == managed_root
    except OSError:
        root_matches = False
    if not root_matches:
        # The pointer flip always targets the managed runtime directory; a
        # request staging anywhere else would activate a pointer whose target
        # was never built.
        return ActivationOutcome(
            status="refused-state",
            detail=(
                f"runtime root {request.runtime_root} is not the managed "
                "runtime directory of this installation"
            ),
        )
    runtime_plan = _runtime_install_plan(profile.mode)
    current_rt, pointer_refusal = _classify_current_pointer(request.runtime_root)
    if pointer_refusal is not None:
        return ActivationOutcome(status="refused-state", detail=pointer_refusal)
    if current_rt is not None and current_rt.exists():
        from daecore.daemon.drain import _is_downgrade

        current_version = _current_runtime_version(seams, current_rt)
        if current_version is None:
            return ActivationOutcome(
                status="refused-state",
                detail=(
                    f"the active runtime at {current_rt} has no verifiable "
                    "Daecore package identity; run `daecore doctor` before "
                    "updating"
                ),
                recovered_at_start=recovered,
            )
        if _is_downgrade(request.candidate_version, current_version):
            return ActivationOutcome(
                status="refused-downgrade",
                detail=(
                    f"the active runtime is {current_version} and the candidate "
                    f"is {request.candidate_version}; an update never selects "
                    "an older release"
                ),
                recovered_at_start=recovered,
            )
    try:
        previous_record = execution_profile.load_state_strict()
    except execution_profile.ProfileError as exc:
        return ActivationOutcome(
            status="refused-state",
            detail=str(exc),
        )

    staged: dict = {
        "pending_recorded": False,
        "original_record": previous_record,
        "journal": None,
        "new_record": None,
    }

    def _stage_candidate(candidate: Path) -> None:
        candidate_python = _candidate_exe(candidate, "python")
        notify(
            "stage",
            f"Verifying {runtime_plan.label} runtime",
            "fixed version + provider execution check",
        )
        _ensure_provider(
            runtime_plan,
            candidate_python,
            seams,
            ensure=seams.ensure_provider,
        )
        if on_candidate_ready is not None:
            on_candidate_ready(candidate)
        seams.validate_candidate(candidate)
        actual_version = seams.runtime_version(candidate)
        if actual_version is None:
            raise RuntimeError(
                "candidate runtime has no verifiable Daecore package identity"
            )
        if not _same_public_version(actual_version, request.candidate_version):
            raise RuntimeError(
                f"candidate runtime contains Daecore {actual_version}, not "
                f"the selected {request.candidate_version}"
            )
        from daecore.daemon import update as daemon_update

        new_update_state = request.new_update_state
        candidate_update = daemon_update.update_state_from_payload(
            new_update_state,
        )
        if (
            not _paths_match(candidate_update.runtime_target, candidate)
            or not _same_public_version(
                candidate_update.installed_version, actual_version,
            )
        ):
            raise RuntimeError(
                "candidate update provenance does not match the staged runtime"
            )
        previous_update = daemon_update.read_update_state()
        previous_update_state = (
            daemon_update.update_state_payload(previous_update)
            if previous_update is not None
            else None
        )
        previous_pending_update = daemon_update.read_pending_update_state()
        previous_pending_update_state = (
            daemon_update.update_state_payload(previous_pending_update)
            if previous_pending_update is not None
            else None
        )
        try:
            daemon_was_running = seams.snapshot_alive()
        except Exception as exc:  # noqa: BLE001 - uncertainty blocks state writes
            raise RuntimeError(
                f"daemon state could not be inspected before staging: {exc}"
            ) from exc
        new_record = execution_profile.build_activation_record(
            requested_mode=request.requested_mode,
            requested_source=request.requested_source,
            profile=profile,
            runtime_target=str(candidate),
            onnx_runtime_version=runtime_plan.runtime_version,
            selection_reason=request.selection_reason,
            verification_detail=(
                "candidate passed the provider execution check and model "
                "preparation"
            ),
        )
        journal = TransitionJournal(
            phase="runtime-flip",
            status="activating",
            owner_pid=os.getpid(),
            daemon_was_running=bool(daemon_was_running),
            old_runtime_target=(str(current_rt) if current_rt is not None else None),
            old_runtime_executable=request.predecessor_exe,
            new_runtime_target=str(candidate),
            new_record=new_record.payload(),
            previous_record=(
                previous_record.payload() if previous_record is not None else None
            ),
            new_update_state=new_update_state,
            previous_update_state=previous_update_state,
            previous_pending_update_state=previous_pending_update_state,
        )
        # The profile state below is durable and candidate model preparation
        # may run for minutes. The journal must already exist so a hard kill
        # can remove a transient pending marker or first-adoption baseline.
        write_transition_journal(journal)
        staged["journal"] = journal
        staged["new_record"] = new_record
        crashpoint("profile-transition-journal-written")
        # The persisted record still names the OLD profile mid-transition, so
        # record the TARGET as pending, keyed to this candidate's own path:
        # the pending-candidate provenance makes the candidate's subprocesses
        # — and only them — realize the target profile, while every other
        # process keeps the authoritative old pair. Without this, model
        # preparation below would resolve the OLD placements.
        _ensure_baseline_record(
            request, profile, current_rt, previous_record,
        )
        execution_profile.record_pending(
            profile=profile,
            runtime_target=str(candidate),
            reason=(
                "corpus-execution-change"
                if request.embedding_execution_change
                else "runtime-transition"
            ),
            served_generation=request.served_generation,
            requested_mode=request.requested_mode,
            requested_source=request.requested_source,
            selection_reason=request.selection_reason,
            onnx_runtime_version=runtime_plan.runtime_version,
        )
        staged["pending_recorded"] = True
        # Prepare the models THROUGH the candidate BEFORE any pointer moves:
        # the exact bundles the target profile serves are downloaded,
        # verified, and functionally probed while the active runtime keeps
        # serving. Exit 4 is the documented degradation (fusion-only
        # reranking / deterministic stamping); any other failure refuses
        # activation outright.
        if not request.skip_models:
            notify(
                "stage",
                "Preparing runtime models",
                "through the staged candidate, before activation",
            )
            models_rc = seams.prepare_models(candidate_python)
            seams.lock_touch()
            if models_rc == 4:
                notify(
                    "warn",
                    "models prepared with degradation",
                    "a documented model fallback is in effect",
                )
            elif models_rc != 0:
                raise RuntimeError(
                    "model preparation through the candidate runtime exited "
                    f"{models_rc}; the active runtime and its models are "
                    "unchanged"
                )

    def _restore_after_stage_failure(
        detail: str,
        status: str,
    ) -> ActivationOutcome:
        """Restore staged profile state before discarding its journal."""
        journal = staged["journal"]
        if journal is None:
            return ActivationOutcome(
                status=status,
                detail=detail,
                recovered_at_start=recovered,
            )
        notes: list[str] = []
        try:
            journal = _mark_restoring(journal, None)
            staged["journal"] = journal
            _restore_previous_record(journal, None)
            _restore_update_provenance(journal, None)
            _verify_restored_update_provenance(journal, None)
            clear_transition_journal()
            staged["journal"] = None
            return ActivationOutcome(
                status=status,
                detail=detail,
                recovered_at_start=recovered,
            )
        except BaseException as exc:  # noqa: BLE001 - preserve recovery evidence
            notes.append(str(exc))
            outcome = ActivationOutcome(
                status="restoration-failed",
                detail=(
                    f"{detail}; staged profile state could not be restored "
                    f"({exc}). The transition journal was preserved; re-run "
                    "`daecore update` to resume recovery"
                ),
                recovered_at_start=recovered,
                notes=tuple(notes),
            )
            if not isinstance(exc, Exception):
                raise
            return outcome

    notify(
        "stage",
        f"Installing runtime daecore-{request.target_version}",
        "side-by-side staging + readiness gate",
    )
    try:
        outcome = seams.install(
            target_version=request.target_version,
            requirement_version=request.requirement_version,
            runtime_root=request.runtime_root,
            pip_install=request.pip_install,
            validate=_stage_candidate,
        )
    except BaseException as exc:
        # Staging moved nothing authoritative, but it may have recorded the
        # transient pending marker; an interrupt here (Ctrl-C during a model
        # download) must not leave a marker naming a candidate that never
        # finished its proof.
        cleanup = _restore_after_stage_failure(str(exc), "failed")
        if not isinstance(exc, Exception):
            raise
        return cleanup
    if outcome.status == "error":
        return _restore_after_stage_failure(
            f"{outcome.detail}; the current runtime pointer was not promoted. "
            "Re-run `daecore update` after fixing the cause",
            "failed",
        )
    seams.lock_touch()
    candidate = outcome.target_dir
    if candidate is None:
        return _restore_after_stage_failure(
            "candidate staging returned no runtime target", "failed",
        )

    if request.embedding_execution_change:
        # Staged, verified, models prepared — but corpus execution differs
        # from the served index, so no pointer moves. The durable pending
        # marker (already recorded during staging, re-recorded here as an
        # idempotent overwrite in case an install seam bypassed validation)
        # hands completion to `daecore refresh`.
        if staged["journal"] is None:
            return ActivationOutcome(
                status="failed",
                detail="candidate staging bypassed the journaled validation boundary",
                recovered_at_start=recovered,
            )
        try:
            from daecore.daemon import update as daemon_update

            pending_update = daemon_update.update_state_from_payload(
                staged["journal"].new_update_state,
            )
            daemon_update.write_pending_update_state(pending_update)
            crashpoint("profile-pending-recorded")
            clear_transition_journal()
            staged["journal"] = None
        except BaseException as exc:
            result = _restore_after_stage_failure(
                f"the staged transition could not commit its pending state: {exc}",
                "failed",
            )
            if not isinstance(exc, Exception):
                raise
            return result
        return ActivationOutcome(
            status="staged-pending",
            detail=(
                "the staged runtime uses a different corpus embedding "
                "execution than the served index; the active runtime and "
                "index keep serving unchanged"
            ),
            target_dir=candidate,
            reused_existing=outcome.reused_existing,
            recovered_at_start=recovered,
        )

    new_record = staged["new_record"]
    journal = staged["journal"]
    if new_record is None or journal is None:
        return ActivationOutcome(
            status="failed",
            detail="candidate staging bypassed the journaled validation boundary",
            recovered_at_start=recovered,
        )
    try:
        daemon_was_running = seams.snapshot_alive()
    except Exception as exc:  # noqa: BLE001 - uncertainty blocks a flip
        return _restore_after_stage_failure(
            f"daemon state could not be inspected before the runtime flip: {exc}",
            "failed",
        )
    journal = replace(journal, daemon_was_running=bool(daemon_was_running))
    try:
        write_transition_journal(journal)
    except Exception as exc:  # noqa: BLE001 - restore staged durable state
        return _restore_after_stage_failure(
            f"daemon state could not be journaled before the runtime flip: {exc}",
            "failed",
        )
    staged["journal"] = journal

    swap = _PairSwap(
        journal=journal,
        notify=notify,
        seams=seams,
        release_lease=release_lease,
        predecessor_exe=request.predecessor_exe,
        restart_requested=request.restart_daemon,
    )
    try:
        stopped = swap.stop_active_daemon(
            replacement_version=request.candidate_version,
        )
    except DowngradeRefusedError as exc:
        return swap.restore_before_move(str(exc), status="refused-downgrade")
    except (RuntimeError, OSError) as exc:
        return swap.restore_before_move(str(exc), status="failed")
    if stopped:
        journal = replace(journal, daemon_was_running=True)
        swap.journal = journal
        try:
            write_transition_journal(journal)
        except BaseException as exc:
            result = swap.restore_before_move(
                f"daemon shutdown could not be journaled: {exc}", status="failed",
            )
            if not isinstance(exc, Exception):
                raise
            return result

    def _move_pair() -> None:
        from daecore.daemon import runtime as runtime_mod

        swap.journal = _publish_candidate_relay(swap.journal, seams, candidate)
        runtime_mod.flip_to(candidate)
        crashpoint("profile-runtime-flipped")
        from daecore.inference.profile import state as profile_state

        profile_state.restore_record(new_record)
        crashpoint("profile-state-recorded")

    result = swap.move_verify_commit(
        move=_move_pair,
        candidate=candidate,
        expected_profile=profile.profile_id,
        gc_root=request.runtime_root,
    )
    if result.status == "committed":
        _emit_flip_event(
            target_version=request.target_version,
            target_dir=candidate,
            prior_dir=current_rt,
        )
    return replace(
        result,
        target_dir=candidate,
        reused_existing=outcome.reused_existing,
        recovered_at_start=recovered,
    )


def _runtime_install_plan(mode: str):
    from daecore.inference.accelerator import runtime_install_plan

    return runtime_install_plan(mode)


def _ensure_provider(runtime_plan, candidate_python: str, seams, *, ensure) -> None:
    """Install and prove the candidate's ONNX runtime provider overlay."""
    if ensure is not None:
        ensure(runtime_plan, candidate_python)
        return
    from daecore.inference.accelerator import ensure_runtime_provider

    def _install(requirement: str) -> int:
        env = {**os.environ}
        env.pop("PYTHONPATH", None)
        env.pop("PYTHONHOME", None)
        rc = subprocess.run(
            [candidate_python, "-m", "pip", "install", requirement],
            capture_output=True,
            env=env,
            check=False,
        ).returncode
        seams.lock_touch()
        return rc

    ensure_runtime_provider(
        runtime_plan,
        python_executable=candidate_python,
        install=_install,
    )


def _ensure_baseline_record(request, profile, current_rt, previous_record):
    """Record the serving reality before any pending marker references it.

    A pending marker presumes an authoritative active pair; a first-ever
    transition on an unrecorded installation adopts what the active runtime
    actually realizes. The captured (or freshly written) record is the exact
    predecessor every later restoration returns to.
    """
    import datetime as dt

    from daecore.inference import profile as execution_profile

    existing = execution_profile.load_state().record
    if existing is not None:
        return existing
    if previous_record is not None:
        return previous_record
    baseline_unfinished = {
        "profile": profile.profile_id,
        "reason": "no prior completed provider-and-model proof exists",
        "repair": f"daecore update --accelerator {request.requested_mode}",
        "recorded_at": dt.datetime.now(dt.UTC).isoformat(),
    }
    if request.predecessor_exe is not None:
        try:
            from daecore.inference.accelerator import inspect_runtime_identity

            pre_python = str(
                Path(request.predecessor_exe).parent
                / ("python.exe" if os.name == "nt" else "python")
            )
            current_mode, current_onnx_version = inspect_runtime_identity(pre_python)
            baseline_profile = execution_profile.profile_for_mode(current_mode)
            baseline_reason = (
                f"adopted from the active runtime ({current_mode}) ahead of a "
                "staged transition"
            )
            baseline_detail = (
                "runtime identity recorded for rollback; model proof remains "
                "unfinished"
            )
        except RuntimeError as exc:
            # An explicit repair must still be able to replace an ONNX runtime
            # that no longer imports. Keep serving on the deterministic CPU
            # floor and record the unresolved target plainly; never invent a
            # provider or stamp the candidate's version onto the old runtime.
            current_onnx_version = "unverified"
            baseline_profile = execution_profile.FLOOR_PROFILE
            baseline_reason = "safe CPU floor while repairing an unreadable runtime"
            baseline_detail = f"active runtime could not be inspected: {exc}"
            baseline_unfinished["reason"] = str(exc)
    else:
        current_onnx_version = "unverified"
        baseline_profile = execution_profile.FLOOR_PROFILE
        baseline_reason = "safe CPU floor ahead of the first managed transition"
        baseline_detail = "no predecessor executable was available to inspect"
    return execution_profile.write_activation(
        requested_mode=request.requested_mode,
        requested_source=request.requested_source,
        profile=baseline_profile,
        runtime_target=str(current_rt) if current_rt is not None else None,
        onnx_runtime_version=current_onnx_version,
        selection_reason=baseline_reason,
        verification_detail=baseline_detail,
        acceleration_unfinished=baseline_unfinished,
    )


class _PairSwap:
    """The shared authoritative window of every activation transaction.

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

    def stop_active_daemon(self, *, replacement_version: str | None) -> bool:
        self.notify(
            "stage", "Stopping daemon", "proving shutdown before the flip",
        )
        stopped = self.seams.stop_daemon(replacement_version=replacement_version)
        self.seams.wait_down()
        return bool(stopped)

    def move_verify_commit(
        self,
        *,
        move: Callable[[], None],
        candidate: Path,
        expected_profile: str,
        gc_root: Path | None,
        extra_keep: set[Path] | None = None,
    ) -> ActivationOutcome:
        try:
            move()
        except BaseException as exc:
            outcome = self.restore_pair(
                f"activation failed while moving the pair: {exc}",
            )
            if not isinstance(exc, Exception):
                raise
            return outcome
        return self.verify_and_commit(
            candidate=candidate,
            expected_profile=expected_profile,
            gc_root=gc_root,
            extra_keep=extra_keep,
        )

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
            from daecore.storage.index_generations import read_pointer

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
                pending_target = _durable_pending_target()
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

    def restore_before_move(
        self, reason: str, *, status: str,
    ) -> ActivationOutcome:
        """Settle a stop-boundary failure without assuming the service survived.

        The pointer pair has not moved, but a stop request may have drained or
        terminated the predecessor before reporting an error. Read back the
        predecessor authorities, then either prove its still-live daemon or
        restart and prove it before clearing the journal.
        """
        notes: list[str] = []
        try:
            self.journal = _mark_restoring(self.journal, None)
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
            self.release_lease()
            if self.journal.daemon_was_running:
                exe = self._predecessor_executable()
                if exe is None:
                    raise RuntimeError("the predecessor executable was not recorded")
                previous_profile = self._previous_profile_id()
                alive = bool(self.seams.snapshot_alive())
                if alive and self.seams.verify_daemon(exe, previous_profile):
                    pass
                else:
                    if alive:
                        self.seams.stop_daemon(replacement_version=None)
                        self.seams.wait_down()
                    if not self.seams.restart_daemon(exe):
                        raise RuntimeError("the previous daemon did not restart")
                    if not self.seams.verify_daemon(exe, previous_profile):
                        raise RuntimeError(
                            "the previous daemon did not verify its profile state"
                        )
            clear_transition_journal()
            return ActivationOutcome(status=status, detail=reason)
        except BaseException as exc:  # noqa: BLE001 - preserve recovery evidence
            notes.append(str(exc))
            outcome = ActivationOutcome(
                status="restoration-failed",
                detail=(
                    f"{reason}; the predecessor state could not be proven "
                    f"({exc}). The transition journal was preserved; re-run "
                    "`daecore update` to resume recovery"
                ),
                notes=tuple(notes),
            )
            if not isinstance(exc, Exception):
                raise
            return outcome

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
        from daecore.daemon.lifecycle_gate import (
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
        from daecore.storage import index_generations as generations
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
            old_pointer = generations.read_pointer(base)
            if old_pointer is None:
                raise RuntimeError(
                    "pending profile transition has no served generation"
                )
            old_runtime = runtime_mod.current_target()
            if old_runtime is not None and old_runtime.exists():
                from daecore.daemon.drain import _is_downgrade

                current_version = _current_runtime_version(
                    self.seams, old_runtime,
                )
                if current_version is None:
                    raise RuntimeError(
                        "the active runtime has no verifiable Daecore package "
                        "identity; run `daecore doctor` before completing the "
                        "profile transition"
                    )
                if _is_downgrade(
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
                generations.read_pointer(base),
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
        from daecore import storage

        connection = storage.open_db_readonly(base)
        try:
            current_nonce = storage.get_meta(connection, "rebuild_nonce")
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


# === Operator rollback ========================================================


def rollback_to_recorded_predecessor(
    *,
    notify: Callable[[str, str, str | None], None] | None = None,
    seams: ActivationSeams | None = None,
) -> ActivationOutcome:
    """Return to the runtime named by the recorded rollback marker.

    The same journaled transaction as a forward activation, aimed backward:
    the marker target becomes the candidate, the profile record is re-adopted
    from what that runtime actually realizes, and commit consumes the marker.
    A crash or failed verification restores the pair being rolled back from.
    """
    notify = _guarded_notify(notify or _noop_notify)
    resolved = _resolved_seams(seams)
    from daecore.daemon import update as daemon_update

    lock = daemon_update.acquire_update_lock(update_lock_path())
    if lock is None:
        return ActivationOutcome(
            status="refused-busy",
            detail=(
                "another runtime transition is already in progress; retry "
                "after it finishes"
            ),
        )
    try:
        return _rollback_to_recorded_predecessor_locked(
            notify=notify,
            resolved=resolved,
        )
    finally:
        lock.release()


def _rollback_to_recorded_predecessor_locked(*, notify, resolved) -> ActivationOutcome:
    """Resolve and execute rollback while the update lock is already held."""
    from daecore.daemon import runtime as runtime_mod
    from daecore.daemon import update as daemon_update
    from daecore.inference import profile as execution_profile

    try:
        journal = read_transition_journal()
    except ActivationError as exc:
        return ActivationOutcome(status="refused-state", detail=str(exc))
    if journal is not None:
        return ActivationOutcome(
            status="refused-state",
            detail=(
                "a runtime transition is already journaled; run "
                "`daecore update` to recover it first"
            ),
        )
    health = runtime_mod.health()
    rollback_target = health.rollback_target
    if not health.has_rollback or rollback_target is None:
        return ActivationOutcome(
            status="refused-state",
            detail="no rollback target is recorded; run `daecore update`",
        )
    try:
        rollback_target = _managed_runtime_target(rollback_target)
    except ActivationError as exc:
        return ActivationOutcome(status="refused-state", detail=str(exc))
    try:
        active_update = daemon_update.read_update_state()
    except (OSError, daemon_update.UpdateStateError, ValueError) as exc:
        return ActivationOutcome(
            status="refused-state",
            detail=f"active runtime provenance is unreadable: {exc}",
        )
    if active_update is not None:
        # The active receipt describes the runtime being rolled back FROM.
        # Legacy markers carry no exact predecessor-source receipt. Moving
        # anyway would leave a durable false provenance claim; new journaled
        # commits consume their marker and never reach this branch.
        return ActivationOutcome(
            status="refused-state",
            detail=(
                "the recorded predecessor has no exact installation provenance; "
                "run `daecore update` instead of rolling back"
            ),
        )
    active = execution_profile.active_profile()
    if active.provenance != "record":
        return ActivationOutcome(
            status="refused-state",
            detail=(
                "the active execution profile is not authoritative; run "
                "`daecore update --accelerator auto` first"
            ),
        )
    try:
        from daecore.inference.accelerator import inspect_runtime_identity

        restored_mode, restored_onnx_version = inspect_runtime_identity(
            _candidate_exe(rollback_target, "python"),
        )
        restored_profile = execution_profile.profile_for_mode(restored_mode)
    except RuntimeError as exc:
        return ActivationOutcome(
            status="refused-state",
            detail=f"the rollback runtime could not be inspected: {exc}",
        )
    if not _embedding_pair_matches(active.profile, restored_profile):
        return ActivationOutcome(
            status="refused-state",
            detail=(
                "the rollback runtime uses a different corpus embedding "
                "realization; use `daecore update --accelerator "
                f"{restored_mode}` so Daecore rebuilds and switches the pair"
            ),
        )
    previous_record = active.record
    if previous_record is None:
        return ActivationOutcome(
            status="refused-state",
            detail="the active execution-profile record is unavailable",
        )
    new_record = execution_profile.build_activation_record(
        requested_mode=previous_record.requested_mode,
        requested_source=previous_record.requested_source,
        profile=restored_profile,
        runtime_target=str(rollback_target),
        onnx_runtime_version=restored_onnx_version,
        selection_reason=(
            f"adopted from the restored runtime ({restored_mode}) after an "
            "operator rollback"
        ),
        verification_detail=(
            "profile follows the restored runtime; re-run "
            "`daecore update --accelerator auto` to re-accelerate"
        ),
    )

    from daecore.daemon.lifecycle_gate import (
        LifecycleGateError,
        LifecycleMode,
        acquire_lifecycle_lease,
    )

    try:
        lifecycle_attempt = acquire_lifecycle_lease(
            LifecycleMode.MAINTENANCE,
            operation="runtime rollback",
        )
    except (LifecycleGateError, OSError) as exc:
        return ActivationOutcome(
            status="refused-maintenance",
            detail=f"lifecycle control unavailable: {type(exc).__name__}: {exc}",
            maintenance_payload={
                "active": True,
                "mode": None,
                "operation": "runtime rollback",
                "retryable": True,
                "reason": (
                    f"lifecycle control unavailable: {type(exc).__name__}: {exc}"
                ),
            },
        )
    if lifecycle_attempt.lease is None:
        return ActivationOutcome(
            status="refused-maintenance",
            detail="lifecycle maintenance is active; the rollback was refused",
            maintenance_payload=dict(lifecycle_attempt.decision.as_dict()),
        )
    release_lease = _release_once(lifecycle_attempt.lease)
    try:
        with _transition_authority():
            return _rollback_under_authority(
                notify=notify,
                resolved=resolved,
                release_lease=release_lease,
                rollback_target=rollback_target,
                restored_profile=restored_profile,
                previous_record=previous_record,
                new_record=new_record,
            )
    finally:
        release_lease()


def _rollback_under_authority(
    *,
    notify,
    resolved: ActivationSeams,
    release_lease,
    rollback_target: Path,
    restored_profile,
    previous_record,
    new_record,
) -> ActivationOutcome:
    from daecore.daemon import runtime as runtime_mod

    current_rt = runtime_mod.current_target()
    try:
        daemon_was_running = resolved.snapshot_alive()
    except Exception as exc:  # noqa: BLE001 - uncertainty must block a flip
        return ActivationOutcome(
            status="failed",
            detail=f"daemon state could not be inspected: {exc}",
        )
    journal = TransitionJournal(
        phase="runtime-flip",
        status="activating",
        owner_pid=os.getpid(),
        daemon_was_running=bool(daemon_was_running),
        old_runtime_target=str(current_rt) if current_rt is not None else None,
        new_runtime_target=str(rollback_target),
        new_record=new_record.payload(),
        previous_record=previous_record.payload(),
    )
    try:
        write_transition_journal(journal)
    except Exception as exc:  # noqa: BLE001 - no authoritative move occurred
        return ActivationOutcome(
            status="failed",
            detail=f"the rollback transition could not be journaled: {exc}",
        )
    swap = _PairSwap(
        journal=journal,
        notify=notify,
        seams=resolved,
        release_lease=release_lease,
        predecessor_exe=None,
        restart_requested=True,
    )
    try:
        stopped = swap.stop_active_daemon(replacement_version=None)
    except (RuntimeError, OSError) as exc:
        return swap.restore_before_move(str(exc), status="failed")
    if stopped:
        journal = replace(journal, daemon_was_running=True)
        swap.journal = journal
        try:
            write_transition_journal(journal)
        except BaseException as exc:
            result = swap.restore_before_move(
                f"daemon shutdown could not be journaled: {exc}", status="failed",
            )
            if not isinstance(exc, Exception):
                raise
            return result

    rolled_back_from = current_rt

    def _move_pair() -> None:
        from daecore.inference.profile import state as profile_state

        swap.journal = _publish_candidate_relay(
            swap.journal, resolved, rollback_target,
        )
        runtime_mod.flip_to(rollback_target)
        profile_state.restore_record(new_record)

    result = swap.move_verify_commit(
        move=_move_pair,
        candidate=rollback_target,
        expected_profile=restored_profile.profile_id,
        gc_root=paths.home() / "runtime",
    )
    if result.status == "committed":
        try:
            from daecore.observability.event_log import append_daemon_event

            append_daemon_event(
                "update.rollback",
                "info",
                target_version=None,
                target_dir=str(rollback_target),
                prior_dir=(
                    str(rolled_back_from)
                    if rolled_back_from is not None
                    else None
                ),
            )
        except Exception:  # noqa: BLE001 - the committed pair is authoritative
            pass
        result = replace(
            result,
            detail=(
                f"active pointer restored to {rollback_target.name}"
            ),
            target_dir=rollback_target,
        )
    return result


def _embedding_pair_matches(active_profile, restored_profile) -> bool:
    """Prove a rollback keeps the served corpus realization unchanged."""
    from daecore.inference.profile import ModelRole

    current_corpus = active_profile.placement(ModelRole.CORPUS_EMBEDDING)
    restored_corpus = restored_profile.placement(ModelRole.CORPUS_EMBEDDING)
    current_query = active_profile.placement(ModelRole.QUERY_EMBEDDING)
    restored_query = restored_profile.placement(ModelRole.QUERY_EMBEDDING)
    return (
        active_profile.embedding_compatibility.contract_id
        == restored_profile.embedding_compatibility.contract_id
        and current_corpus.provider == restored_corpus.provider
        and current_corpus.realization == restored_corpus.realization
        and current_query.realization == restored_query.realization
    )


def _durable_pending_target() -> Path | None:
    """The staged pending candidate's runtime dir, protected from collection.

    Raises when the pending state cannot be read: collection is the one
    destructive step of a commit, so an unreadable protection list must skip
    collection rather than proceed without it.
    """
    from daecore.inference import profile as execution_profile

    record = execution_profile.load_state().record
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
    "TransitionJournal",
    "UpdateActivationRequest",
    "clear_transition_journal",
    "gc_runtimes",
    "journal_owned_by_live_process",
    "journal_path",
    "plan_pending_completion",
    "read_transition_journal",
    "recover_at_daemon_boot",
    "recover_incomplete_transition",
    "request_daemon_stop",
    "restart_runtime_daemon",
    "rollback_to_recorded_predecessor",
    "run_update_transition",
    "update_lock_path",
    "verify_activated_daemon",
    "wait_for_daemon_absence",
    "write_transition_journal",
]
