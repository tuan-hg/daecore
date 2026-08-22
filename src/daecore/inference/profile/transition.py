"""Recoverable execution-profile transitions.

Candidate staging is separate from activation: a candidate runtime is built,
provider-verified, and model-prepared without moving any pointer, and the
activation itself — runtime pointer plus persisted profile record, plus the
index pointer when the embedding contract changes — is journaled so an
interruption before, between, or after the pointer writes converges to one
complete old or new pair, never a mixed one.

The journal is deliberately small: it records the intended new record and the
previous one, and recovery decides by where the runtime pointer actually is.
A crash before the flip abandons the transition (old pair intact); a crash
after it completes the record; re-running recovery is idempotent.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from daecore import paths
from daecore._atomic_file import atomic_write_bytes
from daecore.inference.profile import state as profile_state
from daecore.inference.profile.contracts import ProfileError
from daecore.inference.profile.registry import get_profile

JOURNAL_FILENAME = "profile-transition.json"
_JOURNAL_SCHEMA = 3
_PHASES = ("runtime-flip", "pair-activation")
_JOURNAL_KEYS = frozenset({
    "schema",
    "phase",
    "owner_pid",
    "daemon_was_running",
    "old_runtime_target",
    "new_runtime_target",
    "index_base",
    "old_index_target",
    "new_index_target",
    "new_record",
    "previous_record",
    "created_at",
})


def journal_path(home: Path | None = None) -> Path:
    return (home if home is not None else paths.home()) / JOURNAL_FILENAME


@dataclass(frozen=True)
class TransitionJournal:
    phase: str
    owner_pid: int
    daemon_was_running: bool
    old_runtime_target: str | None
    new_runtime_target: str
    new_record: dict
    previous_record: dict | None
    index_base: str | None = None
    old_index_target: str | None = None
    new_index_target: str | None = None

    def payload(self) -> dict:
        return {
            "schema": _JOURNAL_SCHEMA,
            "phase": self.phase,
            "owner_pid": self.owner_pid,
            "daemon_was_running": self.daemon_was_running,
            "old_runtime_target": self.old_runtime_target,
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
            "created_at": _dt.datetime.now(_dt.UTC).isoformat(),
        }


def _validate_transition_journal(journal: TransitionJournal) -> None:
    if journal.phase not in _PHASES:
        raise ValueError(f"unknown transition phase: {journal.phase}")
    if isinstance(journal.owner_pid, bool) or not isinstance(journal.owner_pid, int):
        raise ValueError("transition owner_pid must be an integer")
    if journal.owner_pid <= 0:
        raise ValueError("transition owner_pid must be positive")
    if not isinstance(journal.daemon_was_running, bool):
        raise ValueError("transition daemon_was_running must be a boolean")
    if not journal.new_runtime_target:
        raise ValueError("transition requires a new runtime target")
    new_record = profile_state.record_from_payload(journal.new_record)
    if not _paths_match(
        str(new_record.active_runtime.get("runtime_target") or ""),
        Path(journal.new_runtime_target),
    ):
        raise ValueError("new profile record does not name the new runtime")
    previous = (
        profile_state.record_from_payload(journal.previous_record)
        if journal.previous_record is not None
        else None
    )
    if previous is not None:
        previous_target = previous.active_runtime.get("runtime_target")
        if journal.old_runtime_target is None:
            if previous_target is not None:
                raise ValueError("previous profile record has an unexpected runtime")
        elif not _paths_match(str(previous_target or ""), Path(journal.old_runtime_target)):
            raise ValueError("previous profile record does not name the old runtime")
    index_fields = (
        journal.index_base,
        journal.old_index_target,
        journal.new_index_target,
    )
    if journal.phase == "pair-activation":
        if any(value is None for value in index_fields) or previous is None:
            raise ValueError("pair activation requires old and new pair state")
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
    _validate_transition_journal(journal)
    path = journal_path(home)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        journal.payload(), ensure_ascii=False, indent=2, sort_keys=True,
    ).encode("utf-8")
    if not atomic_write_bytes(path, payload):
        raise ProfileError(f"could not write the transition journal at {path}")


def read_transition_journal(home: Path | None = None) -> TransitionJournal | None:
    path = journal_path(home)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise ProfileError(
            f"transition journal at {path} is unreadable: {exc}"
        ) from exc
    if not isinstance(payload, dict) or set(payload) != _JOURNAL_KEYS:
        raise ProfileError(f"transition journal at {path} has an invalid shape")
    if payload.get("schema") != _JOURNAL_SCHEMA:
        raise ProfileError(f"transition journal at {path} has an unknown schema")
    journal = TransitionJournal(
        phase=str(payload.get("phase") or ""),
        owner_pid=payload.get("owner_pid"),
        daemon_was_running=payload.get("daemon_was_running"),
        old_runtime_target=(
            str(payload["old_runtime_target"])
            if payload.get("old_runtime_target") is not None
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
        new_record=dict(payload.get("new_record") or {}),
        previous_record=(
            dict(payload["previous_record"])
            if payload.get("previous_record") is not None
            else None
        ),
    )
    try:
        _validate_transition_journal(journal)
    except (OSError, ValueError) as exc:
        raise ProfileError(
            f"transition journal at {path} has invalid values: {exc}"
        ) from exc
    return journal


def clear_transition_journal(home: Path | None = None) -> None:
    journal_path(home).unlink(missing_ok=True)


def _paths_match(candidate: str | None, target: Path | None) -> bool:
    if not candidate or target is None:
        return False
    try:
        return Path(candidate).resolve() == Path(target).resolve()
    except OSError:
        return False


def journal_owned_by_live_process(journal: TransitionJournal) -> bool:
    """Whether another still-running process owns this transition."""
    if journal.owner_pid == os.getpid():
        return False
    from daecore.daemon.filelock import pid_is_alive

    return pid_is_alive(journal.owner_pid)


def recover_incomplete_transition(
    home: Path | None = None,
    *,
    runtime_current: Callable[[], Path | None] | None = None,
    runtime_restore: Callable[[Path | None], None] | None = None,
    index_current: Callable[[Path], Path | None] | None = None,
    index_restore: Callable[[Path, Path], None] | None = None,
) -> str | None:
    """Converge a crashed transition; returns the action taken or ``None``.

    Decision is by the runtime pointer's actual position: at the NEW target
    the flip happened, so the journaled record is (re)written — the pair
    completes; anywhere else the flip did not happen, so the journal is
    dropped and the old pair stays authoritative (for a pair activation the
    pending record survives, so re-running the completion converges forward).
    Malformed journals and unrelated pointer states are preserved and refuse
    recovery. Discarding either would destroy the only evidence needed to
    repair an interrupted transition safely.
    """
    journal = read_transition_journal(home)
    if journal is None:
        return None
    if journal_owned_by_live_process(journal):
        raise ProfileError(
            f"profile transition is still owned by live process "
            f"{journal.owner_pid}"
        )
    using_default_runtime_reader = runtime_current is None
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
    current = runtime_current()
    if (
        using_default_runtime_reader
        and current is None
        and _runtime_pointer_artifact_exists(home)
    ):
        raise ProfileError(
            "profile transition recovery found an unreadable runtime pointer"
        )
    if journal.phase == "runtime-flip" and _paths_match(
        journal.new_runtime_target, current,
    ):
        try:
            record = profile_state.record_from_payload(journal.new_record)
        except ValueError:
            # Schema-valid JSON carrying an invalid record (truncation, hand
            # editing): the write side validated before journaling, so this
            # is damage — clear it, keep the old record serving, and let
            # drift detection name the repair, exactly as the docstring
            # promises for malformed journals.
            clear_transition_journal(home)
            return "cleared-malformed"
        profile_state.restore_record(record, home)
        clear_transition_journal(home)
        return "completed"
    if journal.phase == "pair-activation":
        assert journal.index_base is not None
        assert journal.old_index_target is not None
        assert journal.new_index_target is not None
        base = Path(journal.index_base)
        index_target = index_current(base)
        runtime_is_new = _paths_match(journal.new_runtime_target, current)
        runtime_is_old = (
            current is None and journal.old_runtime_target is None
        ) or _paths_match(journal.old_runtime_target, current)
        index_is_new = _paths_match(journal.new_index_target, index_target)
        index_is_old = _paths_match(journal.old_index_target, index_target)
        if runtime_is_new and index_is_new:
            record = profile_state.record_from_payload(journal.new_record)
            profile_state.restore_record(record, home)
            clear_transition_journal(home)
            return "completed-pair"
        if not runtime_is_old and not runtime_is_new:
            raise ProfileError(
                "profile transition recovery found an unrelated runtime target"
            )
        if not index_is_old and not index_is_new:
            raise ProfileError(
                "profile transition recovery found an unrelated index target"
            )
        # Any half-applied pair returns to the previous complete pair. The
        # pending marker lives in previous_record, so a later refresh can retry.
        if index_is_new:
            index_restore(base, Path(journal.old_index_target))
        if runtime_is_new:
            runtime_restore(
                Path(journal.old_runtime_target)
                if journal.old_runtime_target is not None
                else None
            )
        _restore_previous_record(journal, home)
        clear_transition_journal(home)
        return "rolled-back-pair" if (runtime_is_new or index_is_new) else "abandoned-pair"
    runtime_is_old = (
        current is None and journal.old_runtime_target is None
    ) or _paths_match(journal.old_runtime_target, current)
    if not runtime_is_old:
        raise ProfileError(
            "profile transition recovery found an unrelated runtime target"
        )
    clear_transition_journal(home)
    _clear_matching_transient_pending(journal, home)
    return "abandoned"


def _runtime_pointer_artifact_exists(home: Path | None) -> bool:
    """Whether ``runtime/current`` exists even though its target did not resolve."""
    root = home if home is not None else paths.home()
    pointer = root / "runtime" / "current"
    return pointer.exists() or pointer.is_symlink()


def _restore_previous_record(
    journal: TransitionJournal, home: Path | None,
) -> None:
    if journal.previous_record is None:
        profile_state.remove_state(home)
        return
    previous = profile_state.record_from_payload(journal.previous_record)
    profile_state.restore_record(previous, home)


def rollback_transition(
    journal: TransitionJournal,
    home: Path | None = None,
    *,
    runtime_restore: Callable[[Path | None], None] | None = None,
    index_restore: Callable[[Path, Path], None] | None = None,
) -> None:
    """Restore the exact pre-activation pair after failed live verification."""
    if journal.phase != "pair-activation":
        raise ValueError("only a pair activation has an index rollback")
    if runtime_restore is None:
        from daecore.daemon.runtime import restore_current_target

        runtime_restore = restore_current_target
    if index_restore is None:
        from daecore.storage.index_generations import commit_generation

        def index_restore(base: Path, target: Path) -> None:
            commit_generation(base, target)
    assert journal.index_base is not None
    assert journal.old_index_target is not None
    index_restore(Path(journal.index_base), Path(journal.old_index_target))
    runtime_restore(
        Path(journal.old_runtime_target)
        if journal.old_runtime_target is not None
        else None
    )
    _restore_previous_record(journal, home)
    clear_transition_journal(home)


def _clear_matching_transient_pending(
    journal: TransitionJournal, home: Path | None,
) -> None:
    """Drop a pending marker that names the abandoned journal's candidate.

    A journaled (non-contract-change) transition records a transient pending
    entry so the candidate's own subprocesses realize the target profile
    during pre-activation model preparation. When the flip never happened,
    that candidate is dead — leaving its pending marker would falsely report
    a rebuild-gated transition. A contract-change staging journals nothing,
    so its durable pending never matches an abandoned journal here."""
    try:
        record = profile_state.load_state(home).record
        pending = record.pending if record is not None else None
        if pending and str(pending.get("runtime_target") or "") == journal.new_runtime_target:
            profile_state.clear_pending(home)
    except Exception:  # noqa: BLE001 - recovery bookkeeping is best-effort
        pass


@dataclass(frozen=True)
class PendingCompletionPlan:
    """What finishing a staged embedding-contract transition requires.

    The staged candidate re-embeds the served chunks into an unserved
    generation. At publication, one journal binds the old and new runtime,
    index, and profile record; the daemon is stopped while both pointers move.
    Recovery completes a fully-written new pair or restores any half-written
    pair to the old one. The daemon is then restarted and verified; failed
    verification restores both old pointers. ``daecore refresh`` retries the
    same bounded completion.
    """

    candidate: Path
    profile_id: str
    mode: str
    requested_mode: str
    requested_source: str
    selection_reason: str
    onnx_runtime_version: str
    served_generation: int | None

    def activation_record(self) -> profile_state.ProfileRecord:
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
    record = profile_state.load_state_strict(home)
    if record is None or record.pending is None:
        return None
    pending = record.pending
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
    return PendingCompletionPlan(
        candidate=candidate,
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


__all__ = [
    "JOURNAL_FILENAME",
    "PendingCompletionPlan",
    "TransitionJournal",
    "clear_transition_journal",
    "journal_path",
    "journal_owned_by_live_process",
    "plan_pending_completion",
    "read_transition_journal",
    "recover_incomplete_transition",
    "rollback_transition",
    "write_transition_journal",
]
