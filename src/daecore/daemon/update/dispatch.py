"""What the process holding the update lock does with a prepared update.

It checks that the candidate speaks this update protocol, runs the candidate as its own process, reads the
result that process journaled, and sends an interrupted update back to the runtime that began it. Nothing
here changes stored data: the candidate owns every change.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from daecore import file_probe, runtime_use
from daecore.daemon.update import journal as update_journal
from daecore.daemon.update import progress as update_progress
from daecore.daemon.update import protocol as update_protocol
from daecore.daemon.update.protocol import PROTOCOL_VERSION
from daecore.relay_support.environment import PROGRESS_HANDOFF, child_environment


def _child_environment(steps: dict[str, str]) -> dict[str, str]:
    from daecore.daemon.update.ownership import update_convergence_environment

    drawn = {PROGRESS_HANDOFF: '1'} if getattr(sys.stdout, 'draws_progress', False) else {}
    env = child_environment(handoff={**update_convergence_environment(), **drawn, **steps})
    for name in ("PYTHONPATH", "PYTHONHOME"):
        env.pop(name, None)
    return env


def verify_protocol(candidate: Path) -> None:
    """Reject unsupported candidates before publishing a durable request."""
    from daecore.daemon.runtime_switch import candidate_exe
    from daecore.subprocesses import no_window_kwargs

    probe = runtime_use.runtime_run(
        [candidate_exe(candidate, "python"), "-I", "-X", "utf8", "-m", "daecore.entry", "update-protocol"],
        env=child_environment(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
        **no_window_kwargs(),
    )
    try:
        supported = probe.returncode == 0 and json.loads(probe.stdout) == {
            "runtime_update_protocol": PROTOCOL_VERSION
        }
    except ValueError:
        supported = False
    if not supported:
        raise RuntimeError("candidate does not support the required normal-update protocol")


def dispatch(*, update_lock, journal_id: str | None = None, restart_service: bool = True):
    """Run the selected candidate once; custody and execution use real locks."""
    from daecore.daemon.runtime_switch import ActivationOutcome, candidate_exe
    from daecore.daemon.update.ownership import update_lock_path
    from daecore.lifecycle_gate import process_start_identity
    from daecore.operations.runtime import yield_operation_admission
    from daecore.subprocesses import console_handoff_kwargs, kill_child

    if not update_lock.is_held or update_lock.path.resolve() != update_lock_path().resolve():
        raise RuntimeError("update continuation requires the actual held update lock")
    request, directory = update_journal.read_request(journal_id)
    # The worker owns the terminal from its first row until it returns. Capturing
    # its output hides real model/index progress and accumulates an unbounded
    # transcript in RAM. The durable result still owns success, failure and
    # recovery, never terminal output.
    with (
        yield_operation_admission(),
        update_progress.lent() as screen,
        runtime_use.runtime_popen(
            [
                candidate_exe(Path(request["candidate"]), "python"),
                "-I",
                # Isolation ignores PYTHONUTF8. Keep a UTF-8 parent's forwarded
                # output UTF-8, while legacy terminals retain their encoding.
                *(['-X', 'utf8'] if (getattr(sys.stdout, 'encoding', '') or '').lower().replace('-', '') == 'utf8' else []),
                "-u",
                "-m",
                "daecore.entry",
                "update",
                request["id"],
                str(os.getpid()),
                str(process_start_identity(os.getpid())),
                *([] if restart_service else ["--defer-service-start"]),
            ],
            env=_child_environment(screen.handoff),
            cwd=request["home"],
            **console_handoff_kwargs(),
        ) as worker,
    ):
        try:
            with screen.drawn_by(worker):
                returncode = worker.wait()
        except BaseException:
            kill_child(worker)
            raise
        update_protocol.write_record(
            directory / "child-exit.json",
            {
                "id": request["id"],
                "request_sha256": update_protocol.digest(request),
                "returncode": returncode,
            },
        )
    # A crash cannot be converted into success by an older receipt.
    result_path = directory / "result.json"
    if returncode != 0 or not file_probe.path_is_file(result_path):
        return ActivationOutcome(
            "restoration-failed",
            "update was interrupted; its recovery evidence was kept. Retry `daecore update`.",
            target_dir=Path(request["candidate"]),
        )
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result.get("id") != request["id"] or result.get("request_sha256") != update_protocol.digest(request):
        raise RuntimeError("update result does not belong to the dispatched candidate")
    return ActivationOutcome(
        status=result["status"],
        detail=result["detail"],
        target_dir=Path(request["candidate"]),
        daemon_restarted=result["daemon_restarted"],
        repair=result.get("repair"),
    )


def recover_pending(*, update_lock=None, restart_service: bool = True):
    """Route abandoned maintenance to its pinned package before fence adoption."""
    from contextlib import nullcontext

    from daecore.daemon.update.ownership import recovery_marked, update_lock_path
    from daecore.held_lock import acquire_held_lock

    if not file_probe.path_exists(update_journal.active_path()):
        return None
    owns_lock = update_lock is None
    lock = update_lock or acquire_held_lock(update_lock_path())
    if lock is None:
        raise RuntimeError("update recovery is still owned by another updater")
    try:
        with recovery_marked() if owns_lock else nullcontext():
            return dispatch(update_lock=lock, restart_service=restart_service)
    finally:
        if owns_lock:
            lock.release()


def recovery_settled(outcome) -> bool:
    """Whether a recovery left no update pending: it finished one, restored the old version, or closed one
    that had changed nothing (a ``failed`` result whose request is gone)."""
    return outcome.status in update_journal.RESOLVED_RECOVERY or not file_probe.path_exists(
        update_journal.active_path())


def unresolved_recovery(update_lock) -> str | None:
    """Finish an interrupted runtime change first; return why it still blocks a new one."""
    recovered = recover_pending(update_lock=update_lock)
    if recovered is not None and not recovery_settled(recovered):
        return recovered.detail
    return None
