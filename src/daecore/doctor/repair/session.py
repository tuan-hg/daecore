"""Non-provisioning CLI session for guided durable repair."""
from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path

from daecore import term
from daecore.assurance.access import (
    AssuranceAuthorityError,
    open_assurance_authority,
)
from daecore.assurance.repair.builtin import build_builtin_repair_registry
from daecore.assurance.repair.contracts import RepairClassification
from daecore.assurance.repair.engine import (
    RepairAdmissionRefused,
    RepairEngine,
    RepairWork,
)
from daecore.doctor.repair.inbox import RepairInbox
from daecore.doctor.repair.render import render_candidate, render_work

_TERMINAL_WORK = frozenset({"verified", "blocked", "failed"})


def _worker_available(home: Path, *, now: float | None = None) -> bool:
    current = time.time() if now is None else now
    try:
        from daecore.daemon.pidfile import read_pidfile

        record = read_pidfile(home / "daemon.pid")
        last_seen = float((home / "daemon.last_seen").read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, TypeError, ValueError):
        return False
    return (
        record is not None
        and record.complete_current_identity
        and record.state != 'shutdown-incomplete'
        and 0 <= current - last_seen < 15.0
    )


def _follow(
    inbox: RepairInbox,
    engine: RepairEngine,
    work: RepairWork,
    title: str,
    *,
    home: Path,
    stream,
    worker_available: Callable[[Path], bool],
    sleep: Callable[[float], None],
) -> RepairWork:
    if not worker_available(home):
        term.step(
            "info",
            "Running in this command",
            detail="No background repair worker is available.",
            stream=stream,
        )
        current = engine.run(work.work_id)
        render_work(current, title, stream=stream)
        if current.state not in _TERMINAL_WORK:
            term.step(
                "warn",
                "Repair is still pending",
                detail="Another repair worker holds the execution lock; rerun doctor --fix.",
                stream=stream,
            )
        return current

    recipe = inbox.recipe(work.recipe_id)
    progress = term.Progress(
        "Repairing . . .",
        max(2, len(recipe.steps) + 2),
        stream=stream,
        show_eta=recipe.safety.max_duration_seconds is not None,
    )
    try:
        current = work
        while current.state not in _TERMINAL_WORK:
            progress.set_note(current.state.replace("-", " ") + " . . .")
            progress.update(_progress_units(current, recipe))
            sleep(0.5)
            current = inbox.work(work.work_id)
            if not worker_available(home) and current.state not in _TERMINAL_WORK:
                break
        if current.state in _TERMINAL_WORK:
            progress.update(progress.total)
            progress.close()
        else:
            progress.close(status="interrupted")
            term.step(
                "info",
                "Repair view closed",
                detail="The durable repair remains queued or resumable.",
                stream=stream,
            )
        render_work(current, title, stream=stream)
        return current
    except KeyboardInterrupt:
        progress.close(status="interrupted")
        term.block(
            "Repair view closed.\n"
            "Repair continues in the background. Run daecore doctor to check its status.",
            stream=stream,
        )
        return inbox.work(work.work_id)


def _progress_units(work: RepairWork, recipe) -> int:
    if work.state in {"admitted", "queued", "retrying"}:
        return 0
    if work.state == "running":
        return 1
    step_ids = [step.step_id for step in recipe.steps]
    if work.last_step in step_ids:
        units = step_ids.index(work.last_step) + 1
        if work.state in {"step-applied", "verifying", "verified"}:
            units += 1
        return min(len(recipe.steps) + 1, units)
    return len(recipe.steps) + 1


def run_repair_inbox(
    *,
    home_dir=None,
    config_override=None,
    assume_yes: bool = False,
    dry_run: bool = False,
    stream=None,
    prompt=term.confirm,
    worker_available=_worker_available,
    sleep=time.sleep,
) -> bool:
    """Review exact registered consent/manual work without provisioning state."""
    output = stream or sys.stdout
    term.header("Daecore Repair", stream=output)
    try:
        with open_assurance_authority(
            home_dir=home_dir,
            config_override=config_override,
        ) as authority:
            registry = build_builtin_repair_registry()
            engine = RepairEngine(authority.ledger, registry)
            inbox = RepairInbox(authority.ledger, registry, engine)
            candidates = inbox.candidates()
            active = inbox.active_work()

            if not candidates and not active:
                term.summary("No repairs need review", ok=True, stream=output)
                return True

            failed = False
            followed: set[str] = set()
            for work in active:
                binding = registry.get(work.recipe_id)
                if binding is None:
                    render_work(work, "Unavailable registered repair", stream=output)
                    failed = True
                    continue
                current = _follow(
                    inbox,
                    engine,
                    work,
                    binding.recipe.presentation.title,
                    home=authority.home,
                    stream=output,
                    worker_available=worker_available,
                    sleep=sleep,
                )
                followed.add(work.work_id)
                failed = failed or current.state in {"blocked", "failed"}

            for candidate in candidates:
                render_candidate(candidate, stream=output)
                recipe = candidate.binding.recipe
                if candidate.existing_work_id is not None:
                    work = inbox.work(candidate.existing_work_id)
                    if work.work_id not in followed:
                        render_work(work, recipe.presentation.title, stream=output)
                    failed = failed or work.state in {"blocked", "failed"}
                    continue
                if recipe.classification is RepairClassification.MANUAL:
                    term.step(
                        "warn",
                        "Manual action required",
                        detail="Follow the exact steps above; no command was run.",
                        stream=output,
                    )
                    continue
                if dry_run:
                    term.step(
                        "info",
                        "Preview only",
                        detail="This repair was not admitted.",
                        stream=output,
                    )
                    continue
                try:
                    approved = prompt(
                        "Apply this repair?",
                        default=False,
                        assume_yes=assume_yes,
                        stream=sys.stderr,
                    )
                except RuntimeError:
                    approved = False
                if not approved:
                    term.step("skip", "Skipped", stream=output)
                    continue
                try:
                    work = inbox.admit(candidate)
                except RepairAdmissionRefused as exc:
                    term.step(
                        "fail",
                        "Repair was not admitted",
                        detail=exc.reason_code.replace("_", " "),
                        stream=output,
                    )
                    failed = True
                    continue
                if (
                    assume_yes
                    and not _stdin_is_tty()
                    and worker_available(authority.home)
                ):
                    render_work(work, recipe.presentation.title, stream=output)
                    continue
                current = _follow(
                    inbox,
                    engine,
                    work,
                    recipe.presentation.title,
                    home=authority.home,
                    stream=output,
                    worker_available=worker_available,
                    sleep=sleep,
                )
                failed = failed or current.state in {"blocked", "failed"}

            term.summary(
                "Repair review complete" if not failed else "Repair review needs attention",
                ok=not failed,
                stream=output,
            )
            return not failed
    except AssuranceAuthorityError as exc:
        term.step("fail", "Repair state unavailable", detail=str(exc), stream=output)
        term.summary("Repair review could not start", ok=False, stream=output)
        return False


def _stdin_is_tty() -> bool:
    try:
        return bool(sys.stdin.isatty())
    except Exception:
        return False


__all__ = ["run_repair_inbox"]
