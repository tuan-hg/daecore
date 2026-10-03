"""CLI support for moving DAECORE_HOME off virtualized filesystems.

The live move sequence is:

1.  Read the daemon pidfile at ``<source>/daemon.pid``. If a daemon is
    running, ask it to drain (SIGTERM on POSIX, ``taskkill /PID`` on
    Windows) and wait ``_DAEMON_STOP_TIMEOUT`` seconds for graceful exit.
    Force-kill (``SIGKILL`` / ``taskkill /F``) on timeout.
2.  Copy ``<source>`` to ``<source>.backup-<ts>`` so the operator has a
    rollback while the move is in flight. The backup directory is
    created and its ``daecore.retired.json`` marker is published
    atomically BEFORE any content is copied in, so a crash mid-copy
    always leaves an inert (marker-present) backup rather than an
    active-looking duplicate store. The default-safe path keeps the
    backup in place after the move so the operator chooses when to
    reclaim disk.
3.  Prepare an inert, sealed staging directory beside the target. On one
    filesystem, mark and rename the source into staging; across filesystems,
    copy and compare the complete tree identity. Atomically rename verified
    staging into place.
4.  Remove the source, write a sealed final relocation receipt, and remove
    the inert marker last.
5.  While the maintenance fence remains closed, verify the relocated identity
    and activate the destination: ``DAECORE_HOME`` is persisted for future
    processes (Windows: the user environment key; POSIX: a Daecore-owned
    block in the shell profile). Activation is not optional -- a home that
    cannot be activated is refused during planning, before anything moves.
6.  Reopen, then restart the daemon at ``<target>`` with ``DAECORE_HOME`` pointed at
    the new path.

Each step is fenced behind a module-level helper so tests can
monkeypatch the daemon-stop / restart machinery without spinning up a
real process.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from daecore import term
from daecore.cli import data, exit_codes
from daecore.cli.relocate_commands.activation import (
    ENV_VAR,
    ActivationError,
    ActivationPlan,
    apply_activation,
    plan_activation,
    restore_activation,
)
from daecore.cli.relocation_state import (
    RelocationResidual,
    RelocationStateError,
    classify_relocation_residual,
    normalize_relocation_path,
    payload_tree_sha256,
    publish_final_receipt,
    publish_relocation_marker,
    read_final_receipt,
    read_relocation_marker,
    relocation_paths_equal,
    relocation_staging_path,
)
from daecore.paths import home as daecore_home
from daecore.storage.database import invalidate_path
from daecore.subprocesses import no_window_kwargs

_DAEMON_STOP_TIMEOUT = 5.0


_DAEMON_POLL_INTERVAL = 0.1


RELOCATE_SCHEMA_VERSION = 1
"""Stable machine contract for `store relocate`.

Bumped only when an existing field changes meaning, name, type, or
nullability; new fields are additive.
"""


@dataclass(frozen=True)
class RelocatePlan:
    source: Path
    target: Path
    allowed: bool
    reason: str
    action_hint: str
    residual: RelocationResidual | None = None
    activation: ActivationPlan | None = None

    def to_dict(self) -> dict[str, object]:
        """The one shape both the human preview and ``--json`` render from."""
        return {
            "source": str(self.source),
            "target": str(self.target),
            "allowed": self.allowed,
            "reason": self.reason,
            "action_hint": self.action_hint,
            "activation": (
                None
                if self.activation is None
                else {
                    "supported": self.activation.supported,
                    "writable": self.activation.writable,
                    "predecessor": self.activation.predecessor,
                    "intended": self.activation.intended,
                    "targets": list(self.activation.targets),
                    "detail": self.activation.detail,
                }
            ),
        }


@dataclass(frozen=True)
class RelocateResult:
    source: Path
    target: Path
    moved: bool
    dry_run: bool
    detail: str
    backup: Path | None = None
    marker: Path | None = None
    daemon_stopped: bool = False
    daemon_restarted: bool = False
    activated: bool = False
    recovery_required: bool = False
    superseded_journal_id: str | None = None
    plan: RelocatePlan | None = None

    @property
    def successful(self) -> bool:
        if self.dry_run:
            return self.plan is not None and self.plan.allowed
        return self.moved and self.activated and not self.recovery_required

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": RELOCATE_SCHEMA_VERSION,
            "ok": self.successful,
            "source": str(self.source),
            "target": str(self.target),
            "moved": self.moved,
            "dry_run": self.dry_run,
            "detail": self.detail,
            "backup": str(self.backup) if self.backup else None,
            "marker": str(self.marker) if self.marker else None,
            "daemon_stopped": self.daemon_stopped,
            "daemon_restarted": self.daemon_restarted,
            "activated": self.activated,
            "recovery_required": self.recovery_required,
            "superseded_journal_id": self.superseded_journal_id,
            "plan": None if self.plan is None else self.plan.to_dict(),
        }


def _work_refusal(source: Path, target: Path, error: Exception) -> RelocatePlan:
    return RelocatePlan(
        source, target, False, f'operation work prevents relocation: {error}',
        'Finish pending operations and allow automatic cleanup to complete, then retry. '
        'Preserve any unknown work that still requires review.',
    )


def plan_relocate_home(source: Path, target: Path) -> RelocatePlan:
    """Resolve the complete relocation plan, including destination activation.

    Moving data without repointing future processes is a stranded
    installation, so a home that cannot be activated is refused here — before
    anything is copied — rather than reported as a partial success.
    """
    import daecore.cli.relocate_commands as _pkg
    source = normalize_relocation_path(source)
    target = normalize_relocation_path(target)
    source_final = source.resolve(strict=False)
    target_final = target.resolve(strict=False)
    if (
        source_final == target_final
        or target_final.is_relative_to(source_final)
        or source_final.is_relative_to(target_final)
    ):
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason="source and target paths overlap",
            action_hint="Choose a target outside the current Daecore home tree.",
        )
    if source.is_symlink() or not source.is_dir():
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason="source home is missing or is not a real directory",
            action_hint=(
                "Preserve the target and retry the same relocation command; "
                "Daecore recovers only from its sealed journal."
            ),
        )
    try:
        source_marker = read_relocation_marker(source)
    except RelocationStateError as exc:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason=f"source home has invalid relocation state: {exc}",
            action_hint="Retry the same relocation command after reviewing `daecore status`.",
        )
    if source_marker is not None:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason="source home is inert under an interrupted relocation",
            action_hint="Retry the same relocation command after reviewing `daecore status`.",
        )
    # The work area is reached only on this path, as in every other
    # command module that touches it.
    from daecore.work import WorkArea, WorkError

    try:
        WorkArea(source).require_relocation_ready()
    except (OSError, WorkError) as exc:
        return _work_refusal(source, target, exc)
    try:
        residual = classify_relocation_residual(source, target)
    except RelocationStateError as exc:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason=f"target cannot be safely restarted: {exc}",
            action_hint="Preserve the target and inspect its relocation state.",
        )
    probe_target = target.parent if residual and residual.location == "target" else target
    verdict = _pkg.probe_path_safety(probe_target)
    if verdict.status != "safe":
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason=(
                f"target filesystem refused ({verdict.rule}): {verdict.detail}; "
                f"final path: {verdict.final_path}"
            ),
            action_hint=(
                "Choose a local-only target and rerun `daecore store relocate "
                f"--to {target}` with the corrected path."
            ),
        )
    activation = plan_activation(target)
    if activation.blocked:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=False,
            reason=(
                "the destination cannot be activated for future processes: "
                f"{activation.detail}"
            ),
            action_hint=(
                "Daecore refuses to move a home it cannot repoint, because "
                "the next shell would resolve a home that no longer exists. "
                f"Make the persistent {ENV_VAR} setting writable and retry."
            ),
            activation=activation,
        )
    if residual is not None:
        return RelocatePlan(
            source=source,
            target=target,
            allowed=True,
            reason=(
                "target has one exact sealed relocation residual and can be "
                "restarted under offline maintenance"
            ),
            action_hint="The owned residual will be discarded and recopied.",
            residual=residual,
            activation=activation,
        )
    return RelocatePlan(
        source=source,
        target=target,
        allowed=True,
        reason="target is local-only and available",
        action_hint=(
            f"{ENV_VAR} will be set to the target for future processes."
        ),
        activation=activation,
    )


def _read_daemon_pid(source: Path) -> int | None:
    """Return the daemon PID only when pidfile and live health agree.

    Reads ``<source>/daemon.pid`` directly rather than through the process
    home — by the time relocate-home runs, ``DAECORE_HOME``
    may already be pointed at the target. A live PID is not ownership proof:
    a stale pidfile can name a recycled unrelated process, so relocation also
    requires a Daecore health response carrying the same PID and source home.
    """
    from daecore import relay
    from daecore.daemon import process_control as control
    from daecore.daemon.pidfile import read_pidfile

    try:
        record = read_pidfile(source / "daemon.pid")
    except OSError:
        return None
    if (
        record is None
        or record.kind != 'current'
        or record.pid is None
        or record.pid <= 0
    ):
        return None
    try:
        host = str(record.fields['host'])
        port = int(record.fields['port'])
    except (KeyError, TypeError, ValueError):
        return None
    if not host or not (0 < port <= 65535):
        return None
    # ``daecore_home`` is served only to an authenticated caller; the pidfile's
    # attach secret is the credential for the daemon that published it.
    health = control.daemon_health(host, port, secret=record.fields.get('attach_token'))
    if not relay.health_identifies_daecore(health):
        return None
    try:
        health_pid = int(health['pid'])
        health_home = Path(str(health['daecore_home']))
    except (KeyError, TypeError, ValueError):
        return None
    if health_pid != record.pid or not relocation_paths_equal(health_home, source):
        return None
    return record.pid


def _send_terminate(pid: int) -> None:
    """Ask ``pid`` to drain. POSIX SIGTERM, Windows graceful taskkill."""
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid)],
            capture_output=True,
            check=False,
            timeout=5.0,
            **no_window_kwargs(),
        )
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        pass


def _send_force_kill(pid: int) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/F"],
            capture_output=True,
            check=False,
            timeout=5.0,
            **no_window_kwargs(),
        )
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        pass


def stop_daemon(source: Path, *, timeout: float = _DAEMON_STOP_TIMEOUT) -> bool:
    """Stop the daemon owning ``<source>/daemon.pid``.

    Returns true only after the owned process is confirmed gone, whether it
    exited after the graceful request or the force-kill fallback.
    """
    from daecore.daemon import process_control as control

    pid = _read_daemon_pid(source)
    if pid is None or not control.process_alive(pid):
        return False
    _send_terminate(pid)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not control.process_alive(pid):
            return True
        time.sleep(_DAEMON_POLL_INTERVAL)
    _send_force_kill(pid)
    # One more bounded wait so the caller doesn't move files while the
    # OS is still tearing down handles.
    end = time.monotonic() + 1.0
    while time.monotonic() < end and control.process_alive(pid):
        time.sleep(_DAEMON_POLL_INTERVAL)
    return not control.process_alive(pid)


def restart_daemon(target: Path) -> bool:
    """Spawn a detached MCP launcher with DAECORE_HOME pinned to ``target``.

    Best-effort: returns True when spawn succeeded, False otherwise.
    Tests monkeypatch this to avoid spawning a real process.
    """
    target = normalize_relocation_path(target)
    from daecore.daemon.spawn_guard import (
        daemon_spawn_refusal,
        render_daemon_spawn_refusal,
    )

    refusal = daemon_spawn_refusal()
    if refusal is not None:
        render_daemon_spawn_refusal(refusal)
        return False

    env = os.environ.copy()
    env["DAECORE_HOME"] = str(target)
    cmd = [sys.executable, "-m", "daecore.scripts.mcp_launcher"]
    kwargs: dict = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": env,
    }
    if os.name == "nt":
        # A detached console interpreter gets a visible console window of its
        # own. The sibling windowless interpreter has none; if it is missing,
        # a hidden console keeps the console interpreter out of sight.
        windowless = Path(sys.executable).with_name("pythonw.exe")
        if windowless.is_file():
            cmd[0] = str(windowless)
        kwargs["creationflags"] = (
            subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
            | subprocess.CREATE_NEW_PROCESS_GROUP
        )
    else:
        kwargs["start_new_session"] = True
    try:
        subprocess.Popen(cmd, **kwargs)
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def _backup_path(source: Path) -> Path:
    """Return ``<source>.backup-<ts>`` next to ``source``."""
    ts = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    return source.parent / f"{source.name}.backup-{ts}"


def _same_filesystem(source: Path, target_parent: Path) -> bool:
    """Return whether a directory rename can stay on one filesystem."""
    try:
        return source.stat().st_dev == target_parent.stat().st_dev
    except OSError:
        return False


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via temp-file + fsync + os.replace.

    A crash mid-write leaves only the (unreferenced) temp file behind —
    ``path`` itself is either absent or the fully-written content, never
    a torn partial write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_retired_marker(
    backup: Path,
    source: Path,
    *,
    journal_id: str | None = None,
    target: Path | None = None,
) -> Path:
    """Publish the inert-backup marker.

    Called against a freshly-created, still-empty ``backup`` directory —
    the marker is published atomically (temp file + fsync + os.replace)
    so a crash at any point during this write leaves ``backup`` either
    absent or already carrying a fully-formed marker. Combined with the
    retire-then-copy ordering in ``relocate_home``, the backup can never
    be observed as an active-looking duplicate store missing its marker.

    A fenced relocation records its maintenance journal id and target so
    a crashed move's backup is bindable to the exact operation that made
    it — the anchor for restoring the source home.
    """
    marker = backup / "daecore.retired.json"
    payload = {
        "retired": True,
        "reason": "relocate-backup",
        "source": str(normalize_relocation_path(source)),
        "retired_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    }
    if journal_id is not None:
        payload["journal_id"] = journal_id
    if target is not None:
        payload["target"] = str(normalize_relocation_path(target))
    _atomic_write_text(marker, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    invalidate_path(backup)
    return marker


def relocate_home(
    source: Path,
    target: Path,
    *,
    dry_run: bool = False,
    stop_daemon_fn: Callable[[Path], bool] = stop_daemon,
    restart_daemon_fn: Callable[[Path], bool] = restart_daemon,
    before_move: Callable[[], None] | None = None,
    journal_id: str | None = None,
) -> RelocateResult:
    """Move ``source`` (a populated DAECORE_HOME) to ``target``.

    Parameters
    ----------
    source, target
        Resolved Daecore home paths.
    dry_run
        Plan-only mode — no daemon ops, no filesystem mutation.
    stop_daemon_fn, restart_daemon_fn
        Test seams. Production calls use the module-level
        ``stop_daemon`` / ``restart_daemon`` helpers; tests inject mocks
        to avoid real process work.
    before_move
        Optional coordinator callback invoked after the rollback backup is
        durable and immediately before the source or target is changed.
    journal_id
        Maintenance journal id of the owning fenced operation, recorded in
        the backup's retired marker so a crashed move's backup binds to
        the exact operation that made it.
    """
    import daecore.cli.relocate_commands as _pkg
    plan = _pkg.plan_relocate_home(source, target)
    if not plan.allowed:
        return RelocateResult(
            plan.source, plan.target, False, dry_run, plan.reason, plan=plan,
        )
    if dry_run:
        return RelocateResult(
            plan.source, plan.target, False, True, plan.reason, plan=plan,
        )
    if plan.residual is not None and before_move is None:
        return RelocateResult(
            plan.source,
            plan.target,
            False,
            False,
            "sealed relocation residual cleanup requires offline maintenance",
            plan=plan,
        )
    source = plan.source
    target = plan.target

    # Step 1: stop the running daemon (if any) so it isn't holding files
    # in ``source`` when the directory moves.
    daemon_stopped = bool(stop_daemon_fn(source))

    # The offline caller now excludes new operations and the daemon has
    # stopped. Recheck before creating even the rollback backup.
    # The work area is reached only on this path, as in every other
    # command module that touches it.
    from daecore.work import WorkArea, WorkError

    try:
        WorkArea(source).require_relocation_ready()
    except (OSError, WorkError) as exc:
        refusal = _work_refusal(source, target, exc)
        restarted = bool(restart_daemon_fn(source)) if daemon_stopped else False
        return RelocateResult(
            source, target, False, False, refusal.reason, daemon_stopped=daemon_stopped,
            daemon_restarted=restarted, plan=refusal,
        )

    # Step 2: backup source. The backup dir is made inert from its FIRST
    # byte — create it and publish the retired marker BEFORE any source
    # content is copied in, so a crash mid-copy always leaves a
    # marker-present (inert) backup rather than an active-looking
    # duplicate store. `mkdir` (exist_ok=False) preserves the prior
    # fail-loudly-on-name-collision behavior that `copytree(...,
    # dirs_exist_ok=False)` used to provide. shutil.copytree is the
    # default-safe choice for the content copy: disk peak doubles, but
    # the operator gets a rollback artefact for free. Skipped when source
    # has no payload.
    backup: Path | None = None
    if source.exists() and any(source.iterdir()):
        backup = _backup_path(source)
        backup.mkdir(parents=True)
        _write_retired_marker(
            backup,
            source,
            journal_id=journal_id,
            target=plan.target,
        )
        shutil.copytree(source, backup, symlinks=True, dirs_exist_ok=True)

    # Step 3: enter the mutation boundary, then discard only a residual whose
    # exact sealed marker still matches the plan. Planning itself is read-only.
    if before_move is not None:
        before_move()
    target.parent.mkdir(parents=True, exist_ok=True)
    if plan.residual is not None:
        _pkg.remove_relocation_residual(
            plan.residual,
            source=source,
            target=target,
        )
    if target.exists():
        # Preflight permits only an empty existing target. Remove that shell so
        # the verified staging directory can be renamed atomically into place.
        target.rmdir()

    move_journal_id = journal_id or uuid.uuid4().hex
    staging = relocation_staging_path(target)
    same_filesystem = _pkg._same_filesystem(source, target.parent)
    if same_filesystem:
        publish_relocation_marker(
            source,
            source=source,
            target=target,
            journal_id=move_journal_id,
            state="copying",
            payload_sha256=None,
            reason="relocate-staging",
        )
        os.replace(source, staging)
        staged_payload_sha256 = payload_tree_sha256(staging)
    else:
        staging.mkdir(parents=False, exist_ok=False)
        publish_relocation_marker(
            staging,
            source=source,
            target=target,
            journal_id=move_journal_id,
            state="copying",
            payload_sha256=None,
        )
        source_payload_sha256 = payload_tree_sha256(source)
        _pkg.copy_relocation_payload(source, staging)
        staged_payload_sha256 = payload_tree_sha256(staging)
        if staged_payload_sha256 != source_payload_sha256:
            raise RelocationStateError("relocation staging payload does not match the source")
    publish_relocation_marker(
        staging,
        source=source,
        target=target,
        journal_id=move_journal_id,
        state="verified",
        payload_sha256=staged_payload_sha256,
    )
    os.replace(staging, target)

    # The promoted target remains inert while the source is removed. Only the
    # sealed receipt plus final marker removal activates the new home.
    if source.exists():
        shutil.rmtree(source)
    receipt = publish_final_receipt(
        target,
        source=source,
        target=target,
        journal_id=move_journal_id,
        payload_sha256=staged_payload_sha256,
        set_env=True,
    )
    (target / "daecore.retired.json").unlink()
    invalidate_path(target)
    marker = target / "relocation.json"
    if not marker.is_file() or receipt != read_final_receipt(target):
        raise RelocationStateError("relocation receipt was not durably activated")

    # Persisting the home authority belongs to the fenced coordinator, after
    # the relocated identity verifies. This low-level primitive only records
    # the intent in the receipt.
    # Daemon restart at the new location. Best-effort — a failed
    # restart shouldn't undo the move that already succeeded.
    daemon_restarted = bool(restart_daemon_fn(target)) if daemon_stopped else False

    detail = f"moved {source} → {target}; backup at {backup}; DAECORE_HOME={target}"
    return RelocateResult(
        source=source,
        target=target,
        moved=True,
        dry_run=False,
        detail=detail,
        backup=backup,
        marker=marker,
        daemon_stopped=daemon_stopped,
        daemon_restarted=daemon_restarted,
        plan=plan,
        superseded_journal_id=(
            plan.residual.marker.journal_id
            if plan.residual is not None and plan.residual.marker is not None
            else None
        ),
    )


def _maintenance_recovery_pending() -> bool:
    """Report whether durable maintenance barriers remain armed."""
    try:
        from daecore.daemon.spawn_guard import maintenance_artifact_spawn_refusal

        return maintenance_artifact_spawn_refusal() is not None
    except Exception:  # noqa: BLE001 -- an unreadable barrier is itself a refusal state
        return True


def _render_plan(plan: RelocatePlan, flow) -> None:
    """Show the exact resolved plan a person is being asked to approve."""
    flow.stage(
        "resolved",
        "Resolved relocation plan",
        detail=f"{plan.source} -> {plan.target}",
    )
    flow.stage(
        "preflight",
        "Checking target filesystem and destination activation",
        detail=plan.reason,
    )
    activation = plan.activation
    if activation is not None:
        term.step(
            "info",
            "activation",
            detail=(
                f"{ENV_VAR}: "
                f"{activation.predecessor or '(unset)'} -> {activation.intended}"
            ),
            persistent=True,
            stream=sys.stdout,
        )


def cmd_relocate_home(args) -> int:
    """Move the active Daecore home and activate the destination.

    The move and the activation are one approved plan: relocation refuses
    before touching data if it cannot repoint future processes, because a home
    that moved without being activated is stranded rather than relocated.
    """
    import daecore.cli.relocate_commands as _pkg
    from daecore.cli.approval import ApprovalStatus, approve_binary

    source = normalize_relocation_path(daecore_home())
    target = normalize_relocation_path(Path(args.to))
    dry_run = bool(args.dry_run)
    as_json = bool(getattr(args, "json", False))
    assume_yes = bool(getattr(args, "yes", False))

    if as_json and not dry_run and not assume_yes:
        # JSON is non-interactive by construction, so it can never carry an
        # approval; refusing is the only honest answer.
        data.emit_json(
            RelocateResult(
                source=source,
                target=target,
                moved=False,
                dry_run=False,
                detail=(
                    "relocation with --json is non-interactive and requires "
                    "--yes to approve the resolved plan"
                ),
            ).to_dict()
        )
        return exit_codes.USAGE

    def apply() -> RelocateResult:
        if dry_run:
            return _pkg.relocate_home(source, target, dry_run=True)
        return _pkg._relocate_home_fenced(source, target)

    def failure_result(exc: BaseException) -> RelocateResult:
        # A failure after cutover leaves the installation fenced; the result
        # must carry that state, or a consumer reads a half-moved home as an
        # ordinary "move did not happen".
        return RelocateResult(
            source=source,
            target=target,
            moved=False,
            dry_run=False,
            detail=str(exc),
            recovery_required=_maintenance_recovery_pending(),
        )

    if as_json:
        plan = _pkg.plan_relocate_home(source, target)
        if not plan.allowed:
            data.emit_json(
                RelocateResult(
                    source=plan.source,
                    target=plan.target,
                    moved=False,
                    dry_run=dry_run,
                    detail=plan.reason,
                    plan=plan,
                ).to_dict()
            )
            return exit_codes.FAILED
        try:
            result = apply()
        except Exception as exc:  # noqa: BLE001 -- machine boundary
            result = failure_result(exc)
        data.emit_json(result.to_dict())
        if result.recovery_required:
            term.fix_hint("daecore status", stream=sys.stderr)
            term.step(
                "info",
                "if recovery refuses the interrupted relocation, restore the "
                "pre-move backup (<home>.backup-<timestamp>) and rerun",
                stream=sys.stderr,
            )
        return exit_codes.OK if result.successful else exit_codes.FAILED

    with term.lifecycle("Storage relocation", stream=sys.stdout) as flow:
        plan = _pkg.plan_relocate_home(source, target)
        _render_plan(plan, flow)
        if not plan.allowed:
            term.step(
                "fail",
                "relocation preflight refused",
                detail=plan.reason,
                stream=sys.stderr,
            )
            term.fix_hint(plan.action_hint, stream=sys.stderr)
            flow.finish("failed", detail=plan.reason)
            return exit_codes.FAILED

        decision = approve_binary(
            prompt=(
                f"Move the complete Daecore home to {plan.target} and set "
                f"{ENV_VAR} for future processes?"
            ),
            assume_yes=assume_yes,
            dry_run=dry_run,
        )
        if decision.status not in {
            ApprovalStatus.APPROVED, ApprovalStatus.NOT_REQUIRED,
        }:
            term.step(
                "fail",
                "relocation not approved",
                detail=decision.detail,
                stream=sys.stderr,
            )
            flow.finish("failed", detail="nothing was moved")
            return exit_codes.FAILED

        flow.stage(
            "apply",
            "Applying relocation plan",
            detail=(
                "dry-run"
                if dry_run
                else "fencing, backing up, moving, verifying, activating"
            ),
        )
        try:
            if dry_run:
                result = apply()
            else:
                with term.task("Moving DAECORE_HOME", stream=sys.stdout) as task:
                    result = apply()
                    task.stop(
                        "ok" if result.moved else "fail",
                        detail=str(target) if result.moved else result.detail,
                    )
        except Exception as exc:  # noqa: BLE001 -- CLI boundary
            term.step(
                "fail", "relocation failed", detail=str(exc), stream=sys.stderr,
            )
            pending = _maintenance_recovery_pending()
            term.fix_hint("daecore status", stream=sys.stderr)
            if pending:
                # The next admitted operation first tries the journal-bound
                # recovery adapter. Ambiguous artifacts stay closed.
                term.step(
                    "info",
                    "Daecore will try the sealed recovery plan on the next "
                    "attempt; if it refuses, preserve the reported artifacts",
                    stream=sys.stderr,
                )
            flow.finish(
                "failed",
                detail=(
                    "relocation requires recovery" if pending else "relocation failed"
                ),
            )
            return exit_codes.FAILED

        succeeded = result.successful
        term.step(
            "ok" if succeeded else "fail",
            "relocate",
            detail=result.detail,
            stream=sys.stdout,
        )
        term.step("info", ENV_VAR, detail=str(result.target), stream=sys.stdout)
        if result.marker:
            term.step("info", "marker", detail=str(result.marker), stream=sys.stdout)
        if result.moved and not result.activated:
            term.step(
                "warn",
                "activation incomplete",
                detail=(
                    f"the home moved but {ENV_VAR} was not persisted; set it "
                    "for your user and reopen your shell"
                ),
                persistent=True,
                stream=sys.stderr,
            )
        elif succeeded and not dry_run:
            term.step(
                "info",
                "next shell",
                detail=(
                    "reopen your terminal before the next Daecore command so "
                    f"it reads {ENV_VAR}={result.target}"
                ),
                persistent=True,
                stream=sys.stdout,
            )
        flow.stage(
            "verify",
            "Verifying relocated home",
            detail=(
                "dry-run remained write-free"
                if dry_run
                else f"moved={result.moved}; activated={result.activated}; "
                f"daemon_restarted={result.daemon_restarted}"
            ),
        )
        flow.finish("complete" if succeeded else "partial", detail=result.detail)
        return exit_codes.OK if succeeded else exit_codes.FAILED


def _relocation_identity_config(root: Path):
    root = normalize_relocation_path(root)
    return SimpleNamespace(
        repo_root=root,
        memory_root=root / "memory",
        index_path=root / "index.db",
    )


def _relocate_home_fenced(source: Path, target: Path) -> RelocateResult:
    import daecore.cli.relocate_commands as _pkg
    from daecore.daemon.fence import enter_offline_maintenance
    from daecore.daemon.maintenance.manifest import MaintenancePhase
    from daecore.operations.runtime import domain_operation_scope

    source = normalize_relocation_path(source)
    target = normalize_relocation_path(target)
    current_home = normalize_relocation_path(daecore_home())
    if not relocation_paths_equal(source, current_home):
        raise RuntimeError(
            "live relocation source must match the active DAECORE_HOME; "
            "use --dry-run to inspect an inactive source"
        )
    operation_type = "daecore.cli.store.relocate.apply"
    journal_id = uuid.uuid4().hex
    with domain_operation_scope(operation_type) as operation:
        fence = enter_offline_maintenance(
            _relocation_identity_config(source),
            operation_context=operation,
            operation_journal_kind="home-relocation-v1",
            operation_journal_id=journal_id,
        )
        with fence:
            cutover_started = False

            def before_move() -> None:
                nonlocal cutover_started
                fence.mark_cutover()
                from daecore.operations.contract import Authority, Effect

                for authority, effect in (
                    (Authority.CONFIGURATION, Effect.REPLACE),
                    (Authority.CANONICAL_STORE, Effect.REPLACE),
                    (Authority.INDEX_GENERATION, Effect.REPLACE),
                    (Authority.HOST_INTEGRATION, Effect.MUTATE),
                    (Authority.RECOVERY_ARTIFACT, Effect.MUTATE),
                ):
                    fence.operation_context.require(authority, effect)
                fence.release_home_local_daemon_lock()
                cutover_started = True

            try:
                result = _pkg.relocate_home(
                    source,
                    target,
                    dry_run=False,
                    stop_daemon_fn=lambda _source: False,
                    restart_daemon_fn=lambda _target: False,
                    before_move=before_move,
                    journal_id=journal_id,
                )
            except BaseException as exc:
                if not cutover_started and fence.manifest.phase is MaintenancePhase.FENCED:
                    fence.verify_frozen_and_reopen(
                        evidence={
                            "schema_version": 1,
                            "operation_type": operation_type,
                            "journal_id": journal_id,
                            "outcome": "preflight-refused",
                            "error_type": type(exc).__name__,
                        }
                    )
                raise
            if not result.moved:
                fence.verify_frozen_and_reopen(
                    evidence={
                        "schema_version": 1,
                        "operation_type": operation_type,
                        "journal_id": journal_id,
                        "outcome": "preflight-refused",
                    }
                )
                return result

            daemon_was_running = fence.daemon_was_running
            # Rebind this coordinator before verification or event emission.
            # Otherwise a post-move log write recreates the retired source home.
            os.environ["DAECORE_HOME"] = str(target)
            fence.daemon_was_running = False
            fence.config = _relocation_identity_config(target)
            # Activation is the second half of the same approved plan. It
            # revalidates its own predecessor immediately before writing, so an
            # authority someone else changed after approval refuses instead of
            # being overwritten.
            activation_plan = (
                result.plan.activation if result.plan is not None else None
            )
            evidence = {
                "schema_version": 1,
                "operation_type": operation_type,
                "journal_id": journal_id,
                "outcome": "home-relocated",
                "backup_created": result.backup is not None,
                "superseded_relocation_journal_id": result.superseded_journal_id,
                "activation_target": str(target),
            }
            from daecore.daemon.maintenance.identity import (
                capture_installation_identity,
            )
            from daecore.daemon.maintenance.verification import (
                installation_identity_sha256,
                operation_evidence_sha256,
            )

            selected = capture_installation_identity(fence.config)
            fence.begin_verification(
                expected_identity_sha256=installation_identity_sha256(selected),
                operation_verification_sha256=operation_evidence_sha256(evidence),
            )
            activated = activation_plan is None
            if activation_plan is not None:
                try:
                    apply_activation(activation_plan)
                    activated = True
                except ActivationError as exc:
                    # Returning while still VERIFYING makes the fence arm its
                    # journal-bound rollback. No daemon serves an unactivated
                    # destination, and the result keeps the physical truth:
                    # the move did happen.
                    return replace(
                        result,
                        moved=True,
                        daemon_stopped=daemon_was_running,
                        daemon_restarted=False,
                        activated=False,
                        recovery_required=True,
                        detail=(
                            f"{result.detail}; the home moved but {ENV_VAR} "
                            f"could not be persisted ({exc}). Daecore remains "
                            "closed until the sealed relocation recovery runs."
                        ),
                    )
            try:
                fence.reopen()
            except BaseException as exc:
                if activation_plan is not None and activated:
                    try:
                        restore_activation(activation_plan)
                    except ActivationError as rollback_exc:
                        raise ActivationError(
                            'relocation could not reopen, and its persistent '
                            f'activation could not be restored ({rollback_exc})'
                        ) from exc
                raise
            daemon_restarted = False
            if daemon_was_running and not (target / "disabled").is_file():
                daemon_restarted = _pkg.restart_daemon(target)
            return replace(
                result,
                daemon_stopped=daemon_was_running,
                daemon_restarted=daemon_restarted,
                activated=activated,
            )
