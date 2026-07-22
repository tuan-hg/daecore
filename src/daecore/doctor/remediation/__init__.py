"""Doctor → remediation classifier for ``daecore doctor --fix``.

Each fixable check declares a ``SafetyTier`` plus the remediation callable
that resolves it.  The CLI's ``--fix`` flow
walks doctor's check output, looks up the remediation here, and
dispatches per the tier:

- ``AUTO``        — idempotent re-render; runs without confirmation.
- ``PROMPT``      — overwrite that requires ``--yes`` (or a TTY confirm).
- ``INTERACTIVE`` — always refuses to overwrite; writes a ``.new`` sidecar
                   and surfaces the manual-resolution path.
- ``UNFIXABLE``   — finding is informational or requires environment
                   change (e.g. install a missing OS-level dependency).

Sentinel scope: only Daecore-owned target files are eligible for ``--fix``.
The setup engines already enforce this via the ``ORPHAN_FILE_NO_MARKER``
plan action; remediations that mutate disk delegate to the engine so an
unsentinel'd file at a Daecore-owned path is never touched.
"""
from __future__ import annotations

import hashlib
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

from daecore.doctor.remediation._common import (  # noqa: F401
    RemediationContext,
    RemediationEntry,
    RemediationFn,
    RemediationOutcome,
    SafetyTier,
    _remediate_unfixable,
)
from daecore.doctor.remediation.mcp_wiring import (  # noqa: F401
    _remediate_mcp_json_paths,
    _remediate_mcp_json_template_hash,
)
from daecore.doctor.remediation.models import (  # noqa: F401
    _remediate_warm_classifier,
    _remediate_warm_reranker,
)
from daecore.doctor.remediation.runtime import (  # noqa: F401
    _remediate_repair_runtime_current,
)
from daecore.doctor.remediation.setup_drift import (  # noqa: F401
    _next_orphan_backup_path,
    _remediate_setup_drift,
    _remediate_setup_sentinel_orphans,
)
from daecore.inference.accelerator import (
    choose_runtime_install,
    detect_accelerator_status,
    format_runtime_install_hint,
)


class StaleDaemonPidUnavailable(RuntimeError):
    """A stale daemon is listening, but doctor could not map it to a PID."""


@dataclass(frozen=True)
class _DaemonPidfilePlan:
    host: str
    port: int
    pidfile: Any
    owning_pid: int | None
    payload: bytes | None
    outcome: RemediationOutcome | None = None


@dataclass(frozen=True)
class _DaemonHealthPlan:
    current_fingerprint: str | None
    stale_pid: int | None
    config_paths: tuple[Any, ...]
    preimages: tuple[tuple[Any, bool, str | None], ...]
    canonical_command: str | None
    canonical_args: tuple[str, ...]
    outcome: RemediationOutcome | None = None


def _remediate_gpu_runtime(ctx: RemediationContext) -> RemediationOutcome:
    """Replace CPU-only ONNX Runtime with the recommended GPU runtime.

    This is PROMPT-tier because it mutates the active Python environment
    and may require network access. The command deliberately installs the
    ONNX Runtime provider package directly rather than re-installing
    ``daecore[gpu-*]``: ``fastembed`` depends on the CPU package name
    (``onnxruntime``), while accelerated runtime wheels share the same
    import namespace under different distribution names.
    """
    status = detect_accelerator_status()
    if status.accelerated_providers:
        return RemediationOutcome(
            status='noop',
            detail=f'accelerated provider already available: {list(status.accelerated_providers)}',
        )
    plan = choose_runtime_install(status)
    if plan is None:
        return RemediationOutcome(
            status='skipped',
            detail='no compatible GPU runtime plan detected for this machine',
        )
    return _apply_gpu_runtime_plan(ctx, plan, status=status)


def _apply_gpu_runtime_plan(
    ctx: RemediationContext,
    plan,
    *,
    status=None,
) -> RemediationOutcome:
    """Apply one already-selected provider plan after applicability revalidation.

    This boundary deliberately never calls ``choose_runtime_install``. Composite
    callers such as ``install`` can therefore approve a concrete package and
    consume that same object without a second material selection during apply.
    """
    status = status or detect_accelerator_status()
    if status.accelerated_providers:
        return RemediationOutcome(
            status='noop',
            detail=f'accelerated provider already available: {list(status.accelerated_providers)}',
        )
    if not status.gpu_hardware_detected:
        return RemediationOutcome(
            status='skipped',
            detail='the approved GPU runtime is no longer applicable on this machine',
        )
    allowed = {
        ('onnxruntime-directml', 'dml'),
        ('onnxruntime-gpu', 'cuda'),
    }
    if (getattr(plan, 'package', None), getattr(plan, 'provider_mode', None)) not in allowed:
        return RemediationOutcome(
            status='error',
            detail='the approved GPU runtime plan is not a supported provider package',
        )
    hint = format_runtime_install_hint(plan, python_executable=sys.executable)
    if ctx.dry_run:
        return RemediationOutcome(status='fixed', detail=f'dry-run: would run {hint}')

    if os.name == 'nt' and 'onnxruntime' in sys.modules:
        # Loaded DLLs cannot be replaced on Windows; a force-reinstall here
        # would fail with a permission error after downloading the wheel.
        return RemediationOutcome(
            status='error',
            detail=(
                'onnxruntime is already loaded in this process; the runtime '
                'switch must happen before any model loads. Rerun from a '
                f'fresh process: {hint}'
            ),
        )

    remove_accel_cmd = [
        sys.executable,
        '-m',
        'pip',
        'uninstall',
        '-y',
        'onnxruntime-directml',
        'onnxruntime-gpu',
    ]
    ensure_metadata_cmd = [sys.executable, '-m', 'pip', 'install', 'onnxruntime']
    install_accel_cmd = [
        sys.executable,
        '-m',
        'pip',
        'install',
        '--force-reinstall',
        '--no-deps',
        plan.package,
    ]
    try:
        remove_accel = subprocess.run(
            remove_accel_cmd,
            capture_output=True,
            text=True,
            timeout=120.0,
            check=False,
        )
        # Modern pip returns 0 when packages are absent, but older pip
        # behaviour has varied. Treat a non-zero exit as a real blocker.
        if remove_accel.returncode != 0:
            return RemediationOutcome(
                status='error',
                detail=(
                    f'pip uninstall accelerated runtimes failed with code '
                    f'{remove_accel.returncode}: '
                    f'{(remove_accel.stderr or remove_accel.stdout).strip()[:500]}'
                ),
            )
        ensure_metadata = subprocess.run(
            ensure_metadata_cmd,
            capture_output=True,
            text=True,
            timeout=300.0,
            check=False,
        )
        if ensure_metadata.returncode != 0:
            return RemediationOutcome(
                status='error',
                detail=(
                    f'pip install onnxruntime failed with code '
                    f'{ensure_metadata.returncode}: '
                    f'{(ensure_metadata.stderr or ensure_metadata.stdout).strip()[:500]}'
                ),
            )
        install_accel = subprocess.run(
            install_accel_cmd,
            capture_output=True,
            text=True,
            timeout=300.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return RemediationOutcome(status='error', detail=f'pip runtime switch failed: {exc}')

    if install_accel.returncode != 0:
        return RemediationOutcome(
            status='error',
            detail=(
                f'pip install {plan.package} failed with code {install_accel.returncode}: '
                f'{(install_accel.stderr or install_accel.stdout).strip()[:500]}'
            ),
        )
    return RemediationOutcome(
        status='fixed',
        detail=(
            f'installed {plan.package}; set DAECORE_USE_GPU={plan.provider_mode} '
            'before the next cold refresh'
        ),
    )


def _daemon_port() -> int:
    try:
        from daecore.envconf import get as envconf_get
        return int(envconf_get('DAECORE_DAEMON_PORT'))
    except Exception:
        return 7424


def _daemon_port_bound(host: str, port: int) -> bool:
    import socket

    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def _daemon_health_payload(host: str, port: int) -> dict | None:
    import json
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen

    if not _daemon_port_bound(host, port):
        return None

    request = Request(f'http://{host}:{port}/health', method='GET')
    try:
        with urlopen(request, timeout=2.0) as response:  # noqa: S310 - localhost daemon
            payload = json.loads(response.read(65536).decode('utf-8'))
    except (HTTPError, OSError, TimeoutError, URLError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _current_stale_daemon_pid() -> int | None:
    """Return the PID for a listening stale daemon, or None when current/absent."""
    from daecore.daemon.identity import runtime_fingerprint

    host = '127.0.0.1'
    port = _daemon_port()
    if not _daemon_port_bound(host, port):
        return None
    payload = _daemon_health_payload(host, port)
    if not (
        isinstance(payload, dict)
        and isinstance(payload.get('version'), str)
        and isinstance(payload.get('drain'), dict)
    ):
        raise StaleDaemonPidUnavailable(
            f'daemon is listening on {host}:{port}, but /health did not return '
            'a Daecore health payload; refusing marker-only remediation',
        )
    current_fingerprint = runtime_fingerprint()
    daemon_fingerprint = payload.get('runtime_fingerprint')
    if daemon_fingerprint == current_fingerprint:
        return None
    pid = _find_pid_owning_port(host, port)
    if pid is None:
        raise StaleDaemonPidUnavailable(
            f'stale daemon is listening on {host}:{port} '
            f'(daemon fingerprint={daemon_fingerprint!r}, '
            f'current fingerprint={current_fingerprint!r}) but no owning PID '
            'could be determined',
        )
    return pid


def _pid_exists(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == 'win32':
        try:
            out = subprocess.run(
                ['tasklist', '/FI', f'PID eq {pid}', '/NH'],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
        except (subprocess.SubprocessError, OSError):
            return True
        return str(pid) in out.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _terminate_pid(pid: int, timeout: float = 5.0) -> None:
    """Terminate an observed stale daemon process and wait for it to exit."""
    if pid == os.getpid():
        raise RuntimeError('refusing to terminate the current doctor process')
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_exists(pid):
            return
        time.sleep(0.1)

    if sys.platform == 'win32':
        subprocess.run(
            ['taskkill', '/PID', str(pid), '/T', '/F'],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    else:
        try:
            os.kill(pid, getattr(signal, 'SIGKILL', signal.SIGTERM))
        except ProcessLookupError:
            return

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_exists(pid):
            return
        time.sleep(0.1)
    raise RuntimeError(f'PID {pid} did not exit after termination request')


def _remediate_daemon_health_stale_fp(ctx: RemediationContext) -> RemediationOutcome:
    """Clear ``daemon-health`` by replacing the live stale daemon, not a marker."""
    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail=(
                'dry-run: would stop any stale daemon listener, run '
                '`daecore runtime hosts --apply`, and refresh the fingerprint marker'
            ),
        )
    return _apply_daemon_health_plan(ctx, _resolve_daemon_health_plan(ctx))


def _resolve_daemon_health_plan(ctx: RemediationContext) -> _DaemonHealthPlan:
    """Freeze the stale PID, canonical invocation, and every host preimage."""
    try:
        from daecore.daemon.identity import runtime_fingerprint
        from daecore.operations.host_align import (
            _canonical_mcp_invocation,
            default_host_config_paths,
            read_align_marker,
        )
    except Exception as exc:  # noqa: BLE001
        return _DaemonHealthPlan(
            None, None, (), (), None, (),
            RemediationOutcome(
                'error', f'host_align import failed: {type(exc).__name__}: {exc}',
            ),
        )
    current_fp = runtime_fingerprint()
    try:
        stale_pid = _current_stale_daemon_pid()
    except StaleDaemonPidUnavailable as exc:
        return _DaemonHealthPlan(
            current_fp, None, (), (), None, (),
            RemediationOutcome('prompt-required', str(exc)),
        )
    except Exception as exc:  # noqa: BLE001
        return _DaemonHealthPlan(
            current_fp, None, (), (), None, (),
            RemediationOutcome(
                'error', f'stale daemon probe failed: {type(exc).__name__}: {exc}',
            ),
        )
    marker = read_align_marker()
    if stale_pid is None and isinstance(marker, dict) and marker.get('fingerprint') == current_fp:
        return _DaemonHealthPlan(
            current_fp, None, (), (), None, (),
            RemediationOutcome(
                'noop', 'host-align marker already pinned to current fingerprint',
            ),
        )
    paths = tuple(default_host_config_paths(ctx.project_root))
    try:
        command, args = _canonical_mcp_invocation()
        preimages: list[tuple[Any, bool, str | None]] = []
        for path in paths:
            try:
                payload = path.read_bytes()
            except FileNotFoundError:
                preimages.append((path, False, None))
            else:
                preimages.append((path, True, hashlib.sha256(payload).hexdigest()))
    except Exception as exc:  # noqa: BLE001 - planning fails closed
        return _DaemonHealthPlan(
            current_fp, stale_pid, paths, (), None, (),
            RemediationOutcome(
                'error', f'host alignment planning failed: {type(exc).__name__}: {exc}',
            ),
        )
    return _DaemonHealthPlan(
        current_fp,
        stale_pid,
        paths,
        tuple(preimages),
        command,
        tuple(args),
    )


def _apply_daemon_health_plan(
    ctx: RemediationContext,
    plan: _DaemonHealthPlan,
) -> RemediationOutcome:
    """Validate and apply the frozen stale-daemon/host-alignment plan."""
    if plan.outcome is not None:
        return plan.outcome
    for path, expected_exists, expected_hash in plan.preimages:
        try:
            payload = path.read_bytes()
        except FileNotFoundError:
            payload = None
        except OSError as exc:
            return RemediationOutcome(
                'error', f'host config preimage validation failed: {path}: {exc}',
            )
        if (payload is not None) != expected_exists:
            return RemediationOutcome(
                'error', f'host config existence changed after planning: {path}',
            )
        actual_hash = hashlib.sha256(payload).hexdigest() if payload is not None else None
        if actual_hash != expected_hash:
            return RemediationOutcome(
                'error', f'host config content changed after planning: {path}',
            )
    try:
        observed_pid = _current_stale_daemon_pid()
    except StaleDaemonPidUnavailable as exc:
        return RemediationOutcome('prompt-required', str(exc))
    except Exception as exc:  # noqa: BLE001 - applicability validation fails closed
        return RemediationOutcome(
            'error', f'stale daemon revalidation failed: {type(exc).__name__}: {exc}',
        )
    if observed_pid not in {None, plan.stale_pid}:
        return RemediationOutcome(
            'error', 'stale daemon owner changed after remediation planning',
        )
    stopped_pid: int | None = None
    if observed_pid is not None:
        try:
            _terminate_pid(observed_pid)
        except Exception as exc:  # noqa: BLE001
            return RemediationOutcome(
                'error',
                f'failed to stop stale daemon PID {observed_pid}: '
                f'{type(exc).__name__}: {exc}',
            )
        stopped_pid = observed_pid

    try:
        from daecore.operations.host_align import _write_align_marker, align_hosts

        report = align_hosts(
            list(plan.config_paths),
            canonical_command=plan.canonical_command,
            canonical_args=list(plan.canonical_args),
            apply=True,
            restart_daemon_fn=lambda: False,
            write_marker_fn=lambda _changed, _fingerprint: None,
        )
        _write_align_marker(report.changed, plan.current_fingerprint)
    except Exception as exc:  # noqa: BLE001 - alignment failure is explicit
        return RemediationOutcome(
            'error', f'host alignment failed: {type(exc).__name__}: {exc}',
        )
    if report.changed == 0:
        detail = 'no host config changes were needed; marker refreshed for fingerprint pin'
        if stopped_pid is not None:
            detail = f'stopped stale daemon PID {stopped_pid}; {detail}'
        return RemediationOutcome('fixed', detail)
    detail = f'aligned {report.changed} host config(s); fingerprint marker refreshed'
    if stopped_pid is not None:
        detail = f'stopped stale daemon PID {stopped_pid}; {detail}'
    return RemediationOutcome('fixed', detail)


def _find_pid_owning_port(host: str, port: int) -> int | None:
    """Return the PID owning the TCP listener on host:port, or None.

    Windows: parse ``netstat -ano`` output. POSIX: run ``lsof``.
    Returns None on any failure rather than raising so the caller can
    degrade gracefully.
    """
    import subprocess
    import sys as _sys

    if _sys.platform == 'win32':
        try:
            out = subprocess.run(
                ['netstat', '-ano', '-p', 'TCP'],
                capture_output=True, text=True, timeout=5.0, check=False,
            )
            for line in out.stdout.splitlines():
                # Format: "  TCP    127.0.0.1:<port>   ...  LISTENING   <pid>"
                parts = line.split()
                if (
                    len(parts) >= 5
                    and parts[0] == 'TCP'
                    and parts[1].endswith(f':{port}')
                    and parts[3] == 'LISTENING'
                ):
                    try:
                        return int(parts[4])
                    except ValueError:
                        return None
        except (subprocess.SubprocessError, OSError):
            return None
        return None

    # POSIX
    try:
        out = subprocess.run(
            ['lsof', '-i', f':{port}', '-t', '-sTCP:LISTEN'],
            capture_output=True, text=True, timeout=5.0, check=False,
        )
        first_lines = out.stdout.strip().splitlines()
        if first_lines:
            return int(first_lines[0])
    except (subprocess.SubprocessError, OSError, ValueError):
        return None
    return None


def _remediate_daemon_pidfile(ctx: RemediationContext) -> RemediationOutcome:
    """Write daemon.pid from the bound port's observed PID (best-effort).

    Discovers the PID owning the configured port via ``netstat``/``lsof``
    and writes a recovery entry to ``~/.daecore/daemon.pid``. The written
    file carries ``_recovered=True`` so operators can identify it, and
    ``python_executable=None`` so ``_pidfile_claims_daemon`` treats the
    interpreter field as unrecorded (match-all). If PID discovery fails,
    surfaces operator instructions rather than writing an empty file.
    """
    return _apply_daemon_pidfile_plan(ctx, _resolve_daemon_pidfile_plan())


def _resolve_daemon_pidfile_plan() -> _DaemonPidfilePlan:
    """Freeze the observed listener PID and exact pidfile payload."""
    import json

    from daecore.envconf import get as envconf_get
    from daecore.paths import home

    port = int(envconf_get('DAECORE_DAEMON_PORT'))
    host = '127.0.0.1'
    pidfile = home() / 'daemon.pid'
    if not _daemon_port_bound(host, port):
        return _DaemonPidfilePlan(
            host, port, pidfile, None, None,
            RemediationOutcome('skipped', 'daemon no longer bound; pidfile irrelevant'),
        )
    if pidfile.exists():
        return _DaemonPidfilePlan(
            host, port, pidfile, None, None,
            RemediationOutcome(
                'skipped', f'{pidfile} reappeared between check and fix',
            ),
        )
    try:
        owning_pid = _find_pid_owning_port(host, port)
    except Exception:  # noqa: BLE001 - PID discovery fails closed below
        owning_pid = None
    if owning_pid is None:
        return _DaemonPidfilePlan(
            host, port, pidfile, None, None,
            RemediationOutcome(
                'prompt-required',
                f'Cannot determine PID owning {host}:{port} automatically. '
                f'Run `Get-NetTCPConnection -LocalPort {port}` (Windows) or '
                f'`lsof -i:{port}` (POSIX), then stop the daemon so the '
                f'launcher can respawn cleanly with a fresh pidfile.',
            ),
        )
    payload = json.dumps({
        'pid': owning_pid,
        'host': host,
        'port': port,
        'started_at': None,
        'idle_timeout_sec': None,
        'version': None,
        'python_executable': None,
        'config': None,
        '_recovered': True,
        '_recovered_at': time.time(),
    }, indent=2, default=str).encode('utf-8')
    return _DaemonPidfilePlan(host, port, pidfile, owning_pid, payload)


def _apply_daemon_pidfile_plan(
    ctx: RemediationContext,
    plan: _DaemonPidfilePlan,
) -> RemediationOutcome:
    """Validate and publish the frozen daemon pidfile plan."""
    if plan.outcome is not None:
        return plan.outcome
    if plan.pidfile.exists():
        return RemediationOutcome(
            'error', f'{plan.pidfile} appeared after remediation planning',
        )
    if not _daemon_port_bound(plan.host, plan.port):
        return RemediationOutcome('skipped', 'daemon no longer bound; pidfile irrelevant')
    try:
        current_pid = _find_pid_owning_port(plan.host, plan.port)
    except Exception:  # noqa: BLE001 - applicability validation fails closed
        current_pid = None
    if current_pid != plan.owning_pid:
        return RemediationOutcome(
            'error',
            'daemon listener ownership changed after remediation planning',
        )
    if ctx.dry_run:
        return RemediationOutcome(
            'fixed',
            f'[dry-run] would write {plan.pidfile} with pid={plan.owning_pid}',
        )
    from daecore._atomic_file import atomic_write_bytes

    try:
        plan.pidfile.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return RemediationOutcome('error', f'failed to create pidfile directory: {exc}')
    if plan.payload is None or not atomic_write_bytes(plan.pidfile, plan.payload):
        return RemediationOutcome('error', f'failed to write {plan.pidfile}')
    return RemediationOutcome(
        'fixed', f'wrote {plan.pidfile} from observed PID {plan.owning_pid}',
    )


# Registry — check name → entry.
# ----------------------------------------------------------------------
# Check names are the strings the doctor checks emit as their first
# tuple element.  Every registered doctor check must appear here with
# either a remediation or an explicit operator-action rationale. Names
# absent from this table are treated as unknown UNFIXABLE findings.

REMEDIATION_REGISTRY: dict[str, RemediationEntry] = {
    # Bootstrap/install checks — explicit operator-action contracts.
    'python': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Install Python 3.12 or newer, then reinstall Daecore in that runtime.',
    ),
    'runtime-install': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Install a non-editable Daecore runtime for normal MCP daemon use; '
            'use editable/source-backed runtimes only for deliberate development.'
        ),
    ),
    'uninstall-recovery': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Rerun the exact daecore uninstall or daecore install operation so '
            'the committed transaction can recover; never delete the external '
            'journal as a generic stale lock.'
        ),
    ),
    'sqlite-vec': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Reinstall Daecore so the sqlite-vec dependency is present in the active runtime.',
    ),
    'runtime-current': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_repair_runtime_current,
        description='Repoint runtime/current to the newest valid daecore-*/ target.',
    ),
    'maintenance-fence': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Run `daecore maintenance status`, then preview '
            '`daecore maintenance recover`; apply only the evidence-derived '
            'action. No generic maintenance-clear repair is safe.'
        ),
    ),
    'fs-virtualization': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Set DAECORE_HOME to a local-only path, then rerun install; '
            'review fs_virtualization_acknowledged if install was forced.'
        ),
    ),
    'daemon-health': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_daemon_health_stale_fp,
        description=(
            'Auto-clear stale daemon fingerprint via a host-align marker check; '
            'when no marker is present, run `daecore runtime hosts --apply` first.'
        ),
    ),
    'codex-cli-config-home': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Set CODEX_HOME for the process that launches Codex, or run daecore setup for Codex.',
    ),
    # Config/model/index checks — keep doctor --fix read-only until a
    # dedicated refresh/install remediation contract is designed.
    'config': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Create or correct a `daecore.toml` source override (optional), or run `daecore refresh` to (re)index via convention discovery.',
    ),
    'env-shadow': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Unset or correct the DAECORE_* environment variables shadowing daecore.toml.',
    ),
    'embedder': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run daecore runtime warm or daecore setup to install the configured embedder bundle.',
    ),
    'setup-split-scope': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_setup_drift,
        description='Re-run setup to scrub stale dispatcher references.',
    ),
    'setup-sentinel-orphans': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_setup_sentinel_orphans,
        description='Back up orphan hook files, then re-run setup.',
    ),
    'setup-context-binding': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Run `daecore setup --refresh-templates`, then start a fresh '
            'session in each installed host so the SessionStart bridge can '
            'record a validated receipt and handoff acknowledgement.'
        ),
    ),
    'setup-schema-version': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_setup_drift,
        description='Re-run setup to apply forward-only schema migrations.',
    ),
    'reranker': RemediationEntry(
        tier=SafetyTier.PROMPT,
        fn=_remediate_warm_reranker,
        description='Re-download the reranker bundle; touches HF cache on disk.',
    ),
    'classifier': RemediationEntry(
        tier=SafetyTier.PROMPT,
        fn=_remediate_warm_classifier,
        description='Stage the comprehension-classifier bundle from its public '
                    'Hugging Face repo; touches HF cache on disk.',
    ),
    'admission-prototypes': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore refresh` (or `daecore discover`) on a workspace '
                    'using the discovery cascade to warm the prototype-vector cache; '
                    'if the in-wheel prototype set itself fails to load or reports '
                    'an empty class, reinstall daecore.',
    ),
    'gpu': RemediationEntry(
        tier=SafetyTier.PROMPT,
        fn=_remediate_gpu_runtime,
        description=(
            'Replace CPU-only ONNX Runtime with the recommended GPU runtime '
            'for this machine.'
        ),
    ),
    'index': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run daecore refresh to build or repair the SQLite index.',
    ),
    'generation-pointer': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore refresh` to rebuild the index and reinstall the '
                    'generation pointer. --fix never writes a pointer directly: only '
                    'a verified build may publish one, and an unverified pointer is '
                    'exactly the state that fails closed.',
    ),
    'generation-artifacts': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Advisory only. Superseded generations and orphaned sidecars are '
                    'reclaimed by the next prune; run `daecore refresh` to trigger one. '
                    'Inspect quarantined build candidates before removing them — they '
                    'are retained as evidence of a rejected build.',
    ),
    'generation-integrity': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore refresh` to rebuild the index; the build publishes a '
                    'new generation only after the artifact itself verifies, so the '
                    'failing generation is replaced rather than repaired in place.',
    ),
    'generation-publication': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore refresh` to detect the interrupted publication and '
                    'complete it; doctor never reconciles publication state as part '
                    'of --fix.',
    ),
    'schema': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run daecore refresh to rebuild the index with the current schema.',
    ),
    'embed-geometry': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore refresh --reembed-only` to re-embed every chunk at '
                    'the current dense sequence budget; a plain refresh warm-reuses '
                    'the old-geometry vectors. Run a plain `daecore refresh` if the '
                    'drift was a source/config change rather than the budget.',
    ),
    'source-quality': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Review daecore.toml source globs/parsers, then run daecore refresh.',
    ),
    'source-globs': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Review daecore.toml and split or narrow overlapping source globs.',
    ),
    'discovery-cascade-notice': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Operator choice, not an automatic fix: set [discovery] cascade = false '
                    'in daecore.toml to index only declared [[sources]], add paths to '
                    '.daecoreignore, or set [discovery] cascade = true to accept and silence '
                    'this notice.',
    ),
    'update-available': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore update` to install the newer release; doctor '
                    'never self-updates as part of --fix.',
    ),
    'seed-drift': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore update` to converge the active runtime with '
                    'the pipx-installed version; doctor never self-updates as '
                    'part of --fix.',
    ),
    'reconcile-drift': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore reconcile` to converge the stored fingerprints '
                    'with the installed package; doctor never reconciles as part '
                    'of --fix.',
    ),
    'ingest-perf': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Investigate the slow ingest (GPU batches spilling to CPU, a '
                    'provider/driver fallback, RAM-governor throttling), then re-run it; '
                    'the baseline resets automatically when the embedder/classifier '
                    'stack changes.',
    ),
    'residency-decision': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Advisory only. If the served index recorded mid-build memory '
                    'pressure or an offline-required mode, inspect the build host '
                    'headroom and re-run `daecore refresh`; a healthy recorded mode '
                    'needs no action.',
    ),
    'residency-skip': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore refresh` to perform the deferred index rebuild; '
                    'it enters the exclusive offline maintenance path automatically '
                    'when the host cannot build it live.',
    ),
    'sample-query': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run daecore refresh and inspect index/source configuration if queries stay unavailable.',
    ),
    'memory-store': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run daecore install --check-records and review generated-memory store errors.',
    ),
    # MCP-wiring checks — daemon pidfile recovery and .mcp.json freshness.
    'daemon-pidfile': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_daemon_pidfile,
        description='Write daemon.pid from the bound port\'s observed PID.',
    ),
    'mcp-json-paths': RemediationEntry(
        tier=SafetyTier.PROMPT,
        fn=_remediate_mcp_json_paths,
        description='Stale .mcp.json paths — operator runs `daecore setup --refresh-templates`.',
    ),
    'mcp-json-template-hash': RemediationEntry(
        tier=SafetyTier.PROMPT,
        fn=_remediate_mcp_json_template_hash,
        description='Template hash drift — operator runs `daecore setup --refresh-templates`.',
    ),
    'daecore-on-path': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Set PATH so the daecore CLI shim is visible to fresh shells.',
    ),
    # Bi-temporal skew on cross-machine restore — operator-review only.
    # Detected when a source-provided ``valid_at`` is earlier than the local
    # ``observed_at`` resolved by Engine.remember(); the durable signal lives
    # in events.jsonl CREATED-event metadata, read via the helper
    # ``has_bi_temporal_skew_detected()`` exposed below. The registry key uses
    # snake_case to mirror the schema signal identifier (the existing kebab-case
    # keys correspond to doctor-checks-side names; this key is the signal
    # name itself).
    'bi_temporal_skew_detected': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Bi-temporal skew detected on a restored record (source valid_at '
            'predates local observed_at). Review the restored snapshot for '
            'cross-machine clock or provenance drift; --fix cannot resolve.'
        ),
    ),
    # Operator-owned signals — --fix surfaces them but cannot resolve.
    'live-reindex': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'The active runtime is missing the base `watchdog` dependency. '
            'Run `daecore update --full` to enable live reindex.'
        ),
    ),
    'event-log-errors': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Inspect event logs and root-cause the recorded errors; retry alone is not a fix.',
    ),
    'scanner-flagged': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Flagged records need operator review before quarantine clearance.',
    ),
    'env-vars': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Unset or rename unknown/deprecated DAECORE_* environment variables.',
    ),
    'mcp-rate-limit': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Inspect mcp_events.jsonl, stop runaway retry loops, or tune DAECORE_MCP_RATE_LIMIT_PER_MIN.',
    ),
    'setup-template-drift': RemediationEntry(
        tier=SafetyTier.PROMPT,
        fn=_remediate_setup_drift,
        description='Re-render the owned host templates to clear stale setup files. '
                    'CUSTOMIZED files stay operator-owned and are left untouched — if '
                    'drift persists there, run `daecore setup --refresh-templates`.',
    ),
    'read-audit-rate': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Inspect the agent loop that is producing the read-audit rate anomaly.',
    ),
    'salience-fire-unverified': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Set [salience] fire_unverified=false in daecore.toml to restore '
                    'the fail-closed pedigree floor.',
    ),
    'salience-relay': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore setup --host claude --refresh-templates` '
                    'interactively and approve only the intended host-settings change; '
                    'customized Claude settings are not safe for broad doctor auto-fix.',
    ),
    'plaintext-at-rest': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Preserve the named plaintext index/WAL files and wait for the '
                    'generation-safe encrypted-index migration; --fix has no safe '
                    'automated path. Review the artifacts only through an '
                    'encrypted channel.',
    ),
    'projection-outbox-lag': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description=(
            'Inspect the reported index/key condition, then restart the daemon '
            'to resume canonical projection-outbox draining. An obligation at '
            'the retry cap points at its own record: inspect last_error, then '
            'supersede or forget the record whose content cannot project — a '
            'restart does not clear a content-specific failure. --fix cannot '
            'safely discard or replay durable obligations.'
        ),
    ),
    'reconciler-readback': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore report inspect reconcilers` to review the reconciler drift / '
                    'breach evidence; for a BREACH, run `daecore archon acknowledge` after '
                    'investigating the integrity break.',
    ),
    'content-rekey-pending': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Back up the store, then run `daecore store rekey --apply` to '
                    're-key legacy records onto their content-only id so exact-repeat writes '
                    'reinforce instead of duplicating; --fix has no safe automated path here.',
    ),
    'content-rekey-integrity': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='A previous content-rekey migration was interrupted -- a crash-recovery '
                    'journal remains; re-run `daecore store rekey --apply` to finish '
                    'repairing record-reference integrity from the journal; --fix has no safe '
                    'automated path here.',
    ),
    'workspace-registry': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore absorb <path>` to register a workspace, `daecore refresh --all` '
                    'to index registered workspaces, or repair stale entries in '
                    '~/.daecore/config.toml.',
    ),
    # Encrypted Canonical Storage — operator-action remediations for the
    # F-encstore-* doctor signals. All UNFIXABLE because the failures
    # require operator intervention against keystore / TPM / store
    # integrity surfaces; --fix has no safe automated path.
    'keychain-unreachable-at-startup': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore doctor` for keystore backend diagnosis; install or repair the OS keychain / TPM backend, then restart the daemon.',
    ),
    'project-key-decrypt-fail': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Inspect each affected project_key.enc; restore from `daecore store backup` or re-derive via `daecore master rotate-key` when the rotate verb ships.',
    ),
    'page-checksum-mismatch': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='BREACH signal — stop writes to the affected project; restore a known-good backup with `daecore store restore <backup-dir>` or `daecore store import <archive>`; review the host for media failure before re-enabling.',
    ),
    'tpm-unavailable-after-opt-in': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run the escrow recovery flow; the TPM-bound master key cannot be recovered after a hardware change without escrow.',
    ),
    'machine-derived-tier-refused': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Install or configure a TPM or OS keychain backend so `resolve_key` returns a strong verdict, or set `DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK=1` for local development only.',
    ),
    'migration-verify-fail': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Inspect the migration_to_encrypted_failed event payload; plaintext source is preserved at `<home>/projects/<id>/.migrated_plaintext/` — investigate the root cause before retrying `daecore store encrypt`.',
    ),
    # Internal smoke entry — exercises the INTERACTIVE dispatch path so
    # the tier remains covered even when no real INTERACTIVE check is
    # registered. INTERACTIVE remediations have ``fn=None``; dispatch
    # surfaces the description to the user and refuses to auto-apply.
    '__interactive_smoke__': RemediationEntry(
        tier=SafetyTier.INTERACTIVE,
        fn=None,
        description='Internal smoke entry — INTERACTIVE remediations surface their description but never auto-apply.',
    ),
}


def classify(check_name: str) -> RemediationEntry:
    """Return the registered entry, or an UNFIXABLE default."""
    return REMEDIATION_REGISTRY.get(
        check_name,
        RemediationEntry(
            tier=SafetyTier.UNFIXABLE,
            fn=_remediate_unfixable,
            description='no remediation registered',
        ),
    )


def dispatch(
    check_name: str,
    status: str,
    *,
    ctx: RemediationContext,
) -> RemediationOutcome:
    """Run the remediation for ``check_name`` honoring its safety tier.

    Returns immediately with a ``noop`` outcome when status is ``OK``
    (nothing to fix) — the caller should never have routed in that
    case, but the guard makes the dispatcher safe to call defensively.
    """
    if status == 'OK':
        return RemediationOutcome(status='noop', detail='check passed; no action')
    entry = classify(check_name)
    if entry.tier == SafetyTier.UNFIXABLE:
        return RemediationOutcome(
            status='skipped',
            detail=f'{entry.description} Requires operator action; --fix cannot resolve automatically.',
        )
    if entry.tier == SafetyTier.INTERACTIVE:
        return RemediationOutcome(
            status='sidecar',
            detail=(
                f'{entry.description} CUSTOMIZED file detected; '
                'sidecar `.new` written. Resolve by hand, then re-run.'
            ),
        )
    if entry.fn is None:
        return RemediationOutcome(
            status='skipped',
            detail=f'no remediation registered for {check_name!r}',
        )
    if entry.tier == SafetyTier.PROMPT and not ctx.yes:
        return RemediationOutcome(
            status='prompt-required',
            detail=f'{entry.description} Re-run with --yes to proceed.',
        )
    return entry.fn(ctx)


@dataclass(frozen=True)
class ResolvedRemediation:
    """One finding's tier, callable, and any material selection frozen up front."""

    check_name: str
    finding_status: str
    entry: RemediationEntry
    fn: RemediationFn | None
    kind: str = 'callable'
    payload: Any = None
    planning_error: str | None = None
    execution_key: str | None = None


def resolve_remediation(
    check_name: str,
    status: str,
    *,
    ctx: RemediationContext,
    cache: dict[str, Any] | None = None,
) -> ResolvedRemediation:
    """Resolve one doctor action without applying it or asking for approval."""
    entry = classify(check_name)
    if status == 'OK' or entry.tier in {SafetyTier.UNFIXABLE, SafetyTier.INTERACTIVE}:
        return ResolvedRemediation(check_name, status, entry, entry.fn)
    if entry.fn is None:
        return ResolvedRemediation(check_name, status, entry, None)
    if check_name == 'gpu':
        try:
            accelerator_status = detect_accelerator_status()
            runtime_plan = (
                None
                if accelerator_status.accelerated_providers
                else choose_runtime_install(accelerator_status)
            )
        except Exception as exc:  # noqa: BLE001 - planning fails closed
            return ResolvedRemediation(
                check_name,
                status,
                entry,
                entry.fn,
                kind='gpu',
                planning_error=f'GPU remediation planning failed: {type(exc).__name__}: {exc}',
            )
        return ResolvedRemediation(
            check_name,
            status,
            entry,
            entry.fn,
            kind='gpu',
            payload=(accelerator_status, runtime_plan),
        )
    if check_name == 'daemon-pidfile':
        try:
            pidfile_plan = _resolve_daemon_pidfile_plan()
        except Exception as exc:  # noqa: BLE001 - planning fails closed
            return ResolvedRemediation(
                check_name,
                status,
                entry,
                entry.fn,
                kind='daemon-pidfile',
                planning_error=(
                    'daemon pidfile remediation planning failed: '
                    f'{type(exc).__name__}: {exc}'
                ),
            )
        return ResolvedRemediation(
            check_name,
            status,
            entry,
            entry.fn,
            kind='daemon-pidfile',
            payload=pidfile_plan,
        )
    if check_name == 'daemon-health' and not ctx.dry_run:
        try:
            daemon_health_plan = _resolve_daemon_health_plan(ctx)
        except Exception as exc:  # noqa: BLE001 - planning fails closed
            return ResolvedRemediation(
                check_name,
                status,
                entry,
                entry.fn,
                kind='daemon-health',
                planning_error=(
                    'daemon health remediation planning failed: '
                    f'{type(exc).__name__}: {exc}'
                ),
            )
        return ResolvedRemediation(
            check_name,
            status,
            entry,
            entry.fn,
            kind='daemon-health',
            payload=daemon_health_plan,
        )
    if check_name in {
        'setup-split-scope',
        'setup-schema-version',
    }:
        # The setup plan (and its one-shot apply) is scoped per workspace root:
        # a multi-workspace doctor pass plans and applies once per root rather
        # than reusing the first root's plan everywhere.
        setup_key = f'setup-drift@{ctx.project_root}'
        try:
            cache = cache if cache is not None else {}
            if setup_key not in cache:
                from daecore.doctor.remediation.setup_drift import _resolve_setup_plan

                cache[setup_key] = _resolve_setup_plan(ctx)
            setup_plan = cache[setup_key]
            if isinstance(setup_plan, int):
                raise RuntimeError(f'setup planning exited with code {setup_plan}')
        except Exception as exc:  # noqa: BLE001 - planning fails closed
            return ResolvedRemediation(
                check_name,
                status,
                entry,
                entry.fn,
                kind='setup-drift',
                planning_error=(
                    'setup remediation planning failed: '
                    f'{type(exc).__name__}: {exc}'
                ),
                execution_key=setup_key,
            )
        return ResolvedRemediation(
            check_name,
            status,
            entry,
            entry.fn,
            kind='setup-drift',
            payload=setup_plan,
            execution_key=setup_key,
        )
    # Freeze the actual callable. A registry edit during an interactive prompt
    # cannot redirect the approved action to a different implementation.
    return ResolvedRemediation(check_name, status, entry, entry.fn)


def apply_resolved_remediation(
    plan: ResolvedRemediation,
    *,
    ctx: RemediationContext,
) -> RemediationOutcome:
    """Apply one resolved doctor action without reclassification or reselection."""
    if plan.finding_status == 'OK':
        return RemediationOutcome(status='noop', detail='check passed; no action')
    if plan.planning_error:
        return RemediationOutcome(status='error', detail=plan.planning_error)
    if plan.entry.tier == SafetyTier.UNFIXABLE:
        return RemediationOutcome(
            status='skipped',
            detail=(
                f'{plan.entry.description} Requires operator action; '
                '--fix cannot resolve automatically.'
            ),
        )
    if plan.entry.tier == SafetyTier.INTERACTIVE:
        return RemediationOutcome(
            status='sidecar',
            detail=(
                f'{plan.entry.description} CUSTOMIZED file detected; '
                'sidecar `.new` written. Resolve by hand, then re-run.'
            ),
        )
    if plan.fn is None:
        return RemediationOutcome(
            status='skipped',
            detail=f'no remediation registered for {plan.check_name!r}',
        )
    if plan.entry.tier == SafetyTier.PROMPT and not ctx.yes:
        return RemediationOutcome(
            status='prompt-required',
            detail=f'{plan.entry.description} Re-run with --yes to proceed.',
        )
    if plan.kind == 'gpu':
        accelerator_status, runtime_plan = plan.payload
        if accelerator_status.accelerated_providers:
            return RemediationOutcome(
                status='noop',
                detail=(
                    'accelerated provider already available: '
                    f'{list(accelerator_status.accelerated_providers)}'
                ),
            )
        if runtime_plan is None:
            return RemediationOutcome(
                status='skipped',
                detail='no compatible GPU runtime plan detected for this machine',
            )
        return _apply_gpu_runtime_plan(
            ctx,
            runtime_plan,
            status=accelerator_status,
        )
    if plan.kind == 'daemon-pidfile':
        return _apply_daemon_pidfile_plan(ctx, plan.payload)
    if plan.kind == 'daemon-health':
        return _apply_daemon_health_plan(ctx, plan.payload)
    if plan.kind == 'setup-drift':
        from daecore.setup.cli import apply_setup_plan

        rc = apply_setup_plan(plan.payload)
        if rc == 0:
            return RemediationOutcome(
                'fixed',
                'dry-run: would refresh setup and remove stale project-scope '
                'Daecore hook refs'
                if ctx.dry_run else 'setup re-render succeeded',
            )
        return RemediationOutcome('error', f'setup re-render exited with code {rc}')
    return plan.fn(ctx)


def has_bi_temporal_skew_detected(store) -> bool:
    """Return True when any record in ``store`` carries a skew-detected signal.

    The signal is set by ``Engine.remember()`` on the CREATED event metadata
    whenever a caller-supplied ``valid_at`` is earlier than the resolved
    local ``observed_at``. Because events.jsonl is the
    durable append-only history, the signal survives daemon restarts and
    fresh ``MemoryStore`` instances pointing at the same memory root.

    The store accepts any object exposing ``list_events()`` returning event
    records with a ``.metadata`` dict — that matches both the public
    ``MemoryStore`` and the underlying ``JsonlBackend``.
    """
    try:
        events = store.list_events()
    except Exception:  # noqa: BLE001
        return False
    for event in events:
        metadata = getattr(event, 'metadata', None) or {}
        if metadata.get('bi_temporal_skew_detected') is True:
            return True
    return False


__all__ = [
    'REMEDIATION_REGISTRY',
    'RemediationContext',
    'RemediationEntry',
    'RemediationFn',
    'RemediationOutcome',
    'SafetyTier',
    'ResolvedRemediation',
    'apply_resolved_remediation',
    'classify',
    'dispatch',
    'resolve_remediation',
    'has_bi_temporal_skew_detected',
]
