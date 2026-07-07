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

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from daecore.doctor.setup_drift import (
    SentinelFixAction,
    collect_setup_sentinel_issues,
)
from daecore.inference.accelerator import (
    choose_runtime_install,
    detect_accelerator_status,
    format_runtime_install_hint,
)


class SafetyTier(Enum):
    """How aggressively ``--fix`` may resolve a finding."""

    AUTO = 'auto'
    PROMPT = 'prompt'
    INTERACTIVE = 'interactive'
    UNFIXABLE = 'unfixable'


@dataclass
class RemediationContext:
    """Inputs every remediation callable receives.

    Kept as a struct so the registry stays a plain ``dict[name, fn]``
    without leaking call-site shape into every entry's signature.
    """

    project_root: Path
    yes: bool = False
    dry_run: bool = False
    config: object | None = None


@dataclass
class RemediationOutcome:
    """Result of running a single remediation."""

    status: str  # 'fixed' | 'skipped' | 'prompt-required' | 'sidecar' | 'error' | 'noop'
    detail: str = ''


# Type alias for a remediation function — uniform shape per registry entry.
RemediationFn = Callable[[RemediationContext], RemediationOutcome]


@dataclass(frozen=True)
class RemediationEntry:
    """One check's classification + the callable that resolves it."""

    tier: SafetyTier
    fn: RemediationFn | None = None
    description: str = ''


class StaleDaemonPidUnavailable(RuntimeError):
    """A stale daemon is listening, but doctor could not map it to a PID."""


# Built-in remediation functions.
# ----------------------------------------------------------------------
# These are intentionally small wrappers over the existing setup verbs.
# Each remediation is idempotent — running it against a healthy state is
# a no-op; running it against a known drift state re-converges the
# install onto the current template.


def _remediate_setup_drift(ctx: RemediationContext) -> RemediationOutcome:
    """Re-run setup's hidden cleanup path to clear drift findings.

    Covers ``setup-split-scope`` and ``setup-sentinel-orphans`` style
    findings whose root cause is a stale template + stale dispatcher
    reference combo from a prior install.  The setup engine refuses to
    overwrite CUSTOMIZED files so the AUTO tier here is safe: a
    customized file surfaces as a sidecar in the per-host plan, not as
    a destructive overwrite.
    """
    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail='dry-run: would refresh setup and remove stale project-scope Daecore hook refs',
        )
    from daecore.setup import cli as setup_cli

    argv = [
        '--host', 'all',
        '--refresh-templates',
        '--migrate',
        '--yes',
        '--project-root', str(ctx.project_root),
    ]
    rc = setup_cli.main(argv)
    if rc == 0:
        return RemediationOutcome(status='fixed', detail='setup re-render succeeded')
    return RemediationOutcome(
        status='error',
        detail=f'setup re-render exited with code {rc}',
    )


def _remediate_setup_sentinel_orphans(ctx: RemediationContext) -> RemediationOutcome:
    """Back up orphaned hook targets, then re-run setup.

    This is intentionally narrower than ``_remediate_setup_drift``.
    A hook target with no parseable Daecore ownership line blocks the
    setup engine, so rerendering alone cannot fix it. Conversely, a
    target carrying a different/unknown key or content-hash drift may
    be user-modified; those are surfaced for operator action instead
    of being overwritten.
    """
    issues = collect_setup_sentinel_issues(ctx.project_root)
    if not issues:
        return RemediationOutcome(status='noop', detail='no setup sentinel issues found')

    blockers = [issue for issue in issues if issue.action is SentinelFixAction.BLOCK]
    if blockers:
        return RemediationOutcome(
            status='prompt-required',
            detail='; '.join(issue.detail for issue in blockers[:3]),
        )

    to_backup = [issue for issue in issues if issue.action is SentinelFixAction.BACKUP_THEN_SETUP]
    setup_only = [issue for issue in issues if issue.action is SentinelFixAction.SETUP_ONLY]

    if ctx.dry_run:
        parts: list[str] = []
        if to_backup:
            parts.append(f'would back up {len(to_backup)} orphan hook file(s)')
        if setup_only:
            parts.append(f'would repair {len(setup_only)} partial sentinel file(s)')
        parts.append('would refresh setup and remove stale project-scope Daecore hook refs')
        return RemediationOutcome(status='fixed', detail='dry-run: ' + '; '.join(parts))

    backups: list[tuple[Path, Path]] = []
    try:
        for issue in to_backup:
            backup = _next_orphan_backup_path(issue.path)
            issue.path.replace(backup)
            backups.append((issue.path, backup))

        outcome = _remediate_setup_drift(ctx)
        if outcome.status == 'fixed':
            detail = outcome.detail
            if backups:
                detail += f'; backed up {len(backups)} orphan hook file(s)'
            if setup_only:
                detail += f'; repaired {len(setup_only)} partial sentinel file(s)'
            return RemediationOutcome(status='fixed', detail=detail)

        restored = _restore_backups(backups)
        return RemediationOutcome(
            status='error',
            detail=f'{outcome.detail}; restored {restored} backed-up orphan hook file(s)',
        )
    except OSError as exc:
        restored = _restore_backups(backups)
        return RemediationOutcome(
            status='error',
            detail=f'orphan backup failed: {exc}; restored {restored} file(s)',
        )


def _next_orphan_backup_path(path: Path) -> Path:
    base = path.with_name(path.name + '.daecore-orphan-backup')
    candidate = base
    idx = 1
    while candidate.exists():
        candidate = path.with_name(f'{path.name}.daecore-orphan-backup.{idx}')
        idx += 1
    return candidate


def _restore_backups(backups: list[tuple[Path, Path]]) -> int:
    restored = 0
    for target, backup in reversed(backups):
        if target.exists() or not backup.exists():
            continue
        try:
            backup.replace(target)
            restored += 1
        except OSError:
            continue
    return restored


def _remediate_warm_reranker(ctx: RemediationContext) -> RemediationOutcome:
    """Re-download the reranker bundle by replaying the warm step."""
    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail='dry-run: would run `daecore warm` to refresh reranker bundle',
        )
    try:
        from daecore.doctor.checks import _check_reranker_cache
        from daecore.inference.warm import warm_models
        warm_models(ctx.config)
        finding = _check_reranker_cache(ctx.config)
        if finding.status != 'OK':
            return RemediationOutcome(
                status='error',
                detail=f'warm completed but reranker check is still {finding.status}: {finding.message}',
            )
        return RemediationOutcome(status='fixed', detail='reranker bundle refreshed')
    except ImportError:
        return RemediationOutcome(
            status='error',
            detail='daecore.inference.warm.warm_models not importable in this build',
        )
    except Exception as exc:  # noqa: BLE001
        return RemediationOutcome(status='error', detail=f'warm failed: {exc}')


def _remediate_warm_classifier(ctx: RemediationContext) -> RemediationOutcome:
    """Stage the comprehension-classifier bundle by replaying the warm step.

    Mirrors :func:`_remediate_warm_reranker`. ``warm_classifier`` is best-effort
    and never raises, so success is confirmed by re-running the check rather
    than by the staging call returning."""
    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail='dry-run: would run `daecore warm` to stage classifier bundle',
        )
    try:
        from daecore.doctor.checks import _check_classifier_cache
        from daecore.inference.warm import warm_models
        warm_models(ctx.config)
        finding = _check_classifier_cache(ctx.config)
        if finding.status != 'OK':
            return RemediationOutcome(
                status='error',
                detail=f'warm completed but classifier check is still {finding.status}: {finding.message}',
            )
        return RemediationOutcome(status='fixed', detail='classifier bundle staged')
    except ImportError:
        return RemediationOutcome(
            status='error',
            detail='daecore.inference.warm.warm_models not importable in this build',
        )
    except Exception as exc:  # noqa: BLE001
        return RemediationOutcome(status='error', detail=f'warm failed: {exc}')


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


def _remediate_unfixable(ctx: RemediationContext) -> RemediationOutcome:
    """Stub for findings that --fix cannot resolve on its own."""
    return RemediationOutcome(
        status='skipped',
        detail='finding requires operator action; --fix cannot resolve',
    )


def _remediate_repair_runtime_current(ctx: RemediationContext) -> RemediationOutcome:
    """Repoint ``runtime/current`` to the newest valid ``daecore-*/`` target.

    Idempotent: running against a healthy state is a no-op (the check
    only surfaces this finding when the pointer's target is missing).
    Falls back to ``skipped`` when no repair candidate exists — the
    operator must reinstall.
    """
    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail='dry-run: would repoint runtime/current to newest valid target',
        )
    from daecore.daemon import runtime
    target = runtime.find_repair_target()
    if target is None:
        return RemediationOutcome(
            status='skipped',
            detail='no valid runtime/daecore-*/ target found; reinstall required',
        )
    try:
        runtime.flip_to(target)
    except Exception as exc:  # noqa: BLE001
        return RemediationOutcome(
            status='error',
            detail=f'flip_to failed: {type(exc).__name__}: {exc}',
        )
    return RemediationOutcome(
        status='fixed',
        detail=f'repointed runtime/current → {target}',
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
                '`daecore hosts align --apply`, and refresh the fingerprint marker'
            ),
        )
    try:
        from daecore.daemon.identity import runtime_fingerprint
        from daecore.operations.host_align import (
            _write_align_marker,
            align_hosts,
            default_host_config_paths,
            read_align_marker,
        )
    except Exception as exc:  # noqa: BLE001
        return RemediationOutcome(
            status='error',
            detail=f'host_align import failed: {type(exc).__name__}: {exc}',
        )
    current_fp = runtime_fingerprint()
    stopped_pid: int | None = None
    try:
        stale_pid = _current_stale_daemon_pid()
    except StaleDaemonPidUnavailable as exc:
        return RemediationOutcome(
            status='prompt-required',
            detail=str(exc),
        )
    except Exception as exc:  # noqa: BLE001
        return RemediationOutcome(
            status='error',
            detail=f'stale daemon probe failed: {type(exc).__name__}: {exc}',
        )
    if stale_pid is not None:
        try:
            _terminate_pid(stale_pid)
        except Exception as exc:  # noqa: BLE001
            return RemediationOutcome(
                status='error',
                detail=f'failed to stop stale daemon PID {stale_pid}: {type(exc).__name__}: {exc}',
            )
        stopped_pid = stale_pid

    marker = read_align_marker()
    if stopped_pid is None and isinstance(marker, dict) and marker.get('fingerprint') == current_fp:
        return RemediationOutcome(
            status='noop',
            detail='host-align marker already pinned to current fingerprint',
        )
    paths = default_host_config_paths(ctx.project_root)
    try:
        report = align_hosts(paths, apply=True)
    except Exception as exc:  # noqa: BLE001
        return RemediationOutcome(
            status='error',
            detail=f'align_hosts failed: {type(exc).__name__}: {exc}',
        )
    if report.changed == 0:
        # Drop the marker manually so subsequent doctor passes converge.
        _write_align_marker(0, current_fp)
        detail = 'no host config changes were needed; marker refreshed for fingerprint pin'
        if stopped_pid is not None:
            detail = f'stopped stale daemon PID {stopped_pid}; {detail}'
        return RemediationOutcome(
            status='fixed',
            detail=detail,
        )
    detail = f'aligned {report.changed} host config(s); fingerprint marker refreshed'
    if stopped_pid is not None:
        detail = f'stopped stale daemon PID {stopped_pid}; {detail}'
    return RemediationOutcome(
        status='fixed',
        detail=detail,
    )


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
    import json
    import socket

    from daecore.envconf import get as envconf_get
    from daecore.paths import home

    port = int(envconf_get('DAECORE_DAEMON_PORT'))
    host = '127.0.0.1'

    # Confirm a daemon is actually bound; otherwise this check shouldn't
    # have fired and there's nothing to write.
    try:
        with socket.create_connection((host, port), timeout=1.0):
            pass
    except OSError:
        return RemediationOutcome(
            status='skipped',
            detail='daemon no longer bound; pidfile irrelevant',
        )

    pidfile = home() / 'daemon.pid'
    if pidfile.exists():
        return RemediationOutcome(
            status='skipped',
            detail=f'{pidfile} reappeared between check and fix',
        )

    try:
        owning_pid = _find_pid_owning_port(host, port)
    except Exception:  # noqa: BLE001
        owning_pid = None

    if owning_pid is None:
        return RemediationOutcome(
            status='prompt-required',
            detail=(
                f'Cannot determine PID owning {host}:{port} automatically. '
                f'Run `Get-NetTCPConnection -LocalPort {port}` (Windows) or '
                f'`lsof -i:{port}` (POSIX), then stop the daemon so the '
                f'launcher can respawn cleanly with a fresh pidfile.'
            ),
        )

    if ctx.dry_run:
        return RemediationOutcome(
            status='fixed',
            detail=f'[dry-run] would write {pidfile} with pid={owning_pid}',
        )

    # Fields mirror daecore.cli.daemon_commands:_write_pidfile_after_bind; python_executable=None
    # so _pidfile_claims_daemon treats interpreter as unrecorded (match-all).
    data = {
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
    }
    try:
        pidfile.parent.mkdir(parents=True, exist_ok=True)
        tmp = pidfile.with_suffix('.tmp')
        tmp.write_text(json.dumps(data, indent=2, default=str))
        tmp.replace(pidfile)
        return RemediationOutcome(
            status='fixed',
            detail=f'wrote {pidfile} from observed PID {owning_pid}',
        )
    except OSError as exc:
        return RemediationOutcome(
            status='error',
            detail=f'failed to write {pidfile}: {exc}',
        )


def _remediate_mcp_json_paths(ctx: RemediationContext) -> RemediationOutcome:
    """Stale .mcp.json paths — surface setup refresh pointer to operator.

    Running ``daecore setup --refresh-templates`` writes outside doctor's domain
    (project root, host configs, hooks). Doctor surfaces the instruction;
    the operator invokes it.
    """
    return RemediationOutcome(
        status='prompt-required',
        detail=(
            '.mcp.json references missing files. Run `daecore setup --refresh-templates` '
            'to refresh the template against the current daecore install. '
            'If the issue persists after refresh, run `daecore setup --check` '
            'to see what daecore expects vs. what is on disk.'
        ),
    )


def _remediate_mcp_json_template_hash(ctx: RemediationContext) -> RemediationOutcome:
    """Template hash drift — suggest ``daecore setup --refresh-templates``."""
    return RemediationOutcome(
        status='prompt-required',
        detail=(
            '.mcp.json template hash drift detected. Run `daecore setup '
            '--refresh-templates` to refresh against the current template, or '
            '`daecore setup --refresh-templates --force` to overwrite hand-edits.'
        ),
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
            'when no marker is present, run `daecore hosts align --apply` first.'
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
        description='Run daecore warm or daecore setup to install the configured embedder bundle.',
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
    'setup-ledger-writer': RemediationEntry(
        tier=SafetyTier.AUTO,
        fn=_remediate_setup_drift,
        description='Re-render setup to install the adoption-ledger Stop hook.',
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
    'ingest-perf': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Investigate the slow ingest (GPU batches spilling to CPU, a '
                    'provider/driver fallback, RAM-governor throttling), then re-run it; '
                    'the baseline resets automatically when the embedder/classifier '
                    'stack changes.',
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
    # Informational signals — --fix surfaces them but cannot resolve.
    'live-reindex': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Optional dependency only: install `watchdog` with `pip install daecore[live]` to enable live reindex.',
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
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore setup --refresh-templates` to update stale host files.',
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
        description='Run `daecore install` to wire the UserPromptSubmit salience relay '
                    '(prompt-salience-relay.js) into the configured Claude-Code host so '
                    'fired memories reach the agent at prompt time.',
    ),
    'reconciler-readback': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore inspect reconcilers` to review the reconciler drift / '
                    'breach evidence; for a BREACH, run `daecore breach acknowledge` after '
                    'investigating the integrity break.',
    ),
    'content-rekey-pending': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Back up the store, then run `daecore migrate content-rekey --apply` to '
                    're-key legacy records onto their content-only id so exact-repeat writes '
                    'reinforce instead of duplicating; --fix has no safe automated path here.',
    ),
    'content-rekey-integrity': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='A previous content-rekey migration was interrupted -- a crash-recovery '
                    'journal remains; re-run `daecore migrate content-rekey --apply` to finish '
                    'repairing record-reference integrity from the journal; --fix has no safe '
                    'automated path here.',
    ),
    'scope-default': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Scope mode is operator-configured via [scope] in daecore.toml.',
    ),
    'cwd-workspace-absorbed': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='Run `daecore absorb <path>` to index this workspace into the global corpus; '
                    'the index/schema checks reflect your other absorbed workspaces.',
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
        description='Inspect each affected project_key.enc; restore from `daecore backup` or re-derive via `daecore master rotate-key` when the rotate verb ships.',
    ),
    'page-checksum-mismatch': RemediationEntry(
        tier=SafetyTier.UNFIXABLE,
        fn=_remediate_unfixable,
        description='BREACH signal — stop writes to the affected project; restore from `daecore backup` or re-import a `daecore export` archive; review the host for media failure before re-enabling.',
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
        description='Inspect the migration_to_encrypted_failed event payload; plaintext source is preserved at `<home>/projects/<id>/.migrated_plaintext/` — investigate the root cause before retrying `daecore migrate-to-encrypted`.',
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
    'classify',
    'dispatch',
    'has_bi_temporal_skew_detected',
]
