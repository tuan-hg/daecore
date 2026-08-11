"""Runtime, install-isolation, and environment doctor checks."""

from __future__ import annotations

from daecore.doctor.checks._common import DoctorFinding
from daecore.paths import effective_home
from daecore.setup.fs_probe import read_virtualization_ack
from daecore.storage.fs_safety import probe_path_safety


def _check_python() -> DoctorFinding:
    import sys as _s
    v = _s.version_info
    if (v.major, v.minor) < (3, 12):
        return DoctorFinding('python', 'FAIL', f'{v.major}.{v.minor} — daecore requires Python ≥ 3.12')
    return DoctorFinding('python', 'OK', f'{v.major}.{v.minor}.{v.micro}')


def _check_runtime_install_isolation() -> DoctorFinding:
    """Warn when the active runtime is editable/source-backed."""
    from daecore.setup.render import runtime_project_location

    source_backed = runtime_project_location()
    if source_backed is None:
        return DoctorFinding('runtime-install', 'OK', 'non-editable Daecore package runtime')
    return DoctorFinding(
        'runtime-install',
        'WARN',
        f'active Daecore package is editable/source-backed at {source_backed}. MCP host configs '
        'created from this interpreter use live source code; install a '
        'non-editable wheel/pipx runtime for normal daemon use, or pass '
        '--allow-editable-runtime only for deliberate Daecore development.',
    )


def _check_runtime_current() -> DoctorFinding:
    """Report on ``runtime/current`` health via :mod:`daecore.daemon.runtime`.

    Outcomes:

    - ``OK`` when no pointer exists (side-by-side updates not yet used — normal
      on fresh installs).
    - ``OK`` when the pointer resolves to an existing target.
    - ``FAIL`` when the pointer exists but the target is gone (BROKEN).
      The registered remediation calls ``runtime.find_repair_target`` +
      ``runtime.flip_to`` to repoint to the newest valid candidate.
    """
    from daecore.daemon import runtime
    h = runtime.health()
    if h.state == runtime.RuntimeState.BROKEN:
        msg = f'pointer → {h.current_target} (target missing)'
        if h.has_repair_target:
            msg += '; repair target available'
        return DoctorFinding('runtime-current', 'FAIL', msg)
    if h.current_target is None:
        return DoctorFinding(
            'runtime-current', 'OK',
            'managed runtime not configured — the CLI runs its installed '
            'package directly',
        )
    return DoctorFinding('runtime-current', 'OK', f'pointer → {h.current_target}')


def _check_sqlite_vec() -> DoctorFinding:
    try:
        import sqlite_vec  # noqa: F401
    except ImportError as e:
        return DoctorFinding('sqlite-vec', 'FAIL', f'import failed ({e}); reinstall daecore')
    return DoctorFinding('sqlite-vec', 'OK', 'importable')


def _check_environment() -> DoctorFinding:
    """One verdict for the process environment's DAECORE_* variables.

    Two facts share the row because both are process-global env hygiene: a
    typo'd variable (``DAECORE_RERANK_MOD=cross-encoder``) would otherwise
    be silently ignored (retired names are unknown rather than silently
    accepted), and a forgotten model override changes retrieval behavior
    with nothing in daecore.toml to show for it.
    """
    try:
        from daecore import envconf
    except ImportError:
        return DoctorFinding('environment', 'SKIP', 'envconf module not importable')

    problems: list[str] = []
    unknown = envconf.unknown_env_vars()
    if unknown:
        problems.append(f'unknown DAECORE_* var(s): {", ".join(unknown)}')
    shadows = [
        f'{name}={envconf.get(name)}'
        for name in ('DAECORE_EMBED_MODEL', 'DAECORE_RERANKER')
        if envconf.get(name)
    ]
    if shadows:
        problems.append('; '.join(shadows) + ' (env overrides toml)')
    if not problems:
        return DoctorFinding(
            'environment', 'OK',
            'all DAECORE_* env vars registered; none overriding toml models',
        )
    return DoctorFinding('environment', 'WARN', '; '.join(problems))


def _check_scanner_flagged() -> DoctorFinding:
    """Surface scanner state and per-source record counts.

    Three states:
      OK   — scanner imports, zero flagged, zero unavailable on disk
      WARN — scanner imports but flagged or unavailable counts > 0,
             OR scanner cannot be imported (current writes admit unscanned records)

    Key name ``scanner-flagged`` is the stable external surface.
    """
    try:
        from daecore.security.scanner import get_flagged_count
        scanner_available = True
        quarantine_count = get_flagged_count()
    except ImportError:
        scanner_available = False
        quarantine_count = 0

    try:
        from daecore.memory.inspection import record_safety_counts
        remembered_flagged, remembered_unavailable = record_safety_counts()
    except Exception:
        remembered_flagged = 0
        remembered_unavailable = 0

    if not scanner_available:
        return DoctorFinding(
            'scanner-flagged',
            'WARN',
            'Scanner module unavailable — current writes admit records UNSCANNED. '
            'Install daecore with security extras (`pip install daecore[security]`). '
            f'{remembered_unavailable} historical unscanned record(s) on disk. '
            'Run `daecore install --check-records` to review.',
        )

    total = quarantine_count + remembered_flagged + remembered_unavailable
    if total == 0:
        return DoctorFinding('scanner-flagged', 'OK', 'no quarantine tombstones, no flagged or unscanned records')
    # Only the non-zero populations render — "0 unscanned record(s)" is noise
    # that makes a healthy axis read as part of the problem.
    parts = [
        text
        for count, text in (
            (quarantine_count, f'{quarantine_count} quarantine tombstone(s)'),
            (remembered_flagged, f'{remembered_flagged} flagged remembered record(s)'),
            (remembered_unavailable, f'{remembered_unavailable} unscanned record(s)'),
        )
        if count
    ]
    return DoctorFinding(
        'scanner-flagged',
        'WARN',
        ', '.join(parts)
        + '. Review ~/.daecore/quarantine/ and run `daecore install --check-records`.',
    )


def _check_gpu() -> DoctorFinding:
    """Heuristic GPU-provider detection — informational, never fails."""
    from daecore.inference import accelerator

    status = accelerator.detect_accelerator_status()
    if status.import_error:
        plan = (
            accelerator.choose_runtime_install(status)
            or accelerator.runtime_install_plan('cpu')
        )
        return DoctorFinding(
            'gpu',
            'WARN',
            f'onnxruntime not importable ({status.import_error}); '
            f'{accelerator.format_runtime_install_hint(plan)}',
        )
    if status.accelerated_providers:
        return DoctorFinding('gpu', 'OK', f'available: {list(status.accelerated_providers)}')
    shadowed = status.shadowed_provider_package
    if shadowed is not None:
        shadowed_mode = 'cuda' if shadowed == 'onnxruntime-gpu' else 'dml'
        return DoctorFinding(
            'gpu',
            'WARN',
            f'{shadowed} is installed but its provider did not load — a '
            'plain `onnxruntime` package installed after it owns the shared '
            'import namespace, silently dropping indexing to CPU. '
            f'Run `daecore update --accelerator {shadowed_mode}` to rebuild '
            'the runtime with a coherent accelerated install.',
        )
    plan = accelerator.choose_runtime_install(status)
    if plan is not None:
        # Hardware IS present and the install would change the outcome, so
        # this stays a WARN: it names something the operator can act on.
        return DoctorFinding(
            'gpu',
            'WARN',
            'GPU hardware detected, but indexing is currently CPU-only and '
            'the default reranker is unavailable; '
            f'{accelerator.format_runtime_install_hint(plan)}',
        )
    notice = accelerator.accelerator_notice(status)
    if notice:
        return DoctorFinding('gpu', 'WARN', notice)
    # No GPU at all: nothing the operator does on this machine clears it.
    # WARN is reserved for states an action can change, so a permanent
    # hardware fact reports as INFO instead of nagging on every run.
    return DoctorFinding(
        'gpu',
        'INFO',
        'CPU-only ONNX Runtime. Dense retrieval remains available, but the '
        'default reranker requires CUDA or DirectML and will be skipped.',
    )


def _check_fs_virtualization(config) -> DoctorFinding:
    """Render the active-store filesystem verdict and acknowledgement scope."""
    from daecore.paths import home
    acknowledgement = read_virtualization_ack()
    targets = [('system_home', home())]
    store_home = effective_home(config)
    if store_home != targets[0][1]:
        targets.append(('effective_store_home', store_home))
    verdicts = [
        (scope, probe_path_safety(path))
        for scope, path in targets
    ]

    def _priority(item) -> int:
        _scope, candidate = item
        if candidate.rule == 'retired-marker':
            return 5
        if candidate.status == 'indeterminate':
            return 4
        if candidate.status == 'unsafe' and not candidate.overridable:
            return 3
        if candidate.status == 'unsafe':
            return 2
        return 1

    scope, verdict = max(verdicts, key=_priority)
    scope_text = f'scope={scope}; ' if len(targets) > 1 else ''
    prefix = (
        f'Filesystem safety {scope_text}rule={verdict.rule}; '
        f'final_path={verdict.final_path}; '
    )

    if verdict.rule == 'retired-marker':
        return DoctorFinding(
            'fs-virtualization',
            'FAIL',
            prefix
            + 'override_ack=does not apply. '
            + verdict.detail
            + ' This is a retained backup copy; restore or adopt it explicitly '
            'instead of serving from it.',
        )

    if verdict.status == 'indeterminate':
        return DoctorFinding(
            'fs-virtualization',
            'FAIL',
            prefix
            + 'override_ack=does not apply. Could not verify filesystem safety: '
            + verdict.detail
            + ' Move it with `daecore store relocate --to <local path>`.',
        )

    if verdict.status == 'unsafe' and not verdict.overridable:
        return DoctorFinding(
            'fs-virtualization',
            'FAIL',
            prefix
            + 'override_ack=does not apply. '
            + verdict.detail
            + ' Move it with `daecore store relocate --to <local path>`.',
        )

    if verdict.status == 'unsafe' and acknowledgement is not None:
        kind = str(acknowledgement.get('kind') or 'unknown')
        path = str(acknowledgement.get('path') or 'unknown path')
        action_hint = str(
            acknowledgement.get('action_hint')
            or 'Move DAECORE_HOME to a local-only path.'
        )
        return DoctorFinding(
            'fs-virtualization',
            'WARN',
            prefix
            + 'override_ack=applies and is present. '
            'fs_virtualization_acknowledged: install was forced under '
            f'{kind} at {path}. {action_hint}',
        )

    if verdict.status == 'unsafe':
        return DoctorFinding(
            'fs-virtualization',
            'FAIL',
            prefix
            + 'override_ack=available but not present. '
            + verdict.detail
            + ' Re-run install after moving DAECORE_HOME, '
            'or pass --force-virtualized-fs to acknowledge data-integrity risk. '
            'Move DAECORE_HOME to a local-only path.',
        )

    if acknowledgement is not None:
        kind = str(acknowledgement.get('kind') or 'unknown')
        path = str(acknowledgement.get('path') or 'unknown path')
        return DoctorFinding(
            'fs-virtualization',
            'WARN',
            prefix
            + 'override_ack=present but not applicable to the current safe path. '
            f'fs_virtualization_acknowledged remains recorded for {kind} at {path}.',
        )

    # Healthy row reads as a verdict, not a probe dump; the rule/path
    # evidence stays available under --verbose and in --json.
    return DoctorFinding(
        'fs-virtualization',
        'OK',
        'memory store is on a safe local filesystem',
        detail=prefix + 'override_ack=not applicable. ' + verdict.detail,
    )
