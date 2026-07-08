"""Runtime, install-isolation, and environment doctor checks."""

from __future__ import annotations

from daecore.doctor.checks._common import DoctorFinding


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

    - ``OK`` when no pointer exists (auto-update not configured — normal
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
        return DoctorFinding('runtime-current', 'OK', 'no runtime pointer (auto-update not configured)')
    return DoctorFinding('runtime-current', 'OK', f'pointer → {h.current_target}')


def _check_sqlite_vec() -> DoctorFinding:
    try:
        import sqlite_vec  # noqa: F401
    except ImportError as e:
        return DoctorFinding('sqlite-vec', 'FAIL', f'import failed ({e}); reinstall daecore')
    return DoctorFinding('sqlite-vec', 'OK', 'importable')


def _check_unknown_env_vars() -> DoctorFinding:
    """Warn on ``DAECORE_*`` env vars not in the envconf registry.

    A typo (``DAECORE_RERANK_MOD=cross-encoder``) would otherwise be
    silently ignored. This check enumerates the registry and reports
    any ``DAECORE_*`` keys present in ``os.environ`` that the registry
    does not know about.

    Also surfaces deprecated-but-set entries — the user gets a single
    line per offending name with the deprecation date.
    """
    try:
        from daecore import envconf
    except ImportError:
        return DoctorFinding('env-vars', 'SKIP', 'envconf module not importable')

    unknown = envconf.unknown_env_vars()
    deprecated = envconf.deprecated_in_use()

    if not unknown and not deprecated:
        return DoctorFinding('env-vars', 'OK', 'all DAECORE_* env vars are registered')

    parts: list[str] = []
    if unknown:
        parts.append(f'unknown: {", ".join(unknown)}')
    if deprecated:
        parts.append(f'deprecated-in-use: {", ".join(deprecated)}')
    return DoctorFinding('env-vars', 'WARN', '; '.join(parts))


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
        from daecore.setup.install import _count_flagged_records, _count_unavailable_records
        remembered_flagged = _count_flagged_records()
        remembered_unavailable = _count_unavailable_records()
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
    return DoctorFinding(
        'scanner-flagged',
        'WARN',
        f'{quarantine_count} quarantine tombstone(s), '
        f'{remembered_flagged} flagged remembered record(s), '
        f'{remembered_unavailable} unscanned record(s). '
        'Review ~/.daecore/quarantine/ and run `daecore install --check-records`.',
    )
