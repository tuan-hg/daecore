"""The status and version surfaces."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import term
from daecore.cli import data, exit_codes, machine


def cmd_version(args):
    """Print the active daecore version.

    The version string alone. Update and rollback events remain ordinary
    diagnostic records in the daemon event log; they are not a product
    surface, and runtime pointers plus transition journals — never event
    scans — are the recovery authorities.
    """
    import daecore.cli.daemon_commands as _pkg

    version = _pkg._daecore_version()
    data.emit(f'daecore {version}', flush=True)
    return exit_codes.OK


_STATUS_JSON_SCHEMA = 4


def _read_served_generation() -> tuple[int | None, float | None]:
    """The served index generation and when its pointer was installed.

    Reads the generation pointer directly rather than the daemon's ``/health``
    snapshot: the generation is a property of the INDEX, not of the daemon, so
    it must still answer after a `daecore refresh` with no daemon running —
    which is precisely when an operator checks whether the rebuild landed.

    The index location takes the installation default. A ``[index] path``
    relocation declared in the configuration authority is not resolved
    here: ``status`` loads no config, and reporting nothing is the correct
    degrade — the daemon's ``/health`` reflects the real configured
    location for that case.

    Tolerant: the pointer read RAISES in the fail-closed state (generations
    activated, pointer unusable), and `status` must report rather than crash.
    """
    from daecore.storage.index_generations import (
        observed_index_base,
        served_generation_state,
    )

    return served_generation_state(observed_index_base())


def _fmt_generation(number: int, last_flip: float | None) -> str:
    """``7 (flipped 2h 15m ago)`` — the served generation and its flip age."""
    import time

    from daecore.daemon.status import _fmt_duration

    if not last_flip:
        return str(number)
    age = time.time() - float(last_flip)
    if age < 0:
        return str(number)
    return f'{number} (flipped {_fmt_duration(age)} ago)'


def cmd_status(args):
    """Report per-scope enabled/disabled state + memory-store presence.

    Read-only.  `--live` switches to an htop-style refresh-every-1s view
    of the daemon's operational surface sourced from `/health` plus
    on-disk fallback artifacts.  Plain `daecore status` keeps the
    lifecycle disabled/enabled view; `--json` emits the same shape
    machine-readably.
    """
    if getattr(args, 'live', False):
        if getattr(args, 'json', False):
            machine.emit_error(
                '--live cannot be combined with --json; --live is an interactive '
                'refreshing view, --json emits a single machine snapshot. Use plain '
                '`daecore status --json`.',
                schema_version=_STATUS_JSON_SCHEMA,
            )
            return exit_codes.USAGE
        from daecore.daemon.status import run_live
        refresh_sec = float(getattr(args, 'refresh', 1.0) or 1.0)
        return run_live(refresh_sec=refresh_sec)

    as_json = bool(getattr(args, 'json', False))
    def _gather_status():
        from daecore.sentinel.lifecycle import status as lifecycle_status

        # The project scope exists only for a REGISTERED workspace containing
        # the target path. Synthesizing it from a bare cwd invented a phantom
        # scope in every unregistered directory — worst from the user's home,
        # where `<cwd>/.daecore/disabled` IS the user sentinel, so an
        # installation-wide disable also read as "this workspace is
        # individually disabled".
        requested_root = Path(
            getattr(args, 'project_root', None) or Path.cwd()
        ).resolve()
        registry_error = None
        try:
            from daecore.workspace.registry import load_registry_cached
            workspace = load_registry_cached().workspace_for_path(requested_root)
        except (OSError, ValueError) as exc:
            workspace = None
            registry_error = f'workspace registry unreadable: {exc}'
        project_root = (
            Path(workspace.root_path).resolve() if workspace is not None else None
        )
        report = lifecycle_status(project_root=project_root)
        if registry_error is not None:
            report.notes.append(registry_error)

        # --- Daemon visibility panel ---
        from daecore.daemon.status import build_snapshot as _build_snap
        _snap = _build_snap()
        _daemon_alive = bool(_snap.get('alive'))
        _d_host = _snap.get('host') or '127.0.0.1'
        _d_port = _snap.get('port') or 7424
        _d_accel = _snap.get('accelerator') or {}
        _d_accel_label = _d_accel.get('label') or 'CPU'
        _d_execution_profile = _snap.get('execution_profile')
        _d_models_warm = _snap.get('models_warm')
        _d_models_str = (
            'ready'
            if _d_models_warm
            else ('cold' if _d_models_warm is not None else '-')
        )
        _d_attachments = _snap.get('attachments')
        _d_readiness = _snap.get('readiness')
        _d_locked = _snap.get('locked') or {}
        _d_live_updates = _snap.get('live_updates')
        from daecore.daemon.sync_policy import SyncPolicyError, read_sync_policy

        try:
            _sync_policy_record = read_sync_policy()
            _sync_policy = {
                'automatic': _sync_policy_record.automatic,
                'source': _sync_policy_record.source,
                'error': None,
            }
        except SyncPolicyError as exc:
            _sync_policy = {
                'automatic': False,
                'source': 'unreadable',
                'error': str(exc),
            }
            report.notes.append(str(exc))
        _maintenance = _snap.get('maintenance')
        if not _maintenance:
            from daecore.daemon.maintenance.status import read_maintenance_status

            _maintenance = read_maintenance_status().as_dict()
        # Residency observability: per-model warmth from /health, plus the durable
        # daemon skip marker (a deferred background rebuild). The marker is
        # home-scoped and independent of daemon liveness, read through the shared
        # tolerant reader as the consuming seam.
        _d_model_residency = _snap.get('model_residency')
        from daecore.operations import resource_posture as _resource_posture
        _residency_skip = _resource_posture.read_daemon_residency_skip(None)
        # Served index generation. Read from the pointer on disk, NOT from the
        # daemon snapshot: the generation is a property of the index, so it
        # must still report after a refresh with no daemon running — the same
        # shape as the durable residency-skip marker above.
        _generation, _last_flip = _read_served_generation()
        # Bounded model serving posture from on-disk evidence: sentinel,
        # persisted verification stamp, and staging lock only — no artifact
        # hashing, no session load, no daemon start. Doctor owns the exact
        # per-role evidence and the repair instruction.
        try:
            from daecore.inference.model.status import serving_summary

            _models = serving_summary()
        except Exception:  # noqa: BLE001 — status must report, not crash
            _models = None
        return (
            report,
            project_root,
            _daemon_alive,
            _d_host,
            _d_port,
            _d_accel_label,
            _d_execution_profile,
            _d_models_warm,
            _d_models_str,
            _d_attachments,
            _d_readiness,
            _d_locked,
            _d_live_updates,
            _sync_policy,
            _maintenance,
            _d_model_residency,
            _residency_skip,
            _generation,
            _last_flip,
            _models,
        )

    gathered_ok, gathered = machine.guard_json_call(
        _gather_status,
        enabled=as_json,
        schema_version=_STATUS_JSON_SCHEMA,
    )
    if not gathered_ok:
        return exit_codes.FAILED
    assert gathered is not None
    (
        report,
        project_root,
        _daemon_alive,
        _d_host,
        _d_port,
        _d_accel_label,
        _d_execution_profile,
        _d_models_warm,
        _d_models_str,
        _d_attachments,
        _d_readiness,
        _d_locked,
        _d_live_updates,
        _sync_policy,
        _maintenance,
        _d_model_residency,
        _residency_skip,
        _generation,
        _last_flip,
        _models,
    ) = gathered

    # Compact residency-skip JSON: only the neutral note + timestamp cross the
    # machine surface — never the decision's raw vram/ram telemetry.
    _residency_skip_json = (
        {
            'recorded_at': _residency_skip.get('recorded_at'),
            'note': _residency_skip.get('note'),
        }
        if isinstance(_residency_skip, dict)
        else None
    )

    if as_json:
        payload = {
            'daemon': {
                'alive': _daemon_alive,
                'host': _d_host if _daemon_alive else None,
                'port': _d_port if _daemon_alive else None,
                'accelerator': _d_accel_label if _daemon_alive else None,
                'models_warm': _d_models_warm if _daemon_alive else None,
                # Demand-lifetime facts: content-free lease counts, in-flight
                # requests, keep_running, and grace state — never lease tokens
                # or client identities.
                'attachments': _d_attachments if _daemon_alive else None,
                'locked': _d_locked if _daemon_alive else None,
            },
            # Residency observability. Top-level (not under `daemon`) so the
            # exact-dict `daemon` contract stays intact; additive, so the
            # envelope schema_version is unchanged. model_residency reflects the
            # live daemon; skip is a durable marker independent of liveness.
            'residency': {
                'model_residency': _d_model_residency if _daemon_alive else None,
                'skip': _residency_skip_json,
            },
            # Served index generation. Top-level for the same reason as
            # `residency`: the `daemon` object is pinned by exact-dict
            # equality, so an additive field must not land inside it. Both
            # members are None before anything is published and in the
            # fail-closed state where the pointer no longer resolves.
            'generation': {
                'number': _generation,
                'last_flip': _last_flip,
            },
            # Bounded model serving posture. Top-level for the same reason as
            # `residency`: the `daemon` object is pinned by exact-dict
            # equality, so an additive field must not land inside it. Null
            # only when the summary itself could not be produced.
            'models': (
                {
                    'posture': _models.posture,
                    'detail': _models.detail or None,
                    'roles': [
                        {'role': state.role, 'state': state.state}
                        for state in _models.roles
                    ],
                }
                if _models is not None
                else None
            ),
            # Persisted execution-profile authority, available whether or not
            # the daemon is running. The snapshot is bounded and content-free;
            # Doctor owns the deeper provider and artifact proof.
            'execution_profile': _d_execution_profile,
            # Readiness boundary. Top-level like `residency`: the `daemon`
            # object is pinned by exact-dict equality, so an additive field
            # must not land inside it. A terminal 'failed' phase here names
            # the failure_class and the exact repair command.
            'readiness': _d_readiness if _daemon_alive else None,
            'live_updates': _d_live_updates if _daemon_alive else None,
            'sync': _sync_policy,
            'maintenance': _maintenance,
            'user': {
                'disabled': report.user_disabled,
                'sentinel_path': str(report.user_sentinel),
                'sentinel_state': report.user_sentinel_state,
            },
            'project': {
                'disabled': report.project_disabled,
                'sentinel_path': str(report.project_sentinel) if report.project_sentinel else None,
                'sentinel_state': report.project_sentinel_state,
                # None when the target path is not inside a registered
                # workspace — there is no project scope to report there.
                'project_root': str(project_root) if project_root else None,
            },
            'daecore_home': str(report.daecore_home),
            'memory_store_present': report.memory_store_present,
            'notes': report.notes,
        }
        machine.emit_success(payload, schema_version=_STATUS_JSON_SCHEMA)
        return exit_codes.OK

    term.header('System status', str(report.daecore_home), stream=sys.stdout)

    if _daemon_alive:
        from daecore.daemon.status import (
            _fmt_attachments,
            _fmt_lifetime,
            _fmt_model_residency,
            _fmt_readiness,
        )
        term.panel('daemon', [
            ('state', 'running', ('green',)),
            ('bind', f'{_d_host}:{_d_port}'),
            ('accelerator', _d_accel_label),
            # ``models_warm`` is the compatibility name for the
            # embedder+searcher readiness predicate. Model-by-model residency
            # is rendered separately and includes the lazily loaded reranker.
            ('recall path', _d_models_str),
            ('readiness', _fmt_readiness(_d_readiness)),
            ('model residency', _fmt_model_residency(_d_model_residency)),
            ('attachments', _fmt_attachments(_d_attachments)),
            ('lifetime', _fmt_lifetime(_d_attachments)),
            (
                'store',
                'locked — run `daecore doctor`'
                if _d_locked.get('active') else 'available',
            ),
        ], stream=sys.stdout)
        if isinstance(_d_live_updates, dict):
            corpus = _d_live_updates.get('corpus') or {}
            native = _d_live_updates.get('native_memory') or {}

            def _coverage(block):
                watched = block.get('watch_count')
                requested = block.get('requested_watch_count')
                if isinstance(watched, int) and isinstance(requested, int):
                    return f'{watched}/{requested} roots'
                return '-'

            def _backlog(block):
                pending = int(block.get('queue_depth') or 0)
                dirty = int(block.get('dirty_scopes') or 0)
                blocked = int(block.get('blocked_scopes') or 0)
                parts = [f'{pending} pending']
                if dirty:
                    parts.append(f'{dirty} rescan')
                if blocked:
                    parts.append(f'{blocked} blocked')
                return ', '.join(parts)

            corpus_state = str(corpus.get('state') or 'unknown')
            paused_scopes = int(corpus.get('paused_scopes') or 0)
            if corpus_state == 'active' and paused_scopes:
                corpus_state = f'active ({paused_scopes} workspace(s) paused)'
            live_rows = [
                ('corpus', corpus_state),
                ('corpus coverage', _coverage(corpus)),
                ('corpus queue', _backlog(corpus)),
                ('native memory', str(native.get('state') or 'unknown')),
                ('native coverage', _coverage(native)),
                ('native queue', _backlog(native)),
            ]
            pauses = corpus.get('pauses')
            if not isinstance(pauses, list):
                pauses = []
            for entry in pauses[:3]:
                if not isinstance(entry, dict):
                    continue
                scope = str(entry.get('scope') or '?')
                action = str(entry.get('required_action') or 'daecore doctor')
                label = 'action' if scope == '*' else f'action ({scope})'
                live_rows.append((label, f'run `{action}`'))
            if len(pauses) > 3:
                live_rows.append(
                    ('paused', f'{len(pauses) - 3} more — `daecore doctor`'),
                )
            term.panel('live updates', live_rows, stream=sys.stdout)
    else:
        term.step('skip', 'daemon', detail='not running', stream=sys.stdout)

    term.step(
        'info' if _sync_policy['error'] is None else 'warn',
        'automatic sync',
        detail=(
            ('on' if _sync_policy['automatic'] else 'off')
            + f" ({_sync_policy['source']})"
        ),
        stream=sys.stdout,
    )

    if _maintenance.get('active'):
        maintenance_rows = [
            ('operation', _maintenance.get('operation') or 'unknown'),
            ('posture', _maintenance.get('posture') or 'not yet recorded'),
            (
                'daemon at entry',
                'running'
                if _maintenance.get('daemon_was_running') is True
                else (
                    'stopped'
                    if _maintenance.get('daemon_was_running') is False
                    else 'not yet recorded'
                ),
            ),
            ('phase', _maintenance.get('phase') or 'unknown'),
            ('integrity', _maintenance.get('integrity') or 'unknown'),
        ]
        if _maintenance.get('frozen_at'):
            maintenance_rows.append(('frozen at', _maintenance['frozen_at']))
        if _maintenance.get('detail'):
            maintenance_rows.append(('detail', _maintenance['detail']))
        term.panel('maintenance', maintenance_rows, stream=sys.stdout)

    # Durable residency-skip marker: a background rebuild the daemon deferred
    # because the host could not fit the models. Neutral one-liner — no path, no
    # telemetry — independent of daemon liveness.
    if isinstance(_residency_skip, dict):
        term.step(
            'info', 'background index rebuild deferred',
            detail='run `daecore refresh` to perform it',
            stream=sys.stdout,
        )

    # One aligned block; a deliberately disabled scope is an operator choice,
    # not a failure — it renders as plain state, with the re-enable action as
    # a single hint below. Sentinel paths stay in --json (diagnostic detail).
    def _scope_cell(state):
        # An unreadable sentinel must render as the fault it is: every gated
        # surface is failing closed on this exact probe, so 'enabled' here
        # would contradict the refusals that point at this command.
        if state == 'indeterminate':
            return 'unreadable — failing closed'
        return 'disabled' if state == 'disabled' else 'enabled'

    env_rows = [
        ('home', str(report.daecore_home)),
        ('memory store', 'present' if report.memory_store_present else 'absent'),
        ('user scope', _scope_cell(report.user_sentinel_state)),
    ]
    # Served generation belongs to the environment panel, not the daemon panel:
    # it is an on-disk property and must render whether or not a daemon is up.
    if _generation is not None:
        env_rows.append(('generation', _fmt_generation(_generation, _last_flip)))
    if _d_execution_profile is not None:
        from daecore.daemon.status import _fmt_execution_profile

        env_rows.append((
            'execution profile',
            _fmt_execution_profile(_d_execution_profile, markup=False),
        ))
    # Model serving posture is likewise on-disk evidence: ready, degraded, or
    # unavailable, with Doctor owning the exact per-role proof and repair.
    if _models is not None:
        models_cell = _models.posture
        if _models.detail:
            models_cell = f'{_models.posture} ({_models.detail})'
        env_rows.append(('models', models_cell))
    project_disabled = report.project_disabled and report.project_sentinel is not None
    if report.project_sentinel is not None:
        env_rows.append(
            ('project scope', _scope_cell(report.project_sentinel_state)),
        )
    term.panel('environment', env_rows, stream=sys.stdout)
    if _models is not None and _models.posture != 'ready':
        term.fix_hint('daecore doctor --verbose', stream=sys.stdout)
    disabled_scopes = [name for name, off in (
        ('user', report.user_disabled), ('project', project_disabled)) if off]
    if disabled_scopes:
        term.step('info', f"{' and '.join(disabled_scopes)} scope disabled",
                  detail='re-enable with `daecore enable`', stream=sys.stdout)

    for note in report.notes:
        term.step('info', note, stream=sys.stdout)
    term.summary('status ready', stream=sys.stdout)
    return exit_codes.OK


def _daecore_version():
    """Best-effort version string for pidfile diagnostics."""
    try:
        from daecore._version import __version__
        return __version__
    except ImportError:
        return 'unknown'
