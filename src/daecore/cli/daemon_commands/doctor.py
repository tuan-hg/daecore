"""The doctor command and its config/target resolution."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import term
from daecore.cli import exit_codes, machine

_DOCTOR_JSON_SCHEMA = 1


def _doctor_workspace_targets(args) -> list:
    """Resolve the workspace roots doctor's workspace-scoped checks run against.

    Doctor reports the daecore system's global status, so the targets come
    from the workspace registry — one labeled target per registered workspace
    — and never from the process cwd. An explicit ``--project-root`` narrows
    the run to that single root; an empty or unreadable registry falls back
    to the cwd (the pre-registry single-workspace posture), where labeling
    would be noise.
    """
    from daecore.doctor.checks import WorkspaceTarget

    explicit = getattr(args, 'project_root', None)
    if explicit:
        return [WorkspaceTarget(root=Path(explicit).resolve())]
    try:
        from daecore.workspace.registry import load_registry

        registry = load_registry()
    except Exception:  # noqa: BLE001 — the workspace-registry check surfaces this
        registry = None
    if registry is not None and registry.workspaces:
        # `workspace_id` is what `run_fix` routes on — the registry guarantees
        # those are unique. The label is a rendering convenience: two repos
        # named alike in different parents get their ids appended so a reader
        # can tell the rows apart, but nothing keys off that text (a workspace
        # is free to be named literally what another one's label renders as,
        # which is exactly why routing must not read it).
        names = [entry.display_name for entry in registry.workspaces]
        return [
            WorkspaceTarget(
                root=Path(entry.root_path).resolve(),
                label=(
                    entry.display_name
                    if names.count(entry.display_name) == 1
                    else f'{entry.display_name} ({entry.workspace_id})'
                ),
                workspace_id=entry.workspace_id,
            )
            for entry in registry.workspaces
        ]
    return [WorkspaceTarget(root=Path.cwd().resolve())]


def _doctor_global_config(args):
    """Load doctor's config from a CWD-INDEPENDENT global identity.

    An explicit ``--config`` names a file and always wins. An explicit
    ``--project-root`` pins the load to that root (the operator asked for that
    workspace's view). Otherwise the load is pinned to the daecore home — the
    invocation directory's ``daecore.toml`` must neither govern the
    install-wide report (its salience/source settings would silently apply to
    every workspace) nor abort it (a malformed foreign toml would fail a
    report that is supposed to be global). Per-workspace checks resolve each
    registered root's own config separately inside ``run_all_checks``.
    """
    from daecore.config import load_config
    from daecore.paths import home
    explicit_config = getattr(args, 'config', None)
    if explicit_config:
        return load_config(explicit_config)
    explicit_root = getattr(args, 'project_root', None)
    return load_config(None, repo_root=explicit_root or home())


def _finding_row_label(finding) -> str:
    """Row label for a finding: the check name, suffixed with the workspace
    display name when the finding came from a per-workspace run."""
    if getattr(finding, 'workspace', None):
        return f'{finding.name} ({finding.workspace})'
    return finding.name


def cmd_doctor(args, *, config_override=None, connected: bool = False):
    """Run health checks on the install and every registered workspace.

    Exit code: 1 if any FAIL, 0 otherwise (WARN does not fail). Designed
    to be the first thing an AI agent runs after `daecore install` to validate
    the setup, and the first thing a human runs when retrieval feels off.
    Verdicts are global — workspace-scoped checks iterate the workspace
    registry, so running doctor from a foreign directory reports the same
    system status as running it from a registered workspace.
    """
    import daecore.cli.daemon_commands as _pkg
    from daecore.doctor.checks import (
        report as doctor_report,
    )
    from daecore.doctor.checks import (
        run_all_checks,
        run_fix,
        status_summary,
    )

    try:
        config = config_override if config_override is not None else _pkg._doctor_global_config(args)
    except Exception as e:
        if getattr(args, 'json', False):
            # A config that won't load is itself a valid, complete report — a
            # single-check FAIL, not a command-level internal error — so it
            # rides the SAME envelope + `ok: true` as any other doctor
            # verdict. Fields are unchanged; only schema_version/ok are added.
            machine.emit_success({
                'status': 'fail',
                'summary': {'ok': 0, 'warn': 0, 'fail': 1, 'skip': 0},
                'checks': [
                    {'name': 'config', 'status': 'FAIL', 'message': str(e)},
                ],
                'memory': None,
            }, schema_version=_DOCTOR_JSON_SCHEMA)
            return exit_codes.FAILED
        if not connected:
            term.header("daecore doctor", stream=sys.stdout)
        term.step('fail', 'config', detail=str(e), stream=sys.stdout)
        if not connected:
            term.summary(
                'could not load daecore.toml — fix the config error before re-running',
                ok=False,
                stream=sys.stdout,
            )
        return exit_codes.FAILED

    targets = _doctor_workspace_targets(args)
    # One live phase line while the slow probes (daemon socket/HTTP, codex
    # subprocess, encrypted-store integrity) run — but only on the human
    # paths. --json keeps stdout a clean machine payload, so it runs the
    # batch silently. term auto-degrades on captured/non-TTY streams, so a
    # piped human run still emits bounded, escape-free progress lines.
    emit_progress = not bool(getattr(args, 'json', False))
    show_all = bool(getattr(args, 'all', False))
    # The flat human screen is decidable before the checks run (json/fix are
    # flags; the Archon surface keys on meta.enc) — render its header FIRST so
    # the live probe line runs beneath it and the verb keeps one shape:
    # header, then probes, then findings, then the tally.
    _home_pre = _resolve_doctor_home(config)
    _flat_human = not (
        bool(getattr(args, 'json', False))
        or bool(getattr(args, 'fix', False))
        or bool(getattr(args, 'three_state', False))
        or (_home_pre is not None and (_home_pre / 'meta.enc').exists())
    )
    if _flat_human and not connected:
        term.header('daecore doctor', 'full checklist' if show_all else None,
                    stream=sys.stdout)
    import time as _time
    doctor_t0 = _time.monotonic()
    as_json = bool(getattr(args, 'json', False))
    def _run_checks():
        checks, memory_stats = run_all_checks(
            config, targets, progress=emit_progress,
        )
        return checks, memory_stats, status_summary(checks)

    checks_ok, checked = machine.guard_json_call(
        _run_checks,
        enabled=as_json,
        schema_version=_DOCTOR_JSON_SCHEMA,
    )
    if not checks_ok:
        return exit_codes.FAILED
    assert checked is not None
    checks, memory_stats, summary = checked

    fails = summary['fail']
    warns = summary['warn']
    # ACTIVATION is loud: an applicable-but-inactive/degraded feature must make
    # cmd_doctor exit non-zero (so `install`'s final doctor step and any agent
    # running `daecore doctor --json` fail loudly rather than reading green).
    activations = summary.get('activation', 0)

    if as_json and getattr(args, 'fix', False):
        machine.emit_error(
            '--fix cannot be combined with --json; a fix mutates state while --json '
            'emits a read-only report. Run `daecore doctor --fix` without --json.',
            schema_version=_DOCTOR_JSON_SCHEMA,
        )
        return exit_codes.USAGE

    if getattr(args, 'fix', False):
        with term.lifecycle('daecore doctor --fix', stream=sys.stdout) as flow:
            rc = run_fix(
                checks=checks,
                memory_stats=memory_stats,
                config=config,
                targets=targets,
                yes=bool(getattr(args, 'yes', False)),
                dry_run=bool(getattr(args, 'dry_run', False)),
                flow=flow,
            )
            if not flow.finished:
                flow.finish(
                    'complete' if rc == 0 else 'failed',
                    detail='doctor remediation exited without a final verdict',
                )
            return rc

    if as_json:
        # Domain health (FAIL/ACTIVATION -> exit 1) is orthogonal to envelope
        # validity: the report below is complete and well-formed, so `ok`
        # stays true even when checks failed — only a build/serialize error
        # (caught here) makes `ok` false.
        report_ok, payload = machine.guard_json_call(
            lambda: doctor_report(checks, memory_stats),
            enabled=True,
            schema_version=_DOCTOR_JSON_SCHEMA,
        )
        if not report_ok:
            return exit_codes.FAILED
        assert payload is not None
        machine.emit_success(payload, schema_version=_DOCTOR_JSON_SCHEMA)
        return exit_codes.FAILED if (fails or activations) else exit_codes.OK

    # Three-state rendering activates when --three-state OR when
    # meta.enc exists (Archon is operational). Falls back to the flat
    # output for legacy/pre-Archon homes so the operator-facing shape
    # stays consistent with what install-time scripts expect.
    three_state_requested = bool(getattr(args, 'three_state', False))
    home_path = _resolve_doctor_home(config)
    archon_active = home_path is not None and (home_path / 'meta.enc').exists()
    if three_state_requested or archon_active:
        from daecore.doctor.three_state import (
            HANDOFF_TEMPLATES_FILENAME,
            _render_handoff,
            load_templates,
            partition_findings,
        )
        templates = None
        if home_path is not None:
            templates_path = home_path / HANDOFF_TEMPLATES_FILENAME
            if templates_path.exists():
                try:
                    templates = load_templates(templates_path)
                except Exception:
                    templates = None
        # Fall back to package-data templates when the operator hasn't
        # placed a customized copy under ~/.daecore/.
        if templates is None:
            try:
                from pathlib import Path as _PPath
                pkg_templates = (
                    _PPath(__file__).resolve().parent.parent
                    / 'setup' / 'templates' / HANDOFF_TEMPLATES_FILENAME
                )
                if pkg_templates.exists():
                    templates = load_templates(pkg_templates)
            except Exception:
                templates = None
        view = partition_findings(checks)
        if not connected:
            term.header('daecore doctor', 'specialist checks', stream=sys.stdout)

        def _band(label, findings, *, action=None):
            if not findings:
                return
            term.step(
                'warn' if all(f.status != 'FAIL' for f in findings) else 'fail',
                label,
                detail=f'{len(findings)} finding(s)',
                stream=sys.stdout,
            )
            term.report(
                [
                    (
                        'fail' if f.status in {'FAIL', 'ACTIVATION'} else 'warn',
                        _finding_row_label(f),
                        f.message,
                    )
                    for f in findings
                ],
                stream=sys.stdout,
            )
            if action:
                term.fix_hint(action, stream=sys.stdout)

        _band(
            'ACTIVATION — applicable feature inactive',
            view.activation,
        )
        _band(
            'BREACH SIGNAL — immediate operator action',
            view.breach_signals,
            action=(
                'daecore archon acknowledge --acknowledge-breach '
                '--reason "<reviewed reason>"'
            ),
        )
        _band('INTERNAL — Archon handling', view.internal_handling)
        _band(
            'ESCALATION — upstream patch required',
            view.upstream_patch_required,
            action='daecore update',
        )
        _band(
            'ESCALATION — operator hardware action',
            view.operator_hardware_action,
        )
        for finding in view.operator_hardware_action:
            handoff = _render_handoff(finding, templates=templates)
            if handoff:
                term.step(
                    'info', f'{_finding_row_label(finding)} AI handoff',
                    detail=handoff,
                    stream=sys.stdout,
                )
        term.step(
            'ok', 'HEALTHY checks',
            detail=f'{view.healthy_count} passed silently',
            stream=sys.stdout,
        )
        # ACTIVATION (applicable-but-inactive) joins breach/upstream/operator as
        # an exit-1 condition so an unwired layer fails the run. (DRIFT and other
        # advisory WARN-class findings route to internal_handling and stay 0.)
        failed = bool(
            view.activation
            or view.breach_signals
            or view.upstream_patch_required
            or view.operator_hardware_action
        )
        rc = exit_codes.FAILED if failed else exit_codes.OK
        elapsed = term._fmt_secs(_time.monotonic() - doctor_t0)
        if failed:
            term.step(
                'info', 'next action',
                detail='complete the surfaced handoff before rerunning checks',
                persistent=True,
                stream=sys.stdout,
            )
            term.fix_hint(
                'daecore doctor',
                stream=sys.stdout,
            )
        if connected:
            term.step(
                'fail' if failed else 'ok',
                'doctor',
                detail=(
                    'action required; follow the handoff above'
                    if failed
                    else 'specialist checks complete'
                ),
                elapsed=elapsed,
                stream=sys.stdout,
            )
        else:
            term.summary(
                'doctor found action-required findings'
                if failed
                else 'doctor checks complete',
                elapsed=elapsed,
                ok=not failed,
                stream=sys.stdout,
            )
        return rc

    # WARN maps to the dedicated 'warn' term status (amber ▲) — a caution that
    # reads distinctly from INFO (cyan ·) and the muted SKIP (‒). OK -> 'ok',
    # FAIL -> 'fail', SKIP -> 'skip', ACTIVATION -> 'fail' (loud: applicable-but-inactive).
    _step_status = {'OK': 'ok', 'FAIL': 'fail', 'SKIP': 'skip', 'WARN': 'warn', 'ACTIVATION': 'fail'}
    passed = summary['ok']
    # SKIP is not applicable and INFO is an out-of-band notice, so neither
    # belongs in the pass ratio. The denominator therefore always reconciles
    # as OK + WARN + FAIL/ACTIVATION.
    total = sum(1 for c in checks if c.status not in ('SKIP', 'INFO'))
    problems = fails + activations
    # Everything the operator might act on. SKIP is not-applicable and OK is
    # silent in the default view — their counts fold into the tally line rather
    # than stacking a row apiece.
    surfaced = [c for c in checks if c.status not in ('OK', 'SKIP')]
    elapsed = term._fmt_secs(_time.monotonic() - doctor_t0)

    verbose = bool(getattr(args, 'verbose', False))
    if show_all:
        # Every row keeps its status glyph — in a checklist the per-row state
        # IS the data.
        term.report(
            [
                (
                    _step_status.get(finding.status, 'info'),
                    _finding_row_label(finding),
                    finding.message,
                )
                for finding in checks
            ],
            stream=sys.stdout,
        )
        if verbose:
            for finding in checks:
                if finding.detail:
                    term.step(
                        'info', f'{_finding_row_label(finding)} detail',
                        detail=finding.detail,
                        stream=sys.stdout,
                    )
    else:
        # Problems-first: only the findings that need attention, each with its
        # own message (which carries any per-finding remediation). A clean run
        # renders nothing here — just the verdict below. Long enumerations are
        # summarized in the message; --verbose expands the full list beneath
        # its finding.
        for finding in surfaced:
            term.step(
                _step_status.get(finding.status, 'info'),
                _finding_row_label(finding),
                detail=finding.message,
                stream=sys.stdout,
            )
            if verbose and finding.detail:
                term.step(
                    'info', f'{_finding_row_label(finding)} detail',
                    detail=finding.detail,
                    stream=sys.stdout,
                )

    if not surfaced:
        # Truly clean — the one bold verdict, carrying the passed count.
        if connected:
            term.step(
                'ok', 'doctor', detail=f'all {passed} checks passed ({elapsed})',
                stream=sys.stdout,
            )
        else:
            term.summary(f'all {passed} checks passed', elapsed=elapsed, stream=sys.stdout)
        return exit_codes.OK

    # Problems and/or advisories surfaced.  Put every pointer before the
    # terminal verdict so the verdict remains the command's final line.
    if problems or warns:
        term.fix_hint('daecore doctor --fix', stream=sys.stdout)
    if not verbose and any(
        f.detail for f in (checks if show_all else surfaced)
    ):
        term.step(
            'info', 'full lists', detail='daecore doctor --verbose',
            stream=sys.stdout,
        )
    if not show_all:
        term.step(
            'info', 'every check', detail='daecore doctor --all',
            stream=sys.stdout,
        )
    tally = _doctor_tally_text(passed, total, warns, problems)
    if connected:
        term.step(
            'fail' if problems else 'ok',
            'doctor',
            detail=tally,
            elapsed=elapsed,
            stream=sys.stdout,
        )
    else:
        term.summary(
            tally,
            elapsed=elapsed,
            ok=not problems,
            stream=sys.stdout,
        )
    return exit_codes.FAILED if problems else exit_codes.OK


def _resolve_doctor_home(config) -> Path | None:
    """Resolve the Daecore home directory from the loaded config."""
    memory_root = getattr(config, 'memory_root', None)
    if memory_root is not None:
        return Path(memory_root).parent
    try:
        from daecore.paths import home as _home
        return _home()
    except Exception:
        return None


def _doctor_tally_text(passed: int, total: int, warns: int, problems: int) -> str:
    """Return the concise doctor verdict shared by flat and connected views."""
    sep = ' · '
    parts = [f'{passed} of {total} checks passed']
    if warns:
        parts.append(f'{warns} warning' if warns == 1 else f'{warns} warnings')
    if problems:
        parts.append(f'{problems} issue' if problems == 1 else f'{problems} issues')
    return sep.join(parts)
