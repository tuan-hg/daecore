"""The doctor command and its config/target resolution."""
from __future__ import annotations

import sys
from pathlib import Path

from daecore import term
from daecore.cli import exit_codes, machine

_DOCTOR_JSON_SCHEMA = 2

_HUMAN_FINDING_LABELS = {
    'bi_temporal_skew_detected': 'restored timestamps',
    'build-residency': 'build memory residency',
    'corpus-classifier-stamps': 'corpus facet stamps',
    'daecore-on-path': 'CLI on PATH',
    'discovery-cascade-notice': 'source discovery',
    'embed-geometry': 'embedding geometry',
    'event-log-errors': 'recent errors',
    'fs-virtualization': 'store filesystem',
    'generation-artifacts': 'old index artifacts',
    'gpu': 'GPU acceleration',
    'host-runtime': 'host sessions',
    'host-templates': 'host templates',
    'ingest-perf': 'indexing speed',
    'live-reindex-watcher': 'automatic source updates',
    'mcp-traffic': 'MCP traffic',
    'page-checksum-mismatch': 'store integrity',
    'pending-migrations': 'data migrations',
    'plaintext-at-rest': 'encryption at rest',
    'projection-outbox-lag': 'memory indexing backlog',
    'reconciler-readback': 'background integrity checks',
    'runtime-current': 'runtime pointer',
    'runtime-install': 'runtime installation',
    'salience-fire-unverified': 'salience trust floor',
    'scanner-flagged': 'quarantined memory',
    'seed-drift': 'pipx seed',
    'source-quality': 'source ingestion',
    'sqlite-vec': 'vector extension',
    'store-schema': 'encrypted store schema',
    'uninstall-recovery': 'uninstall journal',
}

# Section grouping for the human render: 30+ flat rows read as a dump, so
# findings render under area headers in this fixed order. Every SignalName
# must appear in exactly one section — pinned by the doctor render contract
# test — and an unmapped (future/synthetic) name falls into the final
# catch-all instead of vanishing.
_SECTION_FALLBACK = 'Other'
_DOCTOR_SECTIONS: dict[str, tuple[str, ...]] = {
    'Environment & runtime': (
        'python', 'runtime-install', 'runtime-current', 'sqlite-vec',
        'daecore-on-path', 'environment', 'config',
        'fs-virtualization', 'uninstall-recovery',
    ),
    'Models & acceleration': (
        'embedder', 'reranker', 'classifier', 'admission-prototypes', 'gpu',
    ),
    'Index & retrieval': (
        'index', 'index-generation', 'generation-artifacts', 'schema',
        'ingestion-report', 'embed-geometry', 'source-quality',
        'source-globs', 'discovery-cascade-notice', 'ingest-perf',
        'seed-drift', 'pending-migrations',
        'corpus-classifier-stamps', 'workspace-registry',
    ),
    'Daemon & live updates': (
        'maintenance-fence', 'live-reindex-watcher',
        'daemon', 'build-residency',
        'mcp-traffic', 'projection-outbox-lag',
        'reconciler-readback',
    ),
    'Memory & governance': (
        'memory-store', 'bi_temporal_skew_detected',
        'salience-fire-unverified', 'salience-relay', 'scanner-flagged',
        'event-log-errors',
    ),
    'Security & encryption': (
        'keystore', 'store-schema', 'page-checksum-mismatch',
        'plaintext-at-rest',
    ),
    'Hosts & setup': (
        'host-templates', 'host-runtime',
    ),
}
_SECTION_BY_NAME = {
    name: section
    for section, names in _DOCTOR_SECTIONS.items()
    for name in names
}


def _doctor_section_for(name: str) -> str:
    return _SECTION_BY_NAME.get(str(name), _SECTION_FALLBACK)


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
        # Disabled workspaces get no target: workspace-rooted checks and
        # repairs must not run against a root the operator turned off (the
        # workspace-registry check still lists them).
        enabled = registry.enabled_workspaces()
        names = [entry.display_name for entry in enabled]
        targets = [
            WorkspaceTarget(
                root=Path(entry.root_path).resolve(),
                label=(
                    entry.display_name
                    if names.count(entry.display_name) == 1
                    else f'{entry.display_name} ({entry.workspace_id})'
                ),
                workspace_id=entry.workspace_id,
            )
            for entry in enabled
        ]
        if targets:
            return targets
        # Every registered workspace is disabled: return NO workspace targets
        # rather than falling through to the cwd — that fallback exists for
        # the unregistered-install case, and reusing it here would run
        # workspace-rooted checks and --fix repairs against whatever
        # directory the operator happens to be standing in.
        return []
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
    name = str(finding.name)
    label = _HUMAN_FINDING_LABELS.get(
        name,
        name.replace('_', ' ').replace('-', ' '),
    )
    if getattr(finding, 'workspace', None):
        return f'{label} ({finding.workspace})'
    return label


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

    # Refused FIRST, before config load and before the check battery. The flag
    # pair is invalid whatever the checks would find, and the battery runs the
    # slow probes (daemon socket/HTTP, codex subprocess, encrypted-store
    # integrity) — making an operator wait through a full diagnosis to be told
    # they typed two flags that cannot combine.
    if getattr(args, 'json', False) and getattr(args, 'fix', False):
        machine.emit_error(
            '--fix cannot be combined with --json; a fix mutates state while --json '
            'emits a read-only report. Run `daecore doctor --fix` without --json.',
            schema_version=_DOCTOR_JSON_SCHEMA,
        )
        return exit_codes.USAGE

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
                'summary': {
                    'ok': 0,
                    'warn': 0,
                    'fail': 1,
                    'skip': 0,
                    'info': 0,
                    'activation': 0,
                },
                'checks': [
                    {'name': 'config', 'status': 'FAIL', 'message': str(e)},
                ],
                'memory': None,
            }, schema_version=_DOCTOR_JSON_SCHEMA)
            return exit_codes.FAILED
        if not connected:
            term.header("Health check", stream=sys.stdout)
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
    as_json = bool(getattr(args, 'json', False))
    emit_progress = not as_json
    show_all = bool(getattr(args, 'all', False))
    # Render the one public human shape before slow probes begin: header,
    # probes, findings, then verdict. Internal subsystem state must not switch
    # Doctor to a different vocabulary or layout behind the user's back.
    _home_pre = _resolve_doctor_home(config)
    if not as_json and not bool(getattr(args, 'fix', False)) and not connected:
        # The header carries context instead of merely echoing the typed
        # command: which home this diagnosis covers, and the checklist scope.
        _home_label = str(_home_pre) if _home_pre is not None else None
        term.header(
            'Health check',
            'full checklist' if show_all else _home_label,
            stream=sys.stdout,
        )
    import time as _time
    doctor_t0 = _time.monotonic()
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
    # ACTIVATION is loud: an applicable-but-inactive/degraded feature must make
    # cmd_doctor exit non-zero (so `install`'s final doctor step and any agent
    # running `daecore doctor --json` fail loudly rather than reading green).
    activations = summary.get('activation', 0)

    if getattr(args, 'fix', False):
        with term.lifecycle('Health repair', stream=sys.stdout) as flow:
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

    # WARN maps to the dedicated 'warn' term status (amber ▲) — a caution that
    # reads distinctly from INFO (cyan ·) and the muted SKIP (‒). OK -> 'ok',
    # FAIL -> 'fail', SKIP -> 'skip', ACTIVATION -> 'fail' (loud: applicable-but-inactive).
    _step_status = {
        'OK': 'ok',
        'FAIL': 'fail',
        'SKIP': 'skip',
        'WARN': 'warn',
        'INFO': 'info',
        'ACTIVATION': 'fail',
    }
    human_checks = checks if show_all else _compact_human_findings(checks)
    human_summary = summary if show_all else status_summary(human_checks)
    passed = summary['ok']
    # SKIP is not applicable and INFO is an out-of-band notice, so neither
    # belongs in the pass ratio. The denominator therefore always reconciles
    # as OK + WARN + FAIL/ACTIVATION.
    total = sum(1 for c in human_checks if c.status not in ('SKIP', 'INFO'))
    problems = fails + activations
    human_problems = human_summary['fail'] + human_summary.get('activation', 0)
    warns = human_summary['warn']
    # Everything the operator might act on. SKIP is not-applicable and OK is
    # silent in the default view — their counts fold into the tally line rather
    # than stacking a row apiece.
    severity_order = {'ACTIVATION': 0, 'FAIL': 1, 'WARN': 2, 'INFO': 3}
    surfaced = sorted(
        (c for c in human_checks if c.status not in ('OK', 'SKIP')),
        key=lambda finding: severity_order.get(finding.status, 4),
    )
    elapsed = term._fmt_secs(_time.monotonic() - doctor_t0)

    verbose = bool(getattr(args, 'verbose', False))

    def _render_grouped(findings) -> None:
        """Checklist rows under fixed-order area headers.

        Every row keeps its status glyph — in a checklist the per-row state
        IS the data — and the section headers plus deeper indent turn a flat
        dump into a scannable map. Sections with no visible rows render
        nothing.
        """
        grouped: dict[str, list] = {}
        for finding in findings:
            grouped.setdefault(_doctor_section_for(finding.name), []).append(
                finding
            )
        order = [*_DOCTOR_SECTIONS, _SECTION_FALLBACK]
        for section in order:
            members = grouped.get(section)
            if not members:
                continue
            term.section(section, stream=sys.stdout)
            term.report(
                [
                    (
                        _step_status.get(finding.status, 'info'),
                        _finding_row_label(finding),
                        finding.message,
                    )
                    for finding in members
                ],
                stream=sys.stdout,
                indent=4,
            )
            if verbose:
                for finding in members:
                    if finding.detail:
                        term.step(
                            'info', f'{_finding_row_label(finding)} detail',
                            detail=finding.detail,
                            stream=sys.stdout,
                        )

    if show_all:
        _render_grouped(human_checks)
    else:
        # Problems-first: only the findings that need attention, each with its
        # own message (which carries any per-finding remediation). A clean run
        # renders nothing here — just the verdict below. Long enumerations are
        # summarized in the message; --verbose expands the full list beneath
        # its finding.
        _render_grouped(surfaced)

    if not surfaced:
        # Truly clean — the one bold verdict. A skipped probe is neither a
        # pass nor a defect, so name it instead of claiming every check ran.
        skipped = summary['skip']
        if skipped:
            passed_word = 'check' if passed == 1 else 'checks'
            skipped_word = 'check' if skipped == 1 else 'checks'
            clean_verdict = (
                f'{passed} {passed_word} passed · '
                f'{skipped} {skipped_word} skipped'
            )
        else:
            clean_verdict = f'all {passed} checks passed'
        if connected:
            term.step(
                'ok', 'doctor', detail=f'{clean_verdict} ({elapsed})',
                stream=sys.stdout,
            )
        else:
            term.summary(clean_verdict, elapsed=elapsed, stream=sys.stdout)
        return exit_codes.OK

    # Problems and/or advisories surfaced.  Put every pointer before the
    # terminal verdict so the verdict remains the command's final line.
    has_owned_fix = _doctor_has_owned_fix(surfaced)
    if has_owned_fix:
        term.fix_hint('daecore doctor --fix', stream=sys.stdout)
    if not verbose and any(
        f.detail for f in (human_checks if show_all else surfaced)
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
    tally = _doctor_tally_text(passed, total, warns, human_problems)
    if connected:
        if problems:
            term.step(
                'info',
                'next action',
                detail=(
                    'run daecore doctor --fix, then rerun daecore doctor'
                    if has_owned_fix
                    else 'resolve the actions named above, then rerun daecore doctor'
                ),
                persistent=True,
                stream=sys.stdout,
            )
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


def _compact_human_findings(checks):
    """Remove redundant advisory rows from Doctor's default human view.

    Machine output and ``--all`` retain every check. When the schema check
    already names the mandatory index rebuild, a schema-only migration-plan
    advisory repeats the same action and inflates the warning tally without
    adding a decision.
    """
    schema_actionable = any(
        finding.name == 'schema'
        and finding.status in {'WARN', 'FAIL', 'ACTIVATION'}
        for finding in checks
    )
    compacted = []
    for finding in checks:
        if finding.name == 'pending-migrations' and schema_actionable:
            payload = finding.payload if isinstance(finding.payload, dict) else {}
            if set(payload.get('rules') or ()) == {'schema'}:
                continue
        compacted.append(finding)
    return compacted


def _doctor_has_owned_fix(findings) -> bool:
    """Whether ``doctor --fix`` can act on at least one surfaced finding."""
    from daecore.doctor.remediation import SafetyTier, classify

    return any(
        finding.status not in {'OK', 'SKIP', 'INFO'}
        and classify(finding.name).tier is not SafetyTier.UNFIXABLE
        for finding in findings
    )
