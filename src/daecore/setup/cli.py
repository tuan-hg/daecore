"""`daecore setup` — wire Daecore into agent hosts.

Top-level entry: `main(argv)` is called from `daecore.cli` after the
`setup` subparser triggers. Splits cleanly so the CLI can be reused
from tests without going through argparse.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from .. import _version
from .config import load_setup_config
from .detection import detect_all, detect_project_scope_artefacts
from .execute import apply_plans
from .merge import MergeAction
from .plan import HostPlan, PlanItem, build_plan
from .plan_file import SAMPLE_PLAN_YAML, ParsedPlan, load_plan_file
from .render import build_render_params

HOST_NAMES = ('agents_md', 'claude', 'codex', 'cursor', 'copilot')


def _scrub_settings_json_orphan_blocks(
    project_root: Path, removed_files: list[Path],
) -> int:
    """Remove `_daecore_owned` hook blocks from workspace `.claude/settings.json`
    whose `hooks[].command` references a just-deleted file.

    Returns the number of blocks scrubbed. Idempotent: no-op when
    settings.json is absent, malformed, or contains no matching orphans.
    """
    settings_path = project_root / '.claude' / 'settings.json'
    if not settings_path.is_file():
        return 0
    try:
        data = json.loads(settings_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError):
        return 0
    hooks_section = data.get('hooks')
    if not isinstance(hooks_section, dict):
        return 0

    removed_names = {p.name for p in removed_files}
    scrubbed = 0
    for event_name, entries in list(hooks_section.items()):
        if not isinstance(entries, list):
            continue
        kept = []
        for entry in entries:
            if not isinstance(entry, dict) or '_daecore_owned' not in entry:
                kept.append(entry)
                continue
            commands = entry.get('hooks', [])
            references_removed = any(
                isinstance(cmd, dict)
                and any(name in str(cmd.get('command', '')) for name in removed_names)
                for cmd in commands
            )
            if references_removed:
                scrubbed += 1
            else:
                kept.append(entry)
        hooks_section[event_name] = kept

    if scrubbed > 0:
        tmp = settings_path.with_suffix(settings_path.suffix + '.daecore-migrate.tmp')
        tmp.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp, settings_path)
    return scrubbed


def _scrub_dispatcher_orphan_entries(
    project_root: Path, removed_files: list[Path],
) -> int:
    """Remove `['name', '../sub/<stem>']` lines from `.claude/hooks/chains/*.js`
    when `<stem>` is a just-deleted hook. Returns total lines removed.
    Line-based to avoid a JS parser dep; adjacent comments may be orphaned.
    """
    chains_dir = project_root / '.claude' / 'hooks' / 'chains'
    if not chains_dir.is_dir():
        return 0
    stems = {p.stem for p in removed_files}
    if not stems:
        return 0

    total_removed = 0
    for dispatcher in sorted(chains_dir.glob('*.js')):
        try:
            text = dispatcher.read_text(encoding='utf-8')
        except OSError:
            continue
        lines = text.splitlines(keepends=True)
        kept = []
        dropped = 0
        for line in lines:
            if any(f'/{stem}\'' in line or f'/{stem}"' in line for stem in stems):
                dropped += 1
                continue
            kept.append(line)
        if dropped > 0:
            tmp = dispatcher.with_suffix('.js.daecore-migrate.tmp')
            tmp.write_text(''.join(kept), encoding='utf-8')
            os.replace(tmp, dispatcher)
            total_removed += dropped
    return total_removed

ACTION_SYMBOL = {
    MergeAction.CREATE: 'CREATE',
    MergeAction.MERGE_SECTION: 'MERGE',
    MergeAction.MERGE_KEYS: 'MERGE',
    MergeAction.STALE_UPGRADE: 'UPDATE',
    MergeAction.CUSTOMIZED: 'CUSTOM',
    MergeAction.NOOP: 'NOOP',
    MergeAction.ORPHAN_FILE_NO_MARKER: 'ORPHAN',
}


@dataclass(frozen=True)
class CliOptions:
    """Parsed CLI flags + derived choices."""

    hosts: tuple[str, ...]
    plan_file: Path | None
    dry_run: bool
    yes: bool
    force: bool
    upgrade: bool
    check: bool
    emit_plan: bool
    refresh_config: bool
    scope: str | None
    project_root: Path
    config_path: Path | None
    interactive: bool
    prompt_on_tty: bool = False
    migrate: bool = False


def build_parser() -> argparse.ArgumentParser:
    """Return the `daecore setup` argparse parser.

    Kept separate so `daecore.cli` can attach it to the top-level
    subparsers without circular imports.
    """
    p = argparse.ArgumentParser(
        prog='daecore setup',
        description='Wire Daecore into agent hosts (Claude Code, Codex, Cursor, Copilot, AGENTS.md).',
    )
    p.add_argument(
        '--host',
        action='append',
        choices=list(HOST_NAMES) + ['all'],
        help='Install one or more named hosts (or `all`). Repeatable.',
    )
    p.add_argument('--plan', type=Path, help='Path to a YAML plan file (`-` for stdin).')
    p.add_argument('--emit-plan', action='store_true', help='Print a sample plan YAML to stdout.')
    p.add_argument('--dry-run', action='store_true', help='Compute writes; never touch disk.')
    p.add_argument('--yes', action='store_true', help='Skip the confirmation prompt.')
    p.add_argument('--force', action='store_true', help='Re-write even when versions match.')
    p.add_argument('--upgrade', action='store_true', help='Refresh stale templates.')
    p.add_argument('--check', action='store_true', help='Exit 0 if current, 1 if stale.')
    p.add_argument(
        '--refresh-config',
        action='store_true',
        help='Re-derive the Claude risk-domains JSON from daecore.toml.',
    )
    p.add_argument(
        '--scope',
        choices=['project', 'user'],
        help='Force project-only or user-only writes.',
    )
    p.add_argument(
        '--project-root',
        type=Path,
        default=Path.cwd(),
        help='Project root (defaults to CWD).',
    )
    p.add_argument('--config', type=Path, help='Path to daecore.toml (defaults to ./daecore.toml).')
    p.add_argument(
        '--migrate',
        action='store_true',
        help='Remove project-scope artefacts after user-scope install.',
    )
    return p


def main(argv: list[str] | None = None) -> int:
    """Entry point invoked from `daecore setup ...`. Returns the CLI exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.emit_plan:
        print(SAMPLE_PLAN_YAML, end='')
        return 0

    is_tty = sys.stdin.isatty()
    interactive = is_tty and not args.yes and not args.plan and not args.host
    prompt_on_tty = is_tty and not args.yes and not args.force
    options = CliOptions(
        hosts=tuple(args.host or ()),
        plan_file=args.plan,
        dry_run=bool(args.dry_run),
        yes=bool(args.yes),
        force=bool(args.force),
        upgrade=bool(args.upgrade),
        check=bool(args.check),
        emit_plan=False,
        refresh_config=bool(args.refresh_config),
        scope=args.scope,
        project_root=args.project_root.resolve(),
        config_path=args.config,
        interactive=interactive,
        prompt_on_tty=prompt_on_tty,
        migrate=bool(args.migrate),
    )

    if options.refresh_config:
        return _refresh_risk_domains(options)
    try:
        return _run(options)
    except ValueError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2


def _run(opts: CliOptions) -> int:
    setup_config = load_setup_config(opts.config_path)
    signals = detect_all(opts.project_root)
    config_path = (
        opts.config_path.resolve()
        if opts.config_path is not None
        else (opts.project_root / 'daecore.toml').resolve()
    )
    render_params = build_render_params(
        daecore_version=_version.__version__,
        daemon_port=setup_config.daemon_port,
        daemon_bind_host=setup_config.daemon_bind_host,
        config_path=str(config_path),
    )

    plan_file_scopes: dict[str, str] | None = None
    if opts.plan_file is not None:
        parsed = load_plan_file(opts.plan_file)
        enabled = dict(parsed.enabled_hosts)
        enabled.setdefault('agents_md', True)
        strategy = parsed.agents_md_strategy
        # Honor per-host `scope:` from the plan file. `--scope` on the
        # command line still wins below.
        if parsed.host_scopes:
            plan_file_scopes = {
                h: s for h, s in parsed.host_scopes.items()
                if s in ('user', 'project')
            }
    elif opts.hosts:
        enabled = _enabled_from_flags(opts.hosts, signals)
        strategy = 'prefer-plural'
    elif opts.upgrade or opts.check:
        # `--upgrade` / `--check` without explicit hosts walks every
        # host that has Daecore artifacts on disk OR a positive detection
        # signal, so re-running setup after install doesn't drop hosts.
        enabled = {h: signals[h].detected for h in HOST_NAMES}
        strategy = 'prefer-plural'
    elif opts.interactive:
        try:
            enabled = _interactive_pick(signals)
        except KeyboardInterrupt:
            print('aborted.', file=sys.stderr)
            return 130
        strategy = 'prefer-plural'
    else:
        print(
            'ERROR: not running interactively; pass --host, --plan, --check, --upgrade, '
            'or --emit-plan to specify what to do.',
            file=sys.stderr,
        )
        return 2

    host_scopes: dict[str, str] | None = dict(plan_file_scopes) if plan_file_scopes else None
    if opts.scope == 'project':
        host_scopes = {h: 'project' for h in ('claude', 'cursor', 'codex')}
    elif opts.scope == 'user':
        host_scopes = {h: 'user' for h in ('claude', 'cursor', 'codex')}

    plans = build_plan(
        signals=signals,
        enabled_hosts=enabled,
        setup_config=setup_config,
        render_params=render_params,
        project_root=opts.project_root,
        agents_md_strategy=strategy,
        host_scopes=host_scopes,
    )

    if opts.check:
        return _do_check(plans, project_root=opts.project_root)

    project_artefacts = detect_project_scope_artefacts(opts.project_root)
    if project_artefacts and not opts.migrate:
        print()
        print('  Project-scope artefacts detected:')
        for p in project_artefacts:
            print(f'    {p}')
        print('  These will fire alongside the new user-scope hooks unless removed.')
        print('  Run with --migrate to delete them; or keep them and pass --scope project.')
    elif project_artefacts and opts.migrate:
        removed_files: list[Path] = []
        for p in project_artefacts:
            try:
                p.unlink()
                removed_files.append(p)
                print(f'  removed: {p}')
            except OSError as exc:
                print(f'  WARN could not remove {p}: {exc}', file=sys.stderr)
        # Migrate is incomplete unless it also scrubs the references those
        # files left behind in (a) workspace settings.json sentinel-owned
        # blocks and (b) chain dispatcher arrays. Without scrub, the
        # dispatcher fires the deleted-file path (silent ENOENT) and
        # `setup-split-scope` keeps flagging stale entries.
        if removed_files:
            scrubbed_blocks = _scrub_settings_json_orphan_blocks(
                opts.project_root, removed_files,
            )
            scrubbed_lines = _scrub_dispatcher_orphan_entries(
                opts.project_root, removed_files,
            )
            if scrubbed_blocks:
                print(f'  scrubbed: {scrubbed_blocks} orphan sentinel '
                      f'block(s) from .claude/settings.json')
            if scrubbed_lines:
                print(f'  scrubbed: {scrubbed_lines} orphan dispatcher '
                      f'entr{"y" if scrubbed_lines == 1 else "ies"} '
                      f'from .claude/hooks/chains/')

    _print_plan_summary(plans)

    if not _has_writes(plans):
        print('\nSetup is current — nothing to do.')
        return 0

    # Upgrade prompt fires on any TTY (regardless of --host), because
    # the prompt is about CUSTOMIZED files, not host picking.
    if opts.upgrade and opts.prompt_on_tty:
        _interactive_upgrade_prompt(plans)

    # Non-interactive CI safety: any CUSTOMIZED items still require
    # explicit --yes or --force, otherwise abort with a clear error.
    if opts.upgrade and not opts.prompt_on_tty and not opts.yes and not opts.force:
        from .merge import MergeAction as _MA  # local alias to avoid shadowing
        customized = [
            (hp.host, item)
            for hp in plans if hp.enabled
            for item in hp.items if item.merge_plan.action == _MA.CUSTOMIZED
        ]
        if customized:
            print('\nERROR: --upgrade in non-TTY mode requires --yes or --force '
                  'to overwrite customized files:', file=sys.stderr)
            for host, item in customized:
                print(f'  [{host}] {_shorten_path(item.target_path)}',
                      file=sys.stderr)
            return 2

    if not opts.yes and not opts.dry_run and opts.interactive and not opts.upgrade:
        if not _confirm('\nProceed?'):
            print('aborted.', file=sys.stderr)
            return 1

    skip_customized = not opts.upgrade and not opts.force
    # `--upgrade` refuses to overwrite CUSTOMIZED files; a `<target>.new`
    # sidecar lands next to each one so the operator can diff and merge
    # by hand.  `--force` is the explicit escape hatch that re-enables
    # the overwrite path.
    sidecar_customized = opts.upgrade and not opts.force
    report = apply_plans(
        plans,
        dry_run=opts.dry_run,
        skip_customized=skip_customized,
        sidecar_customized=sidecar_customized,
    )
    _print_apply_report(report, dry_run=opts.dry_run)
    return 0 if report.all_ok else 1


def _interactive_upgrade_prompt(plans: list[HostPlan]) -> None:
    """Per-file `[y/n/a/q]` prompt for `--upgrade` (§7 of the design pin).

    `[a]ll` flips every remaining item's plan to action-effective
    (leave action intact; the caller's `skip_customized=False` already
    permits writes). `[q]uit` flags subsequent items as skipped by
    forcing their action to NOOP. `[n]o` flags this item only.
    """
    accept_all = False
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            if item.merge_plan.action == MergeAction.NOOP:
                continue
            if accept_all:
                continue
            label = ACTION_SYMBOL[item.merge_plan.action]
            path = _shorten_path(item.target_path)
            print(f'\n[{label}] {path}')
            if item.merge_plan.diff_preview:
                print('  --- diff (first 30 lines) ---')
                for line in item.merge_plan.diff_preview.splitlines()[:30]:
                    print(f'    {line}')
            try:
                ans = input('apply? [y]es/[n]o/[a]ll/[q]uit: ').strip().lower()
            except EOFError:
                ans = 'n'
            if ans.startswith('a'):
                accept_all = True
            elif ans.startswith('q'):
                item.merge_plan.action = MergeAction.NOOP
                item.merge_plan.rationale = 'user quit upgrade loop'
                # Mark the rest as NOOP too.
                _flag_remaining_noop(plans, host_plan, item)
                return
            elif not ans.startswith('y'):
                item.merge_plan.action = MergeAction.NOOP
                item.merge_plan.rationale = 'user declined upgrade for this file'


def _flag_remaining_noop(plans: list[HostPlan], current_host: HostPlan, current_item: PlanItem) -> None:
    """Mark every plan item after `current_item` as NOOP — `quit` semantics."""
    seen_current = False
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            if not seen_current:
                if item is current_item:
                    seen_current = True
                continue
            item.merge_plan.action = MergeAction.NOOP
            item.merge_plan.rationale = 'user quit upgrade loop'


def _refresh_risk_domains(opts: CliOptions) -> int:
    """Regenerate `.claude/hooks/lib/daecore-risk-domains.json` from `daecore.toml`.

    Standalone path so adopters can rebuild the derived JSON after
    editing `[setup.risk_domains]` without re-running the full setup
    flow. The JSON is always project-scoped (it's per-workspace
    content derived from each project's daecore.toml).
    """
    from .plan import _render_risk_domains_json
    setup_config = load_setup_config(opts.config_path)
    render_params = build_render_params(daecore_version=_version.__version__)
    target = opts.project_root / '.claude' / 'hooks' / 'lib' / 'daecore-risk-domains.json'
    payload = _render_risk_domains_json(setup_config, render_params)
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = target.read_text(encoding='utf-8') if target.exists() else None
    if existing == payload:
        print(f'  risk-domains JSON already current: {target}')
        return 0
    tmp = target.with_suffix(target.suffix + '.daecore-tmp')
    tmp.write_text(payload, encoding='utf-8', newline='\n')
    tmp.replace(target)
    print(f'  refreshed: {target}')
    return 0


def _enabled_from_flags(hosts: tuple[str, ...], signals: dict) -> dict[str, bool]:
    """Translate `--host` flags into the enabled-hosts mapping."""
    if 'all' in hosts:
        return {h: signals[h].detected for h in HOST_NAMES}
    explicit = {h: True for h in hosts}
    explicit.setdefault('agents_md', True)  # cross-host primer always on
    return explicit


def _interactive_pick(signals: dict) -> dict[str, bool]:
    """Render the questionary checklist; return enabled-hosts mapping.

    Falls back to a plain stdin loop when `questionary` isn't installed,
    so the CLI still works in minimal environments.
    """
    try:
        import questionary
    except ImportError:
        return _stdin_pick(signals)

    choices = []
    for host in HOST_NAMES:
        sig = signals[host]
        label = f'{_host_label(host)} — {_signal_summary(sig)}'
        choices.append(questionary.Choice(label, value=host, checked=sig.detected))

    print('\n  Daecore setup — wire Daecore into your agent hosts.\n')
    picked = questionary.checkbox(
        'Pick hosts (space toggle, enter confirm):',
        choices=choices,
    ).ask()
    if picked is None:
        raise KeyboardInterrupt
    enabled = {h: False for h in HOST_NAMES}
    for h in picked:
        enabled[h] = True
    enabled.setdefault('agents_md', True)
    return enabled


def _stdin_pick(signals: dict) -> dict[str, bool]:
    print('\nDaecore setup — pick hosts (questionary not installed; stdin fallback).')
    enabled = {}
    for host in HOST_NAMES:
        sig = signals[host]
        default = 'Y' if sig.detected else 'n'
        prompt = f'  [{default}] {_host_label(host)} — {_signal_summary(sig)} : '
        try:
            ans = input(prompt).strip().lower()
        except EOFError:
            ans = ''
        if ans in ('', 'y' if default == 'Y' else 'n'):
            enabled[host] = sig.detected
        else:
            enabled[host] = ans.startswith('y')
    return enabled


def _confirm(prompt: str) -> bool:
    try:
        ans = input(f'{prompt} [y/N] ').strip().lower()
    except EOFError:
        return False
    return ans.startswith('y')


def _host_label(host: str) -> str:
    return {
        'agents_md': 'AGENTS.md   ',
        'claude':    'Claude Code ',
        'codex':     'Codex CLI   ',
        'cursor':    'Cursor      ',
        'copilot':   'Copilot     ',
    }[host]


def _signal_summary(sig) -> str:
    return sig.notes[0] if sig.notes else ('detected' if sig.detected else 'not detected')


def _print_plan_summary(plans: list[HostPlan]) -> None:
    print('\nPlan:')
    for host_plan in plans:
        if not host_plan.enabled:
            print(f'  [skip] {host_plan.host}: {host_plan.skip_reason or "disabled"}')
            continue
        for item in host_plan.items:
            label = ACTION_SYMBOL[item.merge_plan.action]
            path = _shorten_path(item.target_path)
            rationale = item.merge_plan.rationale
            print(f'  [{label:6}] {path}  — {rationale}')


def _print_apply_report(report, *, dry_run: bool) -> None:
    label = 'DRY-RUN' if dry_run else 'APPLY'
    print(f'\n{label} summary: written={report.written} '
          f'noop={report.noop} failed={report.failed}')
    if report.failed:
        print('\nFailures:')
        for outcome in report.outcomes:
            if outcome.status == 'failed':
                print(f'  {_shorten_path(outcome.item.target_path)}: {outcome.error}')


def _do_check(plans: list[HostPlan], *, project_root: Path | None = None) -> int:
    stale = 0
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            if action in (MergeAction.CREATE, MergeAction.STALE_UPGRADE,
                          MergeAction.MERGE_SECTION, MergeAction.MERGE_KEYS,
                          MergeAction.CUSTOMIZED):
                stale += 1
                print(f'  STALE [{ACTION_SYMBOL[action]}] {_shorten_path(item.target_path)}'
                      f' — {item.merge_plan.rationale}')
    project_artefacts: list = []
    stale_risk_json = False
    if project_root is not None:
        project_artefacts = detect_project_scope_artefacts(project_root)
        for p in project_artefacts:
            print(f'  PROJECT-SCOPE [migrate]  {p}  — pre-existing project-scope artefact')
        # Risk-domains JSON drift check: regenerate when daecore.toml is
        # newer than the cached JSON (design pin §6).
        risk_json = project_root / '.claude' / 'hooks' / 'lib' / 'daecore-risk-domains.json'
        config_toml = project_root / 'daecore.toml'
        if risk_json.exists() and config_toml.exists():
            if config_toml.stat().st_mtime > risk_json.stat().st_mtime:
                stale_risk_json = True
                print('  STALE [refresh]   daecore-risk-domains.json older than daecore.toml')
    issues = stale + len(project_artefacts) + (1 if stale_risk_json else 0)
    if issues:
        msg = []
        if stale:
            msg.append(f'{stale} file(s) need update (run `daecore setup --upgrade`)')
        if project_artefacts:
            msg.append(f'{len(project_artefacts)} project-scope file(s) (run `daecore setup --migrate`)')
        if stale_risk_json:
            msg.append('risk-domains JSON stale (run `daecore setup --refresh-config`)')
        print()
        print('  ' + '; '.join(msg) + '.')
        return 1
    print('All Daecore setup artifacts are current.')
    return 0


def _has_writes(plans: list[HostPlan]) -> bool:
    for hp in plans:
        if not hp.enabled:
            continue
        for item in hp.items:
            if item.merge_plan.action != MergeAction.NOOP:
                return True
    return False


def _shorten_path(p: Path) -> str:
    """Render `p` relative to CWD when possible, else absolute."""
    try:
        rel = p.relative_to(Path.cwd())
        return str(rel).replace(os.sep, '/')
    except ValueError:
        # Outside CWD — use ~/ shorthand for home-relative paths.
        try:
            rel = p.relative_to(Path.home())
            return ('~/' + str(rel).replace(os.sep, '/'))
        except ValueError:
            return str(p)
