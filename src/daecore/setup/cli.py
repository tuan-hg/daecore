"""`daecore setup` — wire Daecore into agent hosts.

Top-level entry: `main(argv)` is called from `daecore.cli` after the
`setup` subparser triggers. Splits cleanly so the CLI can be reused
from tests without going through argparse.
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from .. import _version
from ..cli.help_screens import DesignedVerbParser
from .auto_repair import (
    scrub_dispatcher_orphan_entries as _scrub_dispatcher_orphan_entries,
)
from .auto_repair import (
    scrub_settings_json_orphan_blocks as _scrub_settings_json_orphan_blocks,
)
from .config import load_setup_config
from .detection import detect_all, detect_project_scope_artefacts
from .execute import ApplyOutcome, apply_plans, provision_stable_relay
from .merge import MergeAction
from .plan import HostPlan, PlanItem, build_plan
from .plan_file import SAMPLE_PLAN_YAML, load_plan_file
from .render import build_render_params, references_stable_relay, runtime_project_location

HOST_NAMES = ('agents_md', 'claude_md', 'claude', 'codex', 'cursor', 'copilot')

ACTION_SYMBOL = {
    MergeAction.CREATE: 'CREATE',
    MergeAction.MERGE_SECTION: 'MERGE',
    MergeAction.MERGE_KEYS: 'MERGE',
    MergeAction.STALE_REFRESH: 'UPDATE',
    MergeAction.CUSTOMIZED: 'CUSTOM',
    MergeAction.NOOP: 'NOOP',
    MergeAction.ORPHAN_FILE_NO_MARKER: 'ORPHAN',
}

# term.step status per planned action — a write lands `ok`, a no-op `skip`,
# a customized/orphan file `info` (needs operator attention, not a write).
_ACTION_STATUS = {
    MergeAction.CREATE: 'ok',
    MergeAction.MERGE_SECTION: 'ok',
    MergeAction.MERGE_KEYS: 'ok',
    MergeAction.STALE_REFRESH: 'ok',
    MergeAction.CUSTOMIZED: 'info',
    MergeAction.NOOP: 'skip',
    MergeAction.ORPHAN_FILE_NO_MARKER: 'info',
}


@dataclass(frozen=True)
class CliOptions:
    """Parsed CLI flags + derived choices."""

    hosts: tuple[str, ...]
    plan_file: Path | None
    dry_run: bool
    yes: bool
    force: bool
    refresh_templates: bool
    check: bool
    emit_plan: bool
    scope: str | None
    project_root: Path
    config_path: Path | None
    interactive: bool
    prompt_on_tty: bool = False
    migrate: bool = False
    allow_editable_runtime: bool = False


def build_parser() -> argparse.ArgumentParser:
    """Return the `daecore setup` argparse parser.

    Kept separate so `daecore.cli` can attach it to the top-level
    subparsers without circular imports.
    """
    p = DesignedVerbParser(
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
    p.add_argument(
        '--refresh-templates',
        action='store_true',
        help='Refresh stale Daecore-managed host templates/config blocks.',
    )
    p.add_argument('--check', action='store_true', help='Exit 0 if current, 1 if stale.')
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
        help=argparse.SUPPRESS,
    )
    p.add_argument(
        '--allow-editable-runtime',
        action='store_true',
        help=(
            'Allow MCP host configs to use an editable/source-checkout Daecore runtime. '
            'Use only for Daecore development; normal installs should use a wheel/pipx runtime.'
        ),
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
        refresh_templates=bool(args.refresh_templates),
        check=bool(args.check),
        emit_plan=False,
        scope=args.scope,
        project_root=args.project_root.resolve(),
        config_path=args.config,
        interactive=interactive,
        prompt_on_tty=prompt_on_tty,
        migrate=bool(args.migrate),
        allow_editable_runtime=bool(args.allow_editable_runtime),
    )

    try:
        return _run(options)
    except ValueError as exc:
        print(f'ERROR: {exc}', file=sys.stderr)
        return 2


def _run(opts: CliOptions) -> int:
    from daecore import term

    setup_config = load_setup_config(opts.config_path)
    # Host detection walks the project tree (recursive CLAUDE.md DFS) plus
    # several home-dir probes — perceptible on a large repo, so it gets a
    # spinner. Captured/prompt-free, so the task region can never block.
    with term.task('detect agent hosts', stream=sys.stdout) as _t:
        signals = detect_all(opts.project_root)
        _t.stop(detail=f'{sum(1 for s in signals.values() if s.detected)} detected')
    # Only bake a real, existing daecore.toml into host configs' DAECORE_CONFIG.
    # A convention-only workspace has none; baking its nonexistent path makes the
    # loader warn to stderr on every machine-readable command. Templates and the
    # loader both tolerate an empty value. An explicit --config is the user's
    # responsibility and is baked as given.
    if opts.config_path is not None:
        config_path = str(opts.config_path.resolve())
    else:
        _derived = (opts.project_root / 'daecore.toml').resolve()
        config_path = str(_derived) if _derived.exists() else ''
    plan_file_scopes: dict[str, str] | None = None
    if opts.plan_file is not None:
        parsed = load_plan_file(opts.plan_file)
        enabled = dict(parsed.enabled_hosts)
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
    elif opts.refresh_templates or opts.check:
        # `--refresh-templates` / `--check` without explicit hosts walks every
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
            'ERROR: not running interactively; pass --host, --plan, --check, '
            '--refresh-templates, '
            'or --emit-plan to specify what to do.',
            file=sys.stderr,
        )
        return 2

    _validate_runtime_isolation(enabled, opts)

    render_params = build_render_params(
        daecore_version=_version.__version__,
        daemon_port=setup_config.daemon_port,
        daemon_bind_host=setup_config.daemon_bind_host,
        config_path=config_path,
        codex_approval_mode=setup_config.codex_approval_mode,
    )

    host_scopes: dict[str, str] | None = dict(plan_file_scopes) if plan_file_scopes else None
    if opts.scope == 'project':
        host_scopes = {h: 'project' for h in ('claude', 'cursor', 'codex')}
    elif opts.scope == 'user':
        host_scopes = {h: 'user' for h in ('claude', 'cursor', 'codex')}

    # Template render: per enabled host this renders the asset, normalises +
    # hashes the content, and diffs it against the on-disk target through the
    # merge engine. Perceptible across several hosts; pure computation with no
    # prompt, so the spinner body is hang-safe.
    with term.task('render host templates', stream=sys.stdout) as _t:
        plans = build_plan(
            signals=signals,
            enabled_hosts=enabled,
            setup_config=setup_config,
            render_params=render_params,
            project_root=opts.project_root,
            agents_md_strategy=strategy,
            host_scopes=host_scopes,
        )
        _t.stop(detail=f'{sum(1 for p in plans if p.enabled)} host(s) planned')

    if opts.check:
        return _do_check(plans, project_root=opts.project_root)

    # Provision the stable relay copy host MCP configs point at
    # (`daecore.paths.relay_script_path`). Unconditional on every real run --
    # independent of which hosts are enabled or whether any host CONFIG file
    # actually needs writing -- so the copy is never left to coincide with an
    # unrelated template change. `--check` already returned above; `--dry-run`
    # must not touch disk (and so never needs the relay to be on disk either).
    #
    # A failed copy is a soft warning ONLY when nothing on this run would
    # actually reference the stable path. When a planned write's rendered
    # content DOES reference it (`references_stable_relay`, the precise,
    # render.py-derived signal -- not a guess based on host name), applying
    # that write anyway would commit an MCP client to a launch target that
    # does not exist on disk. `relay_blocked_items` collects exactly those
    # (host, item) pairs so the apply step below can withhold them instead
    # of writing them, and the run can fail instead of warning.
    relay_failed = not opts.dry_run and provision_stable_relay() is None
    relay_blocked_items: list[tuple[HostPlan, PlanItem]] = []
    if relay_failed:
        relay_blocked_items = [
            (host_plan, item)
            for host_plan in plans
            if host_plan.enabled
            for item in host_plan.items
            if item.merge_plan.is_writable and references_stable_relay(item.template_text)
        ]
        if relay_blocked_items:
            hosts = ', '.join(sorted({hp.host for hp, _ in relay_blocked_items}))
            term.step(
                'fail', 'relay path',
                detail='could not provision the stable MCP relay copy -- refusing '
                       f'to write relay-referencing config for: {hosts}',
                stream=sys.stdout,
            )
        else:
            term.step(
                'warn', 'relay path',
                detail='could not provision the stable MCP relay copy -- host '
                       'configs may reference a path a future `daecore update` GCs',
                stream=sys.stdout,
            )

    project_artefacts = detect_project_scope_artefacts(opts.project_root)
    if project_artefacts and not opts.migrate:
        print()
        print('  Project-scope artefacts detected:')
        for p in project_artefacts:
            print(f'    {p}')
        print('  These will fire alongside the new user-scope hooks unless removed.')
        print('  Remove them before relying on user-scope hooks, or keep them and pass --scope project.')
    elif project_artefacts and opts.migrate:
        removed_files: list[Path] = []
        for p in project_artefacts:
            if opts.dry_run:
                print(f'  dry-run: would remove {p}')
                continue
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
                print(f'  scrubbed: {scrubbed_blocks} orphan settings '
                      f'block(s) from .claude/settings.json')
            if scrubbed_lines:
                print(f'  scrubbed: {scrubbed_lines} orphan dispatcher '
                      f'entr{"y" if scrubbed_lines == 1 else "ies"} '
                      f'from .claude/hooks/chains/')

    _print_plan_summary(plans)

    if not _has_writes(plans):
        term.summary('Setup is current — nothing to do.', stream=sys.stdout)
        return 0

    # Template-refresh prompt fires on any TTY (regardless of --host), because
    # the prompt is about CUSTOMIZED files, not host picking.
    if opts.refresh_templates and opts.prompt_on_tty:
        _interactive_refresh_templates_prompt(plans)

    # Non-interactive CI safety: any CUSTOMIZED items still require
    # explicit --yes or --force, otherwise abort with a clear error.
    if opts.refresh_templates and not opts.prompt_on_tty and not opts.yes and not opts.force:
        from .merge import MergeAction as _MA  # local alias to avoid shadowing
        customized = [
            (hp.host, item)
            for hp in plans if hp.enabled
            for item in hp.items if item.merge_plan.action == _MA.CUSTOMIZED
        ]
        if customized:
            print('\nERROR: --refresh-templates in non-TTY mode requires --yes or --force '
                  'to overwrite customized files:', file=sys.stderr)
            for host, item in customized:
                print(f'  [{host}] {_shorten_path(item.target_path)}',
                      file=sys.stderr)
            return 2

    if not opts.yes and not opts.dry_run and opts.interactive and not opts.refresh_templates:
        if not _confirm('\nProceed?'):
            print('aborted.', file=sys.stderr)
            return 1

    skip_customized = not opts.refresh_templates and not opts.force
    # Interactive `--refresh-templates` already took per-file consent: the operator
    # saw each diff and answered [y]es/[a]ll (declines were turned into NOOP above),
    # so approved CUSTOMIZED files are overwritten in place and the marker re-stamped
    # — the drift actually clears. Non-interactive bulk refresh (`--yes`, no per-file
    # review) keeps the non-destructive `<target>.new` sidecar so un-reviewed edits
    # are never clobbered; `--force` always overwrites.
    sidecar_customized = (
        opts.refresh_templates and not opts.force and not opts.prompt_on_tty
    )
    # Withhold any relay-blocked items from what actually reaches disk --
    # `apply_plans` never learns they existed, so it cannot write them by
    # falling through some other branch. Everything else in `plans` is
    # unaffected: a failed relay copy blocks only the writes that would
    # reference it.
    plans_to_apply = plans
    if relay_blocked_items:
        blocked_ids = {id(item) for _host_plan, item in relay_blocked_items}
        plans_to_apply = [
            HostPlan(
                host=host_plan.host,
                enabled=host_plan.enabled,
                items=[it for it in host_plan.items if id(it) not in blocked_ids],
                skip_reason=host_plan.skip_reason,
            )
            if any(id(it) in blocked_ids for it in host_plan.items)
            else host_plan
            for host_plan in plans
        ]

    # Disk writes (or dry-run accounting) for every planned host action. The
    # interactive refresh/confirm prompts already ran above, so this region is
    # prompt-free and the spinner is guaranteed to reach .stop().
    apply_label = 'compute writes (dry-run)' if opts.dry_run else 'apply host configs'
    with term.task(apply_label, stream=sys.stdout) as _t:
        report = apply_plans(
            plans_to_apply,
            dry_run=opts.dry_run,
            skip_customized=skip_customized,
            sidecar_customized=sidecar_customized,
        )
        for _host_plan, item in relay_blocked_items:
            report.outcomes.append(
                ApplyOutcome(
                    item=item,
                    status='failed',
                    error=(
                        'stable MCP relay copy is missing on disk; refusing to '
                        'write a config that would reference it'
                    ),
                )
            )
        _t.stop(
            'fail' if report.failed else 'ok',
            detail=f'written={report.written} noop={report.noop} failed={report.failed}',
        )
    _print_apply_report(report, dry_run=opts.dry_run)
    return 0 if report.all_ok else 1


def _interactive_refresh_templates_prompt(plans: list[HostPlan]) -> None:
    """Per-file `[y/n/a/q]` prompt for `--refresh-templates`.

    `[a]ll` flips every remaining item's plan to action-effective
    (leave action intact; the caller's `skip_customized=False` already
    permits writes). `[q]uit` flags subsequent items as skipped by
    forcing their action to NOOP. `[n]o` flags this item only.

    ``MergePlan`` is mutable-by-design here: each item's
    ``merge_plan.action`` transitions ``MergeAction.PROMPT`` →
    ``MergeAction.NOOP`` (or stays as-is for `[y]es`) in place as the
    operator answers. Callers downstream of this prompt should not
    assume read-only semantics post-prompt; build the plan, run the
    prompt, then inspect the (possibly-mutated) actions before
    dispatch.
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
                item.merge_plan.rationale = 'user quit refresh-templates loop'
                # Mark the rest as NOOP too.
                _flag_remaining_noop(plans, host_plan, item)
                return
            elif not ans.startswith('y'):
                item.merge_plan.action = MergeAction.NOOP
                item.merge_plan.rationale = 'user declined refresh-templates for this file'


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
            item.merge_plan.rationale = 'user quit refresh-templates loop'


def _validate_runtime_isolation(enabled: dict[str, bool], opts: CliOptions) -> None:
    """Refuse accidental global MCP wiring to an editable Daecore checkout."""
    mcp_hosts = {'claude', 'codex', 'cursor'}
    if not any(enabled.get(host) for host in mcp_hosts):
        return
    if opts.allow_editable_runtime:
        return
    if os.environ.get('DAECORE_SETUP_ALLOW_EDITABLE_RUNTIME', '').strip().lower() in {
        '1', 'true', 'yes', 'on',
    }:
        return
    source_backed = runtime_project_location()
    if source_backed is None:
        return
    raise ValueError(
        'refusing to write MCP host config from an editable/source Daecore runtime. '
        f'This interpreter imports live source from {source_backed}; wiring Codex, '
        'Claude, or Cursor to it means normal tool calls change when this '
        'source checkout is edited. Reinstall Daecore as a non-editable wheel/pipx '
        'runtime, or pass --allow-editable-runtime only for deliberate Daecore '
        'development.'
    )


def _enabled_from_flags(hosts: tuple[str, ...], signals: dict) -> dict[str, bool]:
    """Translate `--host` flags into the enabled-hosts mapping."""
    if 'all' in hosts:
        return {h: signals[h].detected for h in HOST_NAMES}
    explicit = {h: True for h in hosts}
    return explicit


# Per-host display for the picker: (name, scope tag, what `daecore setup` writes).
_HOST_DISPLAY: dict[str, tuple[str, str, str]] = {
    'claude':    ('Claude Code', 'user', 'hooks + settings + MCP, and ~/.claude/CLAUDE.md'),
    'codex':     ('Codex CLI',   'user', 'MCP server in ~/.codex/config.toml'),
    'cursor':    ('Cursor',      'user', 'MCP server + always-on rule in ~/.cursor/'),
    'agents_md': ('AGENTS.md',   'workspace', 'cross-host memory primer, committed to the workspace'),
    'claude_md': ('CLAUDE.md',   'workspace', 'Daecore section merged into each CLAUDE.md'),
    'copilot':   ('Copilot',     'workspace', '.github/copilot-instructions.md primer'),
}

# Width of the scope tag column ('user' vs 'workspace'), so the description
# column lines up across both groups.
_SCOPE_W = max(len(v[1]) for v in _HOST_DISPLAY.values())

# Grouped so the scope model is legible at a glance: user-scope integrations
# install once for every workspace; workspace primers are opt-in files
# committed into the workspace.
_PICK_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('agent integrations  —  user-scope (one setup reaches every workspace)',
     ('claude', 'codex', 'cursor')),
    ('workspace primers  —  opt-in, committed into the workspace',
     ('agents_md', 'claude_md', 'copilot')),
)


def _interactive_pick(signals: dict) -> dict[str, bool]:
    """Render the questionary checklist; return enabled-hosts mapping.

    Falls back to a plain stdin loop when `questionary` isn't installed,
    so the CLI still works in minimal environments.
    """
    try:
        import questionary
        from prompt_toolkit.styles import Style
    except ImportError:
        return _stdin_pick(signals)

    # The CURSOR row gets an explicit accent BACKGROUND BAR so "where am I" is
    # unmistakable at a glance; a CHECKED row is green. We choose the bar colour
    # rather than questionary's default reverse-video, which inverts a row's
    # fg/bg unpredictably across themes and reads as an unexplained highlight.
    qstyle = Style([
        ('qmark', 'fg:#00afaf bold'),
        ('question', 'bold'),
        ('instruction', 'fg:#808080 italic'),
        ('separator', 'fg:#808080'),
        ('pointer', 'fg:#00d7ff bold'),
        ('highlighted', 'fg:#ffffff bold bg:#005f87'),
        ('selected', 'fg:#5faf87 bold'),
        ('text', ''),
        ('disabled', 'fg:#808080 italic'),
    ])

    name_w = max(len(v[0]) for v in _HOST_DISPLAY.values())
    choices: list = []
    for title, hosts in _PICK_GROUPS:
        choices.append(questionary.Separator(f'  {title}'))
        for host in hosts:
            name, scope, desc = _HOST_DISPLAY[host]
            label = f'{name:<{name_w}}  {scope:<{_SCOPE_W}}  {desc}'
            choices.append(questionary.Choice(label, value=host, checked=signals[host].detected))

    print()
    print('  daecore setup  —  choose which agent hosts to wire into Daecore')
    picked = questionary.checkbox(
        'Select hosts to set up:',
        choices=choices,
        instruction='(space toggles  ·  enter confirms)',
        style=qstyle,
    ).ask()
    if picked is None:
        raise KeyboardInterrupt
    return {h: (h in picked) for h in HOST_NAMES}


def _stdin_pick(signals: dict) -> dict[str, bool]:
    """Plain y/n fallback for when questionary (the TTY UI) isn't available."""
    print('\n  daecore setup  —  pick hosts (Enter keeps the [default]):')
    name_w = max(len(v[0]) for v in _HOST_DISPLAY.values())
    enabled: dict[str, bool] = {}
    for _title, hosts in _PICK_GROUPS:
        for host in hosts:
            name, scope, desc = _HOST_DISPLAY[host]
            default_on = signals[host].detected
            tag = 'Y/n' if default_on else 'y/N'
            try:
                ans = input(f'  {name:<{name_w}}  {scope:<{_SCOPE_W}}  {desc}  [{tag}] ').strip().lower()
            except EOFError:
                ans = ''
            enabled[host] = default_on if ans == '' else ans.startswith('y')
    return enabled


def _confirm(prompt: str) -> bool:
    try:
        ans = input(f'{prompt} [y/N] ').strip().lower()
    except EOFError:
        return False
    return ans.startswith('y')


def _print_plan_summary(plans: list[HostPlan]) -> None:
    from daecore import term

    term.header('daecore setup', 'plan', stream=sys.stdout)
    rows = []
    for host_plan in plans:
        if not host_plan.enabled:
            rows.append(('skip', host_plan.host, host_plan.skip_reason or 'disabled'))
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            rows.append((
                _ACTION_STATUS.get(action, 'info'),
                _shorten_path(item.target_path),
                f'[{ACTION_SYMBOL[action]}] {item.merge_plan.rationale}',
            ))
    term.report(rows, stream=sys.stdout)


def _print_apply_report(report, *, dry_run: bool) -> None:
    from daecore import term

    label = 'DRY-RUN' if dry_run else 'APPLY'
    if report.failed:
        term.report(
            [
                ('fail', _shorten_path(o.item.target_path), str(o.error))
                for o in report.outcomes if o.status == 'failed'
            ],
            stream=sys.stdout,
        )
    term.summary(
        f'{label} summary: written={report.written} '
        f'sidecars={report.sidecars} noop={report.noop} failed={report.failed}',
        ok=not report.failed,
        stream=sys.stdout,
    )


def _do_check(plans: list[HostPlan], *, project_root: Path | None = None) -> int:
    from daecore import term

    term.header('daecore setup', 'check', stream=sys.stdout)
    rows = []
    stale = 0
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            if action in (MergeAction.CREATE, MergeAction.STALE_REFRESH,
                          MergeAction.MERGE_SECTION, MergeAction.MERGE_KEYS,
                          MergeAction.CUSTOMIZED):
                stale += 1
                rows.append((
                    _ACTION_STATUS.get(action, 'info'),
                    _shorten_path(item.target_path),
                    f'[{ACTION_SYMBOL[action]}] {item.merge_plan.rationale}',
                ))
    project_artefacts: list = []
    if project_root is not None:
        planned_project_paths = {
            item.target_path.resolve()
            for host_plan in plans
            if host_plan.enabled
            for item in host_plan.items
            if item.scope == 'project'
        }
        project_artefacts = [
            p for p in detect_project_scope_artefacts(project_root)
            if p.resolve() not in planned_project_paths
        ]
        for p in project_artefacts:
            rows.append(('info', str(p), '[PROJECT] pre-existing project-scope artefact'))
    if rows:
        term.report(rows, stream=sys.stdout)
    issues = stale + len(project_artefacts)
    if issues:
        msg = []
        if stale:
            msg.append(
                f'{stale} file(s) need update '
                '(run `daecore setup --refresh-templates`)'
            )
        if project_artefacts:
            msg.append(
                f'{len(project_artefacts)} project-scope file(s) '
                '(remove them or keep project mode with `daecore setup --scope project`)'
            )
        term.summary('; '.join(msg) + '.', ok=False, stream=sys.stdout)
        return 1
    term.summary('All Daecore setup artifacts are current.', stream=sys.stdout)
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
