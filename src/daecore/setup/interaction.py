"""Setup host selection, approval prompts and human-readable results."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from daecore import term

from ._contracts import ResolvedSetupPlan, StableRelayPlan, has_writes
from .hosts import HOST_INTEGRATIONS, HOST_KEYS
from .merge.types import UNPLACED_ACTIONS, MergeAction
from .plan import HostPlan, PlanItem

ACTION_SYMBOL = {
    MergeAction.CREATE: 'CREATE',
    MergeAction.MERGE_SECTION: 'MERGE',
    MergeAction.MERGE_KEYS: 'MERGE',
    MergeAction.STALE_REFRESH: 'UPDATE',
    MergeAction.CUSTOMIZED: 'CUSTOM',
    MergeAction.NOOP: 'NOOP',
    MergeAction.ORPHAN_FILE_NO_MARKER: 'ORPHAN',
    MergeAction.AWAITS_HOST_FILE: 'WAIT',
}

# A resolved plan has not applied anything yet: pending writes are neutral,
# while ambiguous/customized inputs are warnings.  The check surface uses a
# separate warning map below because every displayed row is unresolved drift.
_PLAN_ACTION_STATUS = {
    MergeAction.CREATE: 'info',
    MergeAction.MERGE_SECTION: 'info',
    MergeAction.MERGE_KEYS: 'info',
    MergeAction.STALE_REFRESH: 'info',
    MergeAction.CUSTOMIZED: 'warn',
    MergeAction.NOOP: 'skip',
    MergeAction.ORPHAN_FILE_NO_MARKER: 'warn',
    MergeAction.AWAITS_HOST_FILE: 'warn',
}

_CHECK_ACTION_STATUS = {
    action: 'warn'
    for action in MergeAction
    if action is not MergeAction.NOOP
}

# Width of the fixed scope tag column, so the description column lines up.
_SCOPE_TAG = 'user'



def approve_setup_plan(plan: ResolvedSetupPlan, *, flow=None) -> int | None:
    """Approve ``plan`` without changing its mutation policy.

    Returns ``None`` when approved, otherwise the command exit code. The only
    permitted plan refinement is the standalone interactive refresh picker,
    which resolves explicit per-file approvals before apply. Install passes a
    plan already covered by its top-level approval and does not call this
    function.
    """
    opts = plan.options
    plans = list(plan.host_plans)

    # Refresh has a per-file selection flow. An interactive [a]ll and --yes
    # both approve every displayed action; declines become NOOP before apply.
    approved_by_refresh_prompt = False
    if (
        opts.refresh_templates
        and opts.prompt_on_tty
        and has_writes(plans)
    ):
        approve_replacements(plans)
        approved_by_refresh_prompt = has_writes(plans)

    dependency_approval_required = bool(
        plan.relay is not None and plan.relay.needs_write
    )
    if not approved_by_refresh_prompt or dependency_approval_required:
        from daecore.approval import approve_binary

        if flow is not None:
            flow.stage(
                'approval',
                'Approval',
                detail='--yes' if opts.yes else 'interactive confirmation',
            )
        decision = approve_binary(
            prompt=(
                'Apply this resolved setup plan, including relay publication?'
                if dependency_approval_required
                else 'Apply this resolved setup plan?'
            ),
            assume_yes=opts.yes,
            dry_run=False,
            stream=sys.stderr,
        )
        if not decision.approved:
            if decision.detail:
                term.step(
                    'fail', 'Setup approval refused', detail=decision.detail,
                    stream=sys.stderr,
                )
            # One closing line: the flow's verdict when setup has one.
            if flow is not None:
                flow.finish(
                    'failed' if decision.status.value == 'refused' else 'interrupted',
                    detail='the setup plan was not applied',
                )
            else:
                term.cancelled('the setup plan was not applied', stream=sys.stderr)
            return 2 if decision.status.value == 'refused' else 1
        if flow is not None:
            flow.approval_granted(
                detail=(
                    '--yes approval recorded'
                    if opts.yes
                    else 'interactive approval granted'
                ),
            )
    elif flow is not None:
        flow.stage('approval', 'Approval', detail='interactive per-file selection')
        flow.approval_granted(detail='interactive per-file selection approved')
    return None



def print_dependency_plan(relay_plan: StableRelayPlan) -> None:
    """Render non-host actions that share setup's approval boundary."""
    from daecore import term

    if not relay_plan.applicable:
        term.step(
            'skip', 'Stable relay', detail='not required by selected hosts',
            stream=sys.stdout,
        )
    elif relay_plan.error:
        term.step('warn', 'Stable relay', detail=relay_plan.error, stream=sys.stdout)
    elif relay_plan.needs_write:
        term.step(
            'info',
            'Stable relay',
            detail=f'publish {relay_plan.destination}',
            stream=sys.stdout,
        )
    else:
        term.step('skip', 'Stable relay', detail='current', stream=sys.stdout)



def approve_replacements(plans: list[HostPlan]) -> None:
    """Per-file `[y/n/a/q]` prompt for `--refresh-templates`.

    `[a]ll` flips every remaining item's plan to action-effective
    (leave action intact; the caller's `skip_customized=False` already
    permits writes). `[q]uit` flags subsequent items as skipped by
    forcing their action to NOOP. `[n]o` flags this item only.

    ``MergePlan`` is mutable-by-design here: each item's
    ``merge_plan.action`` becomes ``MergeAction.NOOP`` when declined
    (or stays as-is for `[y]es`) in place as the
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
            # A refused target writes nothing, so there is nothing to approve.
            if item.merge_plan.action in (MergeAction.NOOP, *UNPLACED_ACTIONS):
                continue
            if accept_all:
                continue
            label = ACTION_SYMBOL[item.merge_plan.action]
            path = _shorten_path(item.target_path)
            term.step(
                'info',
                f'[{label}] {path}',
                detail=item.merge_plan.rationale,
                stream=sys.stderr,
            )
            if item.merge_plan.diff_preview:
                preview = '\n'.join(
                    f'    {line}'
                    for line in item.merge_plan.diff_preview.splitlines()[:30]
                )
                term.block('  diff (first 30 lines)\n' + preview, stream=sys.stderr)
            try:
                ans = term.choose(
                    'Apply this managed replacement?',
                    [
                        ('y', 'yes, apply this file'),
                        ('n', 'no, keep this file'),
                        ('a', 'apply this and all remaining files'),
                        ('q', 'quit and keep every remaining file'),
                    ],
                    default='n',
                    stream=sys.stderr,
                )
            except (EOFError, RuntimeError):
                ans = 'n'
            if ans.startswith('a'):
                accept_all = True
            elif ans.startswith('q'):
                item.merge_plan.action = MergeAction.NOOP
                item.merge_plan.rationale = 'user quit refresh-templates loop'
                # Mark the rest as NOOP too.
                _flag_remaining_noop(plans, item)
                return
            elif not ans.startswith('y'):
                item.merge_plan.action = MergeAction.NOOP
                item.merge_plan.rationale = 'user declined refresh-templates for this file'



def _flag_remaining_noop(plans: list[HostPlan], current_item: PlanItem) -> None:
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



def pick_hosts(
    signals: dict,
    *,
    connected: bool = False,
) -> dict[str, bool]:
    """Render the questionary checklist; return enabled-hosts mapping.

    Falls back to a plain stdin loop when `questionary` isn't installed,
    so the CLI still works in minimal environments.
    """
    try:
        import questionary
    except ImportError:
        return _stdin_pick(signals, connected=connected)

    from daecore.term._questionary import (
        CHECKLIST_INSTRUCTION,
        checklist_separator,
        checklist_style,
        checklist_title,
    )

    name_w = max(len(entry.title) for entry in HOST_INTEGRATIONS)
    choices: list = [
        questionary.Separator(
            checklist_separator('Agent hosts', 'user scope · every workspace'),
        ),
    ]
    for entry in HOST_INTEGRATIONS:
        label = checklist_title(
            entry.title,
            _SCOPE_TAG,
            entry.summary,
            name_width=name_w,
            meta_width=len(_SCOPE_TAG),
        )
        choices.append(questionary.Choice(
            label, value=entry.key, checked=signals[entry.key].detected,
        ))

    if not connected:
        term.header(
            'Set up Daecore',
            'choose agent hosts',
            stream=sys.stderr,
        )
    with term.suspend_live_output(stream=sys.stderr):
        picked = questionary.checkbox(
            'Select hosts to set up:',
            choices=choices,
            instruction=CHECKLIST_INSTRUCTION,
            style=checklist_style(),
        ).ask()
    if picked is None:
        raise KeyboardInterrupt
    return {h: (h in picked) for h in HOST_KEYS}



def _stdin_pick(
    signals: dict,
    *,
    connected: bool = False,
) -> dict[str, bool]:
    """Plain y/n fallback for when questionary (the TTY UI) isn't available."""
    if not connected:
        term.header('Set up Daecore', 'pick hosts', stream=sys.stderr)
    name_w = max(len(entry.title) for entry in HOST_INTEGRATIONS)
    enabled: dict[str, bool] = {}
    for entry in HOST_INTEGRATIONS:
        default_on = signals[entry.key].detected
        try:
            enabled[entry.key] = term.confirm(
                f'{entry.title:<{name_w}}  {_SCOPE_TAG}  {entry.summary}',
                default=default_on,
                stream=sys.stderr,
            )
        except (EOFError, RuntimeError):
            enabled[entry.key] = default_on
    return enabled



def print_plan_summary(
    plans: list[HostPlan],
    *,
    connected: bool = False,
) -> None:
    from daecore import term

    if not connected:
        term.header('Set up Daecore', 'plan', stream=sys.stdout)
    rows = []
    for host_plan in plans:
        if not host_plan.enabled:
            rows.append(('skip', host_plan.host, host_plan.skip_reason or 'disabled'))
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            rows.append((
                _PLAN_ACTION_STATUS.get(action, 'info'),
                _shorten_path(item.target_path),
                f'[{ACTION_SYMBOL[action]}] {item.merge_plan.rationale}',
            ))
    term.report(rows, stream=sys.stdout)



def print_apply_report(
    report,
    *,
    render_verdict: bool = True,
) -> None:
    from daecore import term

    if report.failed:
        term.report(
            [
                ('fail', _shorten_path(o.item.target_path), str(o.error))
                for o in report.outcomes if o.status == 'failed'
            ],
            stream=sys.stdout,
        )
    if render_verdict:
        term.summary(
            f'APPLY summary: written={report.written} '
            f'sidecars={report.sidecars} '
            f'noop={report.noop} failed={report.failed}',
            ok=not report.failed,
            stream=sys.stdout,
        )



def report_check(plans: list[HostPlan]) -> int:
    from daecore import term

    term.header('Set up Daecore', 'check', stream=sys.stdout)
    rows = []
    stale = 0
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            # An unplaced target is unresolved too: Daecore's entry is missing
            # until the user resolves what kept it out.
            if action in (MergeAction.CREATE, MergeAction.STALE_REFRESH,
                          MergeAction.MERGE_SECTION, MergeAction.MERGE_KEYS,
                          MergeAction.CUSTOMIZED, *UNPLACED_ACTIONS):
                stale += 1
                rows.append((
                    _CHECK_ACTION_STATUS.get(action, 'warn'),
                    _shorten_path(item.target_path),
                    f'[{ACTION_SYMBOL[action]}] {item.merge_plan.rationale}',
                ))
    if rows:
        term.report(rows, stream=sys.stdout)
    if stale:
        term.summary(
            f'{term.count(stale, "file")} {"needs" if stale == 1 else "need"} updating',
            ok=False,
            stream=sys.stdout,
        )
        term.fix_hint('daecore setup --refresh-templates', stream=sys.stdout)
        return 1
    term.summary('Agent connection files are current', stream=sys.stdout)
    return 0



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
