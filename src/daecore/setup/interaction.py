"""Setup host selection, approval prompts and human-readable results."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from daecore import term

from ._contracts import ResolvedSetupPlan, has_writes
from .hosts import HOST_INTEGRATIONS, HOST_KEYS
from .merge.types import UNPLACED_ACTIONS, MergeAction
from .plan import HostPlan, PlanItem
from .review import action_words

# What `setup --check` says about a file that is not current.
CHECK_STATES = {
    MergeAction.CREATE: 'missing',
    MergeAction.MERGE_SECTION: "Daecore's section is missing",
    MergeAction.MERGE_KEYS: "Daecore's entry is missing",
    MergeAction.STALE_REFRESH: 'out of date',
    MergeAction.CUSTOMIZED: 'edited by hand',
    MergeAction.ORPHAN_FILE_NO_MARKER: "not proven to be Daecore's",
    MergeAction.AWAITS_HOST_FILE: 'not created by the agent app yet',
}
_REFRESH = 'daecore setup --refresh-templates'
# Set in a merge plan's metadata on a file the person chose to keep at the refresh prompt.
KEPT = 'kept_by_choice'

# Width of the fixed scope tag column, so the description column lines up.
_SCOPE_TAG = 'user'



def approve_setup_plan(plan: ResolvedSetupPlan, *, flow=None) -> int | None:
    """Approve ``plan`` without changing its mutation policy: one question beneath its review.

    Returns ``None`` when approved, otherwise the command exit code: 2 when
    there is no terminal to ask on and no ``--yes``, 1 when the answer is no.
    The only permitted plan refinement is the standalone interactive refresh
    picker, which resolves explicit per-file approvals before apply. Install
    passes a plan already covered by its top-level approval and does not call
    this function.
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
        from daecore.approval import ApprovalStatus, approve_binary

        if flow is not None:
            flow.stage('approval', 'Approve')
        if not opts.yes:
            term.emit_line('', stream=sys.stderr)  # The question stands apart from the review above it.
        decision = approve_binary(prompt=_question(plan), assume_yes=opts.yes, dry_run=False, stream=sys.stderr)
        if not decision.approved:
            refused = decision.status is ApprovalStatus.REFUSED
            if refused:
                term.step('fail', 'Not approved', detail=decision.detail, stream=sys.stderr)
            # Nothing is written before approval: a no cancels, and no terminal to ask on does not finish.
            if flow is not None:
                if refused:
                    flow.finish('failed', title='Setup did not finish', detail='nothing changed')
                else:
                    flow.finish('interrupted', detail='nothing changed')
            else:
                term.cancelled('nothing changed', stream=sys.stderr)
            return 2 if refused else 1
        if flow is not None:
            flow.approval_granted(detail='approved by --yes' if opts.yes else 'you answered yes')
    elif flow is not None:
        flow.stage('approval', 'Approve')
        flow.approval_granted(detail='you chose each file')
    return None


def _question(plan: ResolvedSetupPlan) -> str:
    """Focused setup's one question, naming what it changes."""
    from .review import connection_review, joined

    opts = plan.options
    if opts.refresh_templates:
        return 'Refresh agent connections?'
    if opts.plan_file:
        return f'Apply {Path(opts.plan_file).name}?'
    agents = connection_review(plan, refresh_templates=False).agents
    return f'Connect {joined(agents)}?' if agents else 'Apply these changes?'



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
            term.step(
                'info',
                f'{action_words(item, refresh_templates=True)}: {_shorten_path(item.target_path)}',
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
                    'Change this file?',
                    [
                        ('y', 'yes, change this file'),
                        ('n', 'no, keep this file'),
                        ('a', 'change this and every remaining file'),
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
                _keep(item, 'user quit refresh-templates loop')
                # Mark the rest as NOOP too.
                _flag_remaining_noop(plans, item)
                return
            elif not ans.startswith('y'):
                _keep(item, 'user declined refresh-templates for this file')


def _keep(item: PlanItem, rationale: str) -> None:
    """Leave a file as it is because the person chose to; a file with nothing to change stays unmarked."""
    if item.merge_plan.action not in (MergeAction.NOOP, *UNPLACED_ACTIONS):
        item.merge_plan.metadata[KEPT] = True
    item.merge_plan.action = MergeAction.NOOP
    item.merge_plan.rationale = rationale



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
            _keep(item, 'user quit refresh-templates loop')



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



def show_failed_writes(report) -> None:
    """One row for each file setup could not write, with the reason."""
    from daecore import term

    if report.failed:
        term.report(
            [
                ('fail', _shorten_path(o.item.target_path), str(o.error))
                for o in report.outcomes if o.status == 'failed'
            ],
            stream=sys.stdout,
        )



def report_check(plans: list[HostPlan], *, flow) -> int:
    """``setup --check``: each agent file that is not current, in plain words, then what makes it current.
    Exits 1 when a file needs updating and 0 when every file is current."""
    from .review import start_once

    rows, fixes = [], []
    for host_plan in plans:
        if not host_plan.enabled:
            continue
        for item in host_plan.items:
            action = item.merge_plan.action
            if action is MergeAction.NOOP:
                continue
            rows.append((_shorten_path(item.target_path),
                         'no longer used' if item.retires is not None else CHECK_STATES[action]))
            # A refresh cannot clear a file Daecore cannot prove it owns, or one the agent app has not made.
            fix = (start_once(host_plan.host) if action is MergeAction.AWAITS_HOST_FILE
                   else f'move aside what Daecore cannot prove it owns, then run `{_REFRESH}`'
                   if action is MergeAction.ORPHAN_FILE_NO_MARKER else _REFRESH)
            if fix not in fixes:
                fixes.append(fix)
    if not rows:
        flow.finish('complete', title='Agent connection files are current')
        return 0
    for target, state in rows:
        term.step('warn', target, detail=state, persistent=True, stream=sys.stdout)
    flow.finish('failed', title=f'{term.count(len(rows), "file")} {"needs" if len(rows) == 1 else "need"} updating')
    for fix in fixes:
        term.fix_hint(fix, stream=sys.stdout)
    return 1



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
