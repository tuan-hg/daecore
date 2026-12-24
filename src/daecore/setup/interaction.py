"""Focused setup's questions: which agents to connect, whether to change their files, and what a check found."""
from __future__ import annotations

import os
import sys
from itertools import dropwhile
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

# A file with one of these actions is not written, so there is nothing to ask about it.
_UNWRITTEN = (MergeAction.NOOP, *UNPLACED_ACTIONS)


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

    from daecore.approval import (
        ApprovalDecision,
        ApprovalStatus,
        approve_binary,
        ask,
        close_unapproved,
    )

    per_file = opts.refresh_templates and opts.prompt_on_tty

    def decide():
        if per_file and has_writes(plans):
            approve_replacements(plans)
            if has_writes(plans):
                return ApprovalDecision(ApprovalStatus.APPROVED, 'you chose each file')
        return approve_binary(prompt=_question(plan), assume_yes=opts.yes, dry_run=False, stream=sys.stderr)

    decision = ask(flow, decide, step='Approve', stream=sys.stderr)
    if decision.approved:
        return None
    # Nothing is written before approval: a no cancels, and no terminal to ask on does not finish.
    if flow is not None:
        close_unapproved(flow, decision, title='Setup did not finish', unchanged='nothing changed')
    else:
        term.cancelled('nothing changed', stream=sys.stderr)
    return 2 if decision.status is ApprovalStatus.REFUSED else 1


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
    """Ask about each file that `--refresh-templates` would change.

    A file the person keeps becomes a NOOP in the plan itself, so read the plan only after this returns."""
    items = [item for host_plan in plans if host_plan.enabled for item in host_plan.items]
    for item in [item for item in items if item.merge_plan.action not in _UNWRITTEN]:
        answer = _ask_about(item)
        if answer == 'all':
            return
        if answer == 'quit':
            _keep_from(item, items)
            return
        if answer == 'no':
            _keep(item, 'user declined refresh-templates for this file')


def _keep_from(first: PlanItem, items: list[PlanItem]) -> None:
    """Leave ``first`` and every file after it as they are."""
    for item in dropwhile(lambda item: item is not first, items):
        _keep(item, 'user quit refresh-templates loop')


def _ask_about(item: PlanItem) -> str:
    """Show what one file would change and return the answer; without a terminal the file stays."""
    term.step('info', f'{action_words(item, refresh_templates=True)}: {_shorten_path(item.target_path)}',
              stream=sys.stderr)
    if item.merge_plan.diff_preview:
        lines = item.merge_plan.diff_preview.splitlines()[:30]
        term.block('\n'.join(['  diff (first 30 lines)', *(f'    {line}' for line in lines)]), stream=sys.stderr)
    answers = {'y': 'yes', 'n': 'no', 'a': 'all', 'q': 'quit'}
    try:
        return answers[term.choose('Change this file?', [
            ('y', 'yes, change this file'),
            ('n', 'no, keep this file'),
            ('a', 'change this and every remaining file'),
            ('q', 'quit and keep every remaining file'),
        ], default='n', stream=sys.stderr)]
    except (EOFError, RuntimeError):
        return 'no'


def _keep(item: PlanItem, rationale: str) -> None:
    """Leave a file as it is because the person chose to; a file with nothing to change stays unmarked."""
    if item.merge_plan.action not in _UNWRITTEN:
        item.merge_plan.metadata[KEPT] = True
    item.merge_plan.action = MergeAction.NOOP
    item.merge_plan.rationale = rationale


def pick_hosts(signals: dict, *, connected: bool = False) -> dict[str, bool]:
    """Ask which agents to connect, with those found on this computer ticked. ``connected`` continues a screen that
    already has its title."""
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

    names = max(len(entry.title) for entry in HOST_INTEGRATIONS)
    choices: list = [questionary.Separator(checklist_separator('Agents', 'connected for every workspace'))]
    choices.extend(
        questionary.Choice(checklist_title(entry.title, entry.summary, name_width=names), value=entry.key,
                           checked=signals[entry.key].detected)
        for entry in HOST_INTEGRATIONS)
    if not connected:
        term.header('Set up Daecore', 'choose agents', stream=sys.stderr)
    with term.suspend_live_output(stream=sys.stderr):
        picked = questionary.checkbox('Which agents should use Daecore?', choices=choices,
                                      instruction=CHECKLIST_INSTRUCTION, style=checklist_style()).ask()
    if picked is None:
        raise KeyboardInterrupt
    return {host: host in picked for host in HOST_KEYS}


def _stdin_pick(signals: dict, *, connected: bool = False) -> dict[str, bool]:
    """Ask about one agent after the other, where the checklist cannot be drawn."""
    if not connected:
        term.header('Set up Daecore', 'choose agents', stream=sys.stderr)
    names = max(len(entry.title) for entry in HOST_INTEGRATIONS)
    enabled: dict[str, bool] = {}
    for entry in HOST_INTEGRATIONS:
        found = signals[entry.key].detected
        try:
            enabled[entry.key] = term.confirm(f'{entry.title:<{names}}  {entry.summary}', default=found,
                                              stream=sys.stderr)
        except (EOFError, RuntimeError):
            enabled[entry.key] = found
    return enabled


def show_failed_writes(report) -> None:
    """One row for each file setup could not write, with the reason."""
    for outcome in report.outcomes if report.failed else ():
        if outcome.status == 'failed':
            term.step('fail', _shorten_path(outcome.item.target_path), detail=str(outcome.error), stream=sys.stdout)


def _outdated(plans: list[HostPlan]) -> list[tuple[str, str, str]]:
    """Each agent file that is not current: its path, what is wrong and what makes it current."""
    found = [(host_plan.host, item, item.merge_plan.action) for host_plan in plans if host_plan.enabled
             for item in host_plan.items if item.merge_plan.action is not MergeAction.NOOP]
    return [(_shorten_path(item.target_path), 'no longer used' if item.retires is not None else CHECK_STATES[action],
             _check_fix(host, action)) for host, item, action in found]


def _check_fix(host: str, action: MergeAction) -> str:
    """A refresh cannot clear a file Daecore cannot prove it owns, or one the agent app has not made."""
    from .review import start_once

    if action is MergeAction.AWAITS_HOST_FILE:
        return start_once(host)
    if action is MergeAction.ORPHAN_FILE_NO_MARKER:
        return f'move aside what Daecore cannot prove it owns, then run `{_REFRESH}`'
    return _REFRESH


def report_check(plans: list[HostPlan], *, flow, blocked: bool = False) -> int:
    """``setup --check``: each agent file that is not current, in plain words, then what makes it current.
    Exits 1 when a file needs updating and 0 when every file is current.

    ``blocked`` says an uninstall keeps Daecore from starting, which the caller has named. Only full setup
    lifts it, and a refresh is refused until then, so full setup is the one fix and the check exits 1."""
    rows = _outdated(plans)
    if not rows and not blocked:
        flow.finish('complete', title='Agent connection files are current')
        return 0
    for target, state, _fix in rows:
        term.step('warn', target, detail=state, persistent=True, stream=sys.stdout)
    needs = 'needs' if len(rows) == 1 else 'need'
    flow.finish('failed', title='Daecore cannot start until setup finishes' if blocked
                else f'{term.count(len(rows), "file")} {needs} updating')
    for fix in ['daecore setup'] if blocked else dict.fromkeys(fix for _target, _state, fix in rows):
        term.fix_hint(fix, stream=sys.stdout)
    return 1


def _shorten_path(path: Path) -> str:
    """``path`` from the current folder or from the home folder when it is inside one, else whole."""
    for base, prefix in ((Path.cwd(), ''), (Path.home(), '~/')):
        if path.is_relative_to(base):
            return prefix + str(path.relative_to(base)).replace(os.sep, '/')
    return str(path)
