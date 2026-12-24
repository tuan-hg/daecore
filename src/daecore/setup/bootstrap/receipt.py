"""Setup's closing receipt: result rows, the logo, one verdict and next steps."""
from __future__ import annotations

import sys

from daecore import term
from daecore.setup.bootstrap.types import BLOCKED_BY_PREREQUISITE, BLOCKED_BY_READINESS
from daecore.setup.bootstrap.words import finished, step_name

UNFINISHED = 'Setup did not finish'
STARTUP_BLOCKED = 'The earlier uninstall keeps Daecore from starting again until setup finishes.'
# A step a person skipped, or one held back, did not run: neither is a fault.
_MARKS = {'failed': 'fail', 'blocked': 'skip', 'skipped': 'skip'}


def close_unchanged(flow) -> None:
    """Close a setup that stopped before it changed anything."""
    flow.finish('failed', title=UNFINISHED, detail='nothing changed')


def waits_on_another(step) -> bool:
    """Whether ``step`` never started because an earlier step did not finish: such steps share one row."""
    return step.status == 'blocked' and step.note.startswith((BLOCKED_BY_PREREQUISITE, BLOCKED_BY_READINESS))


def show_step(plan, step, *, stream=None) -> None:
    """Show one step's result: a quiet row when it passed, and otherwise its problem, which Setup's other rows call by
    the same name. A step that never started shares the ``Not started`` row, and one with nothing to do has none."""
    elapsed = term.fmt_secs(step.seconds) if step.seconds is not None else None
    if step.status != 'ok':
        if not waits_on_another(step):
            _show_problem(step, elapsed, stream)
    elif step.name in plan.shown_steps:
        term.step('ok', finished(step.name), elapsed=elapsed, persistent=True, stream=stream)


def _show_problem(step, elapsed: str | None, stream) -> None:
    detail, *beneath = (step.note or 'did not complete').split('\n')
    term.step(_MARKS.get(step.status, 'warn'), step_name(step.name), detail=detail, elapsed=elapsed, persistent=True,
              stream=stream)
    # A note of several lines, such as the final check's problems, keeps the rest beneath its row.
    for line in beneath:
        if line.startswith('fix: '):
            term.fix_hint(line.removeprefix('fix: '), stream=stream)
        else:
            term.paragraph(line, indent=4, copy=True, stream=stream)


def show_not_started(steps, *, stream=None) -> None:
    """Write the one row that names every step that never started because an earlier one did not finish."""
    if waiting := ', '.join(step_name(step.name) for step in steps if waits_on_another(step)):
        term.step('skip', 'Not started', detail=waiting, persistent=True, stream=stream)


def _ready(result) -> bool:
    return result.exit_code == 0 and result.readiness is not None and result.readiness.verified


def names_its_cause(result) -> bool:
    """Whether the receipt's own rows say why setup did not finish: a failed
    step that carries its cause. Otherwise the reported problems are shown
    with it."""
    return any(step.status == 'failed' and step.note for step in result.steps)


def completion_verdict(result) -> tuple[str, str, str | None]:
    """The closing state, title and detail of a setup: ready, set up in part
    (a requested skip or unfinished acceleration), or not finished."""
    readiness = result.readiness
    status = readiness.status if readiness is not None and result.exit_code == readiness.exit_code else 'failed'
    if _ready(result):
        # The rows above already say what searches use, and what the final check found.
        return status, 'Ready on this device', None
    detail = readiness.detail if readiness else 'readiness was not established'
    if status != 'partial' and names_its_cause(result):
        # The failed row already says why; the verdict says what happens to the rest.
        detail = 'Finished steps are kept, and the next setup continues from them.'
    if readiness is not None and readiness.startup_blocked:
        detail = f'{detail.rstrip(".")}. {STARTUP_BLOCKED}'
    return status, 'Set up in part' if status == 'partial' else UNFINISHED, detail


def close_flow(result, flow, *, stream=None) -> None:
    """Close setup's flow on every path: a ready setup shows the installed version, then one verdict."""
    from daecore import __version__

    status, title, detail = completion_verdict(result)
    if _ready(result):
        term.brand_panel(term.version(__version__), stream=stream)
    flow.finish(status, title=title, detail=detail)


def _next_steps(plan) -> list:
    """Only steps a person still has to take; optional extras stay in the docs."""
    if plan.existing_setup:
        setup = getattr(plan, 'setup', None)
        return ['Open a new agent session to load the configuration changes'] if setup and setup.write_count else []
    steps = (['Open a new session in your configured AI agent'] if plan.setup_hosts
             else [('Connect your MCP-compatible AI agent:', 'daecore setup --guide')])
    if not (plan.refresh is not None and plan.refresh.registry.workspaces):
        steps.append(('Add your first workspace:', 'daecore add <path>'))
    return steps


def render_completion(plan, result, *, home, started=None, stream=None) -> None:
    """Replay a setup that its own screen showed, which leaves nothing behind: the steps in a flow for ``home``, timed
    from ``started``, then the version beside the logo, one verdict and what comes next."""
    stream = stream or sys.stdout
    with term.lifecycle(f'Setting up {home}', stream=stream, started=started) as flow:
        for step in result.steps:
            show_step(plan, step, stream=stream)
        show_not_started(result.steps, stream=stream)
        close_flow(result, flow, stream=stream)
    show_what_next(plan, result, stream=stream)


def show_what_next(plan, result, *, stream=None) -> None:
    """Beneath the verdict: the steps a person takes next, or the command that repairs or finishes the setup."""
    if not _ready(result):
        if result.readiness and result.readiness.retry_command:
            term.fix_hint(result.readiness.retry_command, stream=stream or sys.stdout)
    elif steps := _next_steps(plan):
        term.next_steps(steps, stream=stream or sys.stdout)
