"""Setup's closing receipt: result rows, the logo, one verdict and next steps."""
from __future__ import annotations

import sys

from daecore import term
from daecore.setup.bootstrap.types import BLOCKED_BY_PREREQUISITE, BLOCKED_BY_READINESS, STEP_LABELS

_PROBLEMS = {'advisory', 'unfinished', 'failed', 'blocked', 'skipped'}
UNFINISHED = 'Setup did not finish'


def close_unchanged(flow) -> None:
    """Close a setup that stopped before it changed anything."""
    flow.finish('failed', title=UNFINISHED, detail='nothing changed')


def waits_on_another(step) -> bool:
    """Whether ``step`` never started because an earlier step did not finish: such steps share one row."""
    return step.status == 'blocked' and step.note.startswith((BLOCKED_BY_PREREQUISITE, BLOCKED_BY_READINESS))


def step_row(step) -> tuple[str, str, str | None, tuple[str, ...]] | None:
    """How setup shows one step's result: ``(status, label, detail, beneath)``, or None for a clean diagnosis
    and for a step that joins the ``Not started`` row. A step held back for another reason keeps its own row.
    A note of several lines, such as the final check's problems, keeps its first line beside the label and the
    rest beneath it."""
    problem = step.status in _PROBLEMS
    if (step.name == 'doctor' and not problem) or waits_on_another(step):
        return None
    # A step a person skipped, or one held back, did not run: neither is a fault.
    mark = 'skip' if step.status in {'blocked', 'skipped'} else 'warn' if problem else 'ok'
    detail, *beneath = (step.note or 'did not complete').split('\n') if problem else (None,)
    return 'fail' if step.status == 'failed' else mark, STEP_LABELS.get(step.name, step.name), detail, tuple(beneath)


def show_step_row(row, *, stream=None) -> None:
    """Write one :func:`step_row`: the row, then each line beneath it, a fix on its own ``fix:`` line."""
    status, label, detail, beneath = row
    term.step(status, label, detail=detail, persistent=True, stream=stream)
    for line in beneath:
        if line.startswith('fix: '):
            term.fix_hint(line.removeprefix('fix: '), stream=stream)
        else:
            term.paragraph(line, indent=4, copy=True, stream=stream)


def show_not_started(steps, *, stream=None) -> None:
    """Write the one row that names every step that never started because an earlier one did not finish."""
    if waiting := ', '.join(STEP_LABELS.get(step.name, step.name) for step in steps if waits_on_another(step)):
        term.step('skip', 'Not started', detail=waiting, persistent=True, stream=stream)


def _ready(result) -> bool:
    return result.exit_code == 0 and result.readiness is not None and result.readiness.verified


def names_its_cause(result) -> bool:
    """Whether the receipt's own rows say why setup did not finish: a failed
    step that carries its cause. Otherwise the reported problems are shown
    with it."""
    return any(step.status == 'failed' and step.note for step in result.steps)


def completion_verdict(plan, result, *, stream=None) -> tuple[str, str, str | None]:
    """The closing state, title and detail of a setup: ready, set up in part
    (a requested skip or unfinished acceleration), or not finished."""
    readiness = result.readiness
    status = readiness.status if readiness is not None and result.exit_code == readiness.exit_code else 'failed'
    if not _ready(result):
        detail = readiness.detail if readiness else 'readiness was not established'
        if status == 'partial':
            return status, 'Set up in part', detail
        if names_its_cause(result):
            # The failed row already says why; the verdict says what happens to the rest.
            detail = 'Finished steps are kept, and the next setup continues from them.'
        return status, UNFINISHED, detail
    doctor = next(step for step in result.steps if step.name == 'doctor')
    diagnosis = 'full diagnostics passed' if doctor.status == 'ok' else 'diagnostics completed with findings'
    return status, 'Ready on this device', f'{_settled_profile()} verified {term.glyph("·", stream)} {diagnosis}'


def _settled_profile() -> str:
    """The profile setup left serving, which a GPU timing can make the CPU whatever the plan named."""
    from daecore.inference import profile as execution_profile

    try:
        return execution_profile.active_profile().profile.label or 'Execution profile'
    except (OSError, ValueError):
        return 'Execution profile'


def close_flow(plan, result, flow, *, stream=None) -> None:
    """Close setup's flow on every path: a ready setup shows the installed
    version, then one verdict. Under the logo the verdict stands alone;
    captured output keeps the diagnosis beneath the verdict."""
    from daecore import __version__

    status, title, detail = completion_verdict(plan, result, stream=stream)
    if _ready(result) and term.brand_panel(term.version(__version__), tagline=not plan.existing_setup,
                                           stream=stream):
        detail = None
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


def render_completion(plan, result, *, outcome_shown=False, started=None, stream=None, home=None):
    """Close setup like every long command: result rows in the flow, the
    version beside the logo (with the tagline on a device's first setup),
    one verdict, then a Next block when a next step remains.

    The captured path already closed its flow with the same verdict. The
    wizard's progress screen leaves no flow behind, so its receipt replays the
    step results in one, timed from ``started``. Steps that never started
    because an earlier one failed share one row; a step held back for another
    reason, such as uninstall recovery, keeps its own. ``home`` names the installed
    home in the flow's header; it defaults to the active Daecore home.
    """
    stream = stream or sys.stdout
    if not outcome_shown:
        if home is None:
            from daecore.paths import home as active_home

            home = active_home()
        with term.lifecycle(f'Setting up {home}', stream=stream, started=started) as flow:
            for step in result.steps:
                if row := step_row(step):
                    show_step_row(row, stream=stream)
            show_not_started(result.steps, stream=stream)
            close_flow(plan, result, flow, stream=stream)
    if not _ready(result):
        if result.readiness and result.readiness.retry_command:
            term.fix_hint(result.readiness.retry_command, stream=stream)
        return
    steps = _next_steps(plan)
    if steps:
        term.next_steps(steps, stream=stream)
