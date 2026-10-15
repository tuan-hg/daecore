"""Setup's closing receipt: result rows, one verdict, the wordmark and next steps."""
from __future__ import annotations

import sys

from daecore import term
from daecore.setup.bootstrap.types import STEP_LABELS

_PROBLEMS = {'advisory', 'unfinished', 'failed', 'blocked', 'skipped'}


def _ready(result) -> bool:
    return result.exit_code == 0 and result.readiness is not None and result.readiness.verified


def completion_verdict(plan, result, *, stream=None) -> tuple[str, str, str | None]:
    """The closing state, title and detail that every setup path shows."""
    readiness = result.readiness
    status = readiness.status if readiness is not None and result.exit_code == readiness.exit_code else 'failed'
    if not _ready(result):
        return status, 'Installation incomplete', readiness.detail if readiness else 'readiness was not established'
    doctor = next(step for step in result.steps if step.name == 'doctor')
    diagnosis = 'full diagnostics passed' if doctor.status == 'ok' else 'diagnostics completed with findings'
    profile = plan.accelerator.label or 'Execution profile'
    return status, 'Ready on this device', f'{profile} verified {term.glyph("·", stream)} {diagnosis}'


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
    """Close setup like every long command: result rows in the rail, one
    verdict, the wordmark (with the tagline on a device's first setup), then
    a Next block when a next step remains.

    The captured path already closed its rail with the same verdict. The
    wizard's progress screen leaves no rail behind, so its receipt replays the
    step results in one, timed from ``started``. ``home`` names the installed
    home in the rail's header; it defaults to the active Daecore home.
    """
    stream = stream or sys.stdout
    if not outcome_shown:
        status, title, detail = completion_verdict(plan, result, stream=stream)
        if home is None:
            from daecore.paths import home as active_home

            home = active_home()
        with term.lifecycle(f'Setting up {home}', stream=stream, started=started) as flow:
            for step in result.steps:
                problem = step.status in _PROBLEMS
                if step.name == 'doctor' and not problem:
                    continue  # the verdict below states the diagnosis
                term.step('fail' if step.status == 'failed' else 'warn' if problem else 'ok',
                          STEP_LABELS.get(step.name, step.name),
                          detail=(step.note or 'did not complete') if problem else None,
                          persistent=True, stream=stream)
            flow.finish(status, title=title, detail=detail)
    if not _ready(result):
        if result.readiness and result.readiness.retry_command:
            term.fix_hint(result.readiness.retry_command, stream=stream)
        return
    term.brand_banner(tagline=not plan.existing_setup, stream=stream)
    steps = _next_steps(plan)
    if steps:
        term.next_steps(steps, stream=stream)
