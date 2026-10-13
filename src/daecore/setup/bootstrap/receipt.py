"""One concise completion receipt, derived from actual installation results."""
from __future__ import annotations

import sys

from daecore import term
from daecore.setup.bootstrap.types import STEP_LABELS


def render_completion(plan, result, *, outcome_shown=False, stream=None):
    stream = stream or sys.stdout
    ready = result.exit_code == 0 and result.readiness is not None and result.readiness.verified
    repeat = plan.existing_setup
    if ready and not outcome_shown:
        term.step('ok', 'Ready on this computer', persistent=True, stream=stream)
    elif not ready and not outcome_shown:
        term.step('warn' if result.exit_code == 4 else 'fail', 'Installation incomplete',
                  detail=result.readiness.detail if result.readiness else 'Readiness was not established',
                  persistent=True, stream=stream)
    for step in result.steps:
        if step.status in {'advisory', 'unfinished', 'failed', 'blocked', 'skipped'}:
            term.step('fail' if step.status == 'failed' else 'warn', STEP_LABELS.get(step.name, step.name),
                      detail=step.note or 'did not complete', persistent=True, stream=stream)
    if not ready:
        if result.readiness and result.readiness.retry_command:
            term.fix_hint(result.readiness.retry_command, stream=stream)
        return
    doctor = next(step for step in result.steps if step.name == 'doctor')
    diagnosis = 'Full diagnostics passed' if doctor.status == 'ok' else 'Diagnostics completed with findings'
    term.paragraph(f'{plan.accelerator.label or "Execution profile"} verified {term.glyph("·", stream)} {diagnosis}',
                   indent=4, stream=stream)
    from daecore.setup.bootstrap.native_memory import source_groups
    count = len(source_groups(plan.native_memory.selected))
    if count:
        term.paragraph(f'{count} agent-memory source{"s" if count != 1 else ""} connected', indent=4, stream=stream)
    term.brand_banner(stream=stream)
    term.paragraph(term.style('Continue with your agents' if repeat else 'Start using Daecore', 'bold', stream=stream), indent=2, stream=stream, styled=True)
    if plan.setup_hosts:
        term.paragraph('Open a new agent session to load configuration changes.' if repeat
                       else 'Open a new session in your configured AI agent.', indent=4, stream=stream)
        term.paragraph('To connect another MCP-compatible agent:', indent=4, stream=stream)
    else:
        term.paragraph('Connect your MCP-compatible AI agent:', indent=4, stream=stream)
    term.paragraph(term.style('daecore setup --guide', 'cyan', stream=stream), indent=6, stream=stream, styled=True)
    if repeat:
        return
    term.paragraph('', stream=stream)
    existing = plan.refresh is not None and bool(plan.refresh.registry.workspaces)
    title = 'Add another workspace' if existing else 'To get started, add your first workspace'
    term.paragraph(term.style(title, 'bold', stream=stream), indent=2, stream=stream, styled=True)
    term.paragraph(term.style('daecore add "PATH"', 'cyan', stream=stream), indent=4, stream=stream, styled=True)
    term.paragraph('Or run daecore add from your workspace folder.', indent=4, stream=stream)
    term.paragraph('Agents can already save and recall memories without workspace files.', indent=4, stream=stream)
