"""What needs attention, what is in progress and the closing line."""
from __future__ import annotations

from pathlib import Path

from daecore import term
from daecore.cli.commands.status.inventory import incomplete, only_interrupted
from daecore.cli.commands.status.state import state_problem, state_problem_rows
from daecore.status.problems import PROBLEMS


def _render_custody_refusal(refusal, stream, *, setup_repairs: bool = False) -> None:
    """Why control writes refuse a folder or file, where, and its one fix: setup
    makes a home your account owns private; anything else is a change by hand."""
    from daecore.private_files import custody_refusal

    if refusal is None:  # repaired since the snapshot
        return
    problem, remedy = custody_refusal(refusal)
    term.step('warn', problem, path=refusal.path,
              fix='daecore setup' if setup_repairs and refusal.kind == 'write' else remedy, stream=stream)


def _operation_name(value):
    from daecore.operations.registry import CLI_ENTRYPOINT_OPERATION_TYPES

    # A retired command's records keep its operation type; name it as it was typed.
    fallback = (value or 'unknown operation').removeprefix('daecore.internal.').removeprefix('daecore.cli.')
    return next((path for path, operations in CLI_ENTRYPOINT_OPERATION_TYPES.items()
                 if value in operations), fallback.replace('.', ' '))


def render_work(snapshot, stream):
    """The maintenance or command in progress, or why its records cannot be read."""
    maintenance, active = snapshot.maintenance, snapshot.operations.get('active')
    if 'control_unsafe' in snapshot.degradation:
        # Unreadable maintenance records, because others can change their folder or file.
        from daecore.daemon.maintenance.status import maintenance_custody_refusal

        _render_custody_refusal(maintenance_custody_refusal(), stream)
    elif maintenance.get('active'):
        term.panel('Work in progress', [
            ('Operation', _operation_name(maintenance.get('operation'))),
            ('Phase', str(maintenance.get('phase') or 'unknown').replace('_', ' ')),
            ('Recovery', 'needs attention' if maintenance.get('recovery_required') else 'owned by the running operation'),
        ], stream=stream)
        if maintenance.get('action'):
            term.step('warn', maintenance['action'], stream=stream)
    elif active and active['verified']:
        term.step('info', _operation_name(active['operation']), detail='in progress', stream=stream)
    elif active:
        term.step('warn', 'Operation state unavailable', stream=stream)


def render_settings(settings, stream):
    if settings.get('error'):
        # The reason opens with the file; the path gets its own line, as below.
        term.step('warn', 'Settings file invalid', detail=settings['error'].removeprefix(f"{settings['path']}: "),
                  path=settings['path'], fix='correct the file and save it', stream=stream)
    if settings.get('unknown_keys'):
        term.step('warn', 'Unknown settings ignored', detail=', '.join(settings['unknown_keys']),
                  path=settings['path'], fix='correct or remove them', stream=stream)


def _unexplained(snapshot) -> list[str]:
    """The listed problems no row above explains."""
    explained = {refusal['code'] for refusal in snapshot.daemon.read_refusals or ()}
    problem = state_problem(snapshot)
    if state_problem_rows(snapshot, problem):
        explained.add(problem)
    return [code for code in snapshot.degradation if code not in explained and not PROBLEMS[code].own_row]


def render_attention(snapshot, stream):
    """The listed problems no row above explains, each with its fix or together with Doctor, which explains them."""
    if 'home_unsafe' in snapshot.degradation:
        # Its own row, before setup as well: setup repairs a home your account owns.
        from daecore.private_files import control_refusal

        _render_custody_refusal(control_refusal(Path(snapshot.daecore_home)), stream, setup_repairs=True)
    if 'not_set_up' in snapshot.degradation:
        from _daecore_entry import NOT_SET_UP

        # Everything else follows from the missing setup; name the one prerequisite.
        term.step('warn', NOT_SET_UP, stream=stream)
        term.fix_hint('daecore setup', stream=stream)
        return
    others = [PROBLEMS[code] for code in _unexplained(snapshot)]
    for problem in others:
        if problem.fix is not None:
            term.step('warn', problem.words[:1].upper() + problem.words[1:], fix=problem.fix, stream=stream)
    for_doctor = [problem.words for problem in others if problem.doctor]
    if for_doctor:
        term.step('warn', 'Needs attention', detail='; '.join(for_doctor), stream=stream)
    if for_doctor or not only_interrupted(snapshot):
        term.fix_hint('daecore doctor', stream=stream)


def _total(number: int, one: str, many: str) -> str:
    return term.count(number, one, many) if number else f'no {many}'


def render_closing(snapshot, dot, stream):
    text = ('workspace total unavailable' if 'workspace_registry_unreadable' in snapshot.degradation
            else _total(len(snapshot.workspaces), 'workspace', 'workspaces'))
    counts = snapshot.inventory.get('memory', {}).get('data')
    if counts is not None:
        text += f" {dot} {_total(counts['usable'], 'usable memory', 'usable memories')}"
    if incomplete(snapshot):
        text += f' {dot} incomplete'
    term.summary(text, ok=None if snapshot.degradation or incomplete(snapshot) else True, stream=stream)
