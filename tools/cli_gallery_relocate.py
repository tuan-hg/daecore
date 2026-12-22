"""The gallery's screens for `daecore relocate`, rendered from fixtures like the rest of ``cli_gallery``."""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

from daecore import term

_RELOCATE_FROM, _RELOCATE_TO = Path(r'C:\Users\person\.daecore'), Path(r'D:\Daecore')


def _relocate_plan():
    from daecore.daemon.relocation.coordinator import RelocatePlan
    from daecore.disk_capacity import CapacityAssessment, VolumeCapacity

    return RelocatePlan(source=_RELOCATE_FROM, target=_RELOCATE_TO, allowed=True,
                        reason='target is local-only and available', action_hint='daecore status',
                        capacity=CapacityAssessment(volumes=(VolumeCapacity(Path('D:\\'), 6_980_000_000,
                                                                            872_000_000_000),)),
                        payload_bytes=6_870_000_000)


def _renamed_plan():
    """A move on the drive the home is on, which renames the folder."""
    from daecore.daemon.relocation.coordinator import RelocatePlan
    from daecore.disk_capacity import CapacityAssessment, VolumeCapacity

    return RelocatePlan(source=_RELOCATE_FROM, target=Path(r'C:\Daecore'), allowed=True,
                        reason='target is local-only and available', action_hint='daecore status',
                        capacity=CapacityAssessment(volumes=(VolumeCapacity(Path('C:\\'), 1_048_576,
                                                                            212_000_000_000),)),
                        payload_bytes=6_870_000_000, method='rename')


def _moved(plan, *, service='running', rename_refused=None):
    """A finished move under ``plan``; a refused rename is copied under a plan of its own."""
    from daecore.daemon.relocation.coordinator import RelocateResult

    moved = plan if rename_refused is None else replace(plan, method='copy')
    return RelocateResult(_RELOCATE_FROM, plan.target, moved=True, dry_run=False, activated=True,
                          service=service, plan=moved, detail='', rename_refused=rename_refused)


def _relocated(plan, result, *, old, connections=()):
    """`daecore relocate D:\\Daecore --yes` whose move is recorded: the plan, then the four-part result."""
    from daecore.cli.commands.relocate import _approve, _finish, _render_plan

    with term.lifecycle(f'Moving Daecore to {plan.target}', stream=sys.stdout,
                        verdicts={'failed': 'Move did not finish'}) as flow:
        _render_plan(plan, stream=sys.stdout)
        _approve(plan, flow, assume_yes=True)
        with term.task("Moving Daecore's home", stream=sys.stdout) as task:
            task.stop('ok')
        _finish(result, connections=connections, connections_error=None,
                old=None if old is None else {'path': str(_RELOCATE_FROM), 'moved_to': str(plan.target),
                                              'payload_bytes': 6_870_000_000, 'more': False, **old},
                flow=flow)


def relocate():
    """A move to another drive: the service restarts and the old copy is already gone."""
    plan = _relocate_plan()
    _relocated(plan, _moved(plan), old={'removed': True, 'waiting': None, 'left': []})


def relocate_waiting():
    """A move whose old copy waits on a file in use, with an agent app entry someone edited by hand."""
    plan = _relocate_plan()
    _relocated(plan, _moved(plan), old={'removed': False, 'waiting': 'a file is open in another program', 'left': []},
               connections=(Path(r'C:\Users\person\.codex\config.toml'),))


def relocate_renamed():
    """`daecore relocate C:\\Daecore --yes` on the home's drive: the folder is renamed, so nothing is left behind."""
    plan = _renamed_plan()
    _relocated(plan, _moved(plan), old=None)


def relocate_rename_refused():
    """A rename refused because a program held a file in the home open: Daecore copied the home instead."""
    plan = _renamed_plan()
    _relocated(plan, _moved(plan, rename_refused='The process cannot access the file because it is being used by another process'),
               old={'removed': False, 'waiting': None, 'left': []})


def relocate_restart_failed():
    """A recorded move whose service did not start at the new folder: the command fails and names the fix."""
    plan = _relocate_plan()
    _relocated(plan, _moved(plan, service='failed'), old={'removed': True, 'waiting': None, 'left': []})


def relocate_refused():
    """`daecore relocate E:\\Daecore` on a USB drive: refused before anything is copied."""
    from daecore.cli.commands.relocate import _refused

    plan = replace(_relocate_plan(), allowed=False, target=Path(r'E:\Daecore'),
                   reason='the target is not on a fixed local drive: E:\\ is a drive attached over USB',
                   action_hint='Choose a folder on a fixed local drive: Daecore stops working whenever its drive '
                               'is unplugged.')
    with term.lifecycle(f'Moving Daecore to {plan.target}', stream=sys.stdout,
                        verdicts={'failed': 'Move did not finish'}) as flow:
        _refused(plan, flow)


def relocate_preview():
    """`daecore relocate D:\\Daecore --dry-run`: the plan, and nothing moved."""
    from daecore.cli.commands.relocate import _preview

    with term.lifecycle(f'Moving Daecore to {_RELOCATE_TO}', stream=sys.stdout,
                        verdicts={'failed': 'Move did not finish'}) as flow:
        _preview(_relocate_plan(), flow)
