"""What `daecore sync` says: each source's row on screen, the verdict, and the --json envelope."""
from __future__ import annotations

import sys

from daecore import exit_codes, term
from daecore.cli import machine
from daecore.sync.result import LaneResult, SyncResult

# A workspace lane's machine state, as a person reads it on a screen; --json keeps the state itself.
_SHOWN = {
    'missing': 'its folder is missing',
    'inaccessible': 'its folder cannot be read',
    'removing': 'its removal did not finish',
    'index-fault': 'its index needs a rebuild',
    'contract': 'its index needs a rebuild',
    'held': 'removing its missing files is on hold',
    'incomplete': 'some of its files could not be checked',
    'busy': 'its index stayed busy',
}
# Lanes that stand for one step of the catch-up rather than one source.
_STEP_LABELS = {
    'registry': 'Workspaces',
    'configuration': 'Settings',
    'native-discovery': 'Agent memory folders',
    'native-config': 'Agent memory',
    'native-disconnection': 'Agent memory',
}


def lanes_result(mode: str, lanes: list[LaneResult], *, success: str = 'sources are current') -> SyncResult:
    """The verdict on one catch-up. A source found but not connected counts neither way."""
    applicable = [lane for lane in lanes if lane.applicable]
    failed = [lane for lane in applicable if not lane.ok]
    if not failed:
        found = '; additional sources are available' if any(lane.next_action for lane in lanes) else ''
        # A found source has its own row, so the verdict names only what is current.
        return SyncResult(mode, exit_codes.OK, success + found, lanes=lanes, title='Sources are current',
                          note=checked(lanes))
    if len(failed) == len(applicable):
        return SyncResult(mode, exit_codes.FAILED, 'no applicable source synchronized', lanes=lanes,
                          repair=failed[0].repair, title='Sync did not finish', note='No source synced')
    return SyncResult(
        mode, exit_codes.PARTIAL, 'only some applicable sources synchronized', lanes=lanes, repair=failed[0].repair,
        title='Synced in part',
        note=f'{len(applicable) - len(failed)} of {term.count(len(applicable), "source")} synced')


def checked(lanes: list[LaneResult]) -> str:
    """What a catch-up looked at, as `daecore sources` counts it."""
    sources = [lane for lane in lanes if lane.applicable and lane.source_ref is not None]
    workspaces = sum(lane.family == 'corpus' for lane in sources)
    memory = len(sources) - workspaces
    parts = [term.count(workspaces, 'workspace')] if workspaces else []
    parts += [term.count(memory, 'agent memory source')] if memory else []
    return f' {term.glyph("·", sys.stdout)} '.join(parts) or 'No sources are connected'


def emit_json(result: SyncResult) -> int:
    from daecore.status.snapshot import LIVE_UPDATE_TIMES
    from daecore.time_utils import calendar, shown_times

    # The instants a sync result carries, shown in local time.
    payload = shown_times(result.payload(), (
        ('sources', '[]', 'last_reconciled_at'), *(('watcher', *path) for path in LIVE_UPDATE_TIMES),
    ), calendar())
    if result.ok:
        machine.emit_success(payload)
    else:
        machine.emit_error(result.error or result.summary, **payload)
    return result.exit_code


def attach_runtime_state(result: SyncResult) -> None:
    """Add one bounded post-operation snapshot to machine results."""
    try:
        from daecore.sync.snapshot import load_source_snapshot

        snapshot = load_source_snapshot()
    except Exception as exc:  # noqa: BLE001 - preserve the operation outcome
        result.source_state_error = term.reason(exc)
        return
    result.daemon_alive = snapshot.daemon_alive
    result.watcher = dict(snapshot.watcher)
    if result.policy_automatic is None:
        result.policy_automatic = snapshot.policy.automatic if snapshot.policy_readable else None
    if result.policy_source is None:
        result.policy_source = snapshot.policy.source
    result.source_state_error = snapshot.error


def show_result(result: SyncResult, flow) -> int:
    """Report each lane inside the command's ``flow``, then close it with the result."""
    _Screen(result, flow).show()
    return result.exit_code


class _Screen:
    def __init__(self, result: SyncResult, flow) -> None:
        self.result, self.flow = result, flow
        self.failure = 'fail' if result.exit_code == exit_codes.FAILED else 'warn'
        self._names: dict[tuple[str, str], str] | None = None
        self._fixes: set[str] = set()

    def show(self) -> None:
        for lane in self.result.lanes:
            self._lane(lane)
        self._problem()
        self._verdict()

    def _lane(self, lane: LaneResult) -> None:
        from daecore.memory.native_folders import leaving_note

        for warning in (*lane.warnings, *(leaving_note(path, at) for path, at in lane.leaving)):
            term.step('warn', self._label(lane), detail=warning, stream=sys.stdout)
        if not lane.ok:
            term.step(self.failure, self._label(lane), detail=_shown_detail(lane), stream=sys.stdout)
            # A refresh that failed inside sync showed its cause and fix above; a second fix would contradict it.
            if not _refresh_reported(lane):
                self._fix(lane.repair)
        elif lane.next_action:
            # A source found but not connected is a choice, not a fault: one row says how to connect it.
            term.step('info', self._label(lane), detail=f'found, not connected; `{lane.next_action}` connects it',
                      persistent=True, stream=sys.stdout)

    def _fix(self, command: str | None) -> None:
        """Several lanes often share one repair; it is shown once."""
        if command and command not in self._fixes:
            self._fixes.add(command)
            term.fix_hint(command, stream=sys.stdout)

    def _label(self, lane: LaneResult) -> str:
        """What a person calls what a lane synced: the name `daecore sources` shows, or the step."""
        if lane.source_ref is None:
            return _STEP_LABELS.get(lane.lane_id, 'Sources')
        if self._names is None:
            # The source list names lanes that print a row; it is read once, and only then.
            with term.loading('Reading sources', flow=self.flow):
                self._names = _names_as_sources_shows_them()
        key = ('corpus', lane.lane_id) if lane.family == 'corpus' else ('native', lane.source_ref)
        return self._names.get(key, lane.source_ref)

    def _problem(self) -> None:
        result = self.result
        if result.ok:
            return
        if result.title and result.error and not result.declined:
            # The problem shows once on its own row; the verdict then says what it means for the command.
            term.step(self.failure, result.problem or _sentence(result.summary), detail=result.error,
                      stream=sys.stdout)
        # The command's repair repeats a workspace's; one a failed refresh answered with its own fix stays unsaid.
        if result.repair not in {lane.repair for lane in result.lanes if _refresh_reported(lane)}:
            self._fix(result.repair)

    def _verdict(self) -> None:
        result = self.result
        if result.declined:
            self.flow.finish('skip', title=result.declined, detail=result.note or result.error)
        elif result.dry_run:
            self.flow.finish('complete', title='Preview only', detail=result.note or result.summary)
        elif result.title:
            self.flow.finish(_outcome(result.exit_code), title=result.title, detail=result.note)
        else:
            # Without a title, no row above has shown the error.
            error = None if result.error == result.summary else result.error
            self.flow.finish(_outcome(result.exit_code), title=_sentence(result.summary), detail=result.note or error)


def _outcome(exit_code: int) -> str:
    if exit_code == exit_codes.OK:
        return 'complete'
    return 'partial' if exit_code in (exit_codes.PARTIAL, exit_codes.DRIFT) else 'failed'


def _sentence(summary: str) -> str:
    return summary[:1].upper() + summary[1:]


def _refresh_reported(lane: LaneResult) -> bool:
    """Whether the refresh inside sync ended with a failure it has already shown, with its own fix."""
    return not lane.ok and lane.family == 'corpus' and lane.detail.startswith('catch-up publication exited')


def _shown_detail(lane: LaneResult) -> str:
    if lane.family != 'corpus':
        return lane.detail
    if _refresh_reported(lane):
        return 'indexing did not finish'
    return _SHOWN.get(lane.detail, lane.detail)


def _names_as_sources_shows_them() -> dict[tuple[str, str], str]:
    """Each source's name by what its lane knows of it; none when the sources cannot be read."""
    from daecore.cli.source_output import source_names
    from daecore.sync.snapshot import load_source_snapshot

    try:
        rows = [record.as_dict() for record in load_source_snapshot().sources]
    except Exception:  # noqa: BLE001 - a name falls back to the source's reference, never fails the sync
        return {}
    names = source_names(rows, term.glyph('·', sys.stdout))
    return {(row['kind'], row['source_id'] if row['kind'] == 'corpus' else row['source_ref']): names[row['source_id']]
            for row in rows}


__all__ = ['attach_runtime_state', 'checked', 'emit_json', 'lanes_result', 'show_result']
