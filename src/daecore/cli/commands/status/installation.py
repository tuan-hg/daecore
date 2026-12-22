"""The Installation block: state, updates, backups, syncing and the device models run on."""
from __future__ import annotations

import time

from daecore import term
from daecore.cli.commands.status.models import compute_label
from daecore.cli.commands.status.state import (
    installation_state,
    refusal_rows,
    search_timeout_rows,
    state_problem,
    state_problem_rows,
    warming_rows,
)

# Command types whose last outcome the Installation block reports.
_LAST_UPDATE = 'daecore.cli.update'
_LAST_BACKUP = 'daecore.cli.store.backup'


def _when(recorded_at) -> str | None:
    from daecore.time_utils import parse_time

    moment = parse_time(recorded_at) if recorded_at else None
    return term.format_when(moment) if moment is not None else None


def _outcome_label(outcome: str) -> str:
    return 'outcome unknown' if outcome == 'unknown' else outcome.replace('_', ' ')


def _last_outcome(snapshot, operation_type: str, *, never: str, dot: str) -> str:
    entry = (snapshot.operations.get('last') or {}).get(operation_type)
    if entry is None:
        return never
    when = _when(entry.get('recorded_at'))
    return f'{when} {dot} {_outcome_label(entry["outcome"])}' if when else _outcome_label(entry['outcome'])


def _automatic_backup(snapshot) -> str:
    """The newest automatic checkpoint in the dated recovery inventory; "none" only once it was read."""
    from daecore.time_utils import parse_time

    artifacts = snapshot.resources.get('artifacts') or {}
    moments = [moment for item in artifacts.get('items') or ()
               if item.get('owner') == 'checkpoints' and item.get('role') == 'managed_backup'
               and (moment := parse_time(item.get('created_at'))) is not None]
    if moments:
        return term.format_when(max(moments))
    if artifacts.get('state') == 'available':
        return 'none yet'
    return 'not yet checked' if 'Not yet' in (artifacts.get('detail') or '') else 'unavailable'


def _update_problem_rows(problem):
    """Why the newest update did not commit, and its fix; a later successful update removes both."""
    if not problem:
        return ()
    return (('', problem['detail']), *((('', f"fix: {problem['repair']}"),) if problem.get('repair') else ()))


def _acceleration_rows(check):
    """Why automatic acceleration serves on the GPU or the CPU, and the fix when its timing is out of date."""
    if not check:
        return ()
    rows = []
    if check['reason']:
        rows.append(('', f"{'GPU' if check['kept'] == 'gpu' else 'CPU'} kept: {check['reason']}"))
    if check['recheck_due']:
        rows.append(('', f"GPU timing out of date: {check['recheck_due']}"))
    elif check['outcome'] == 'refused':
        rows.append(('', 'update the GPU driver to try the GPU again'))
    if check['pace_note']:
        rows.append(('', check['pace_note']))
    if check['fix']:
        rows.append(('', f"fix: {check['fix']}"))
    return tuple(rows)


def _old_folder_rows(old, dot, *, verbose: bool):
    """The folder the last move left, while it is still being removed or still holds files that were never Daecore's."""
    from daecore.cli.old_folder import describe_old_folder

    return (('old folder', describe_old_folder(old, dot, verbose=verbose)),) if old else ()


def _sync_label(snapshot, dot):
    """The saved automatic-sync setting, and whether it is in effect: the running service applies it within a
    tick, and a stopped one when it starts."""
    if snapshot.sync.error:
        return 'unavailable'
    if not snapshot.sync.automatic:
        return 'off'
    if snapshot.daemon.state != 'running':
        return f'on {dot} starts with Daecore'
    return 'on'


def _text(value) -> str:
    return value if isinstance(value, str) else ''


def _rebuild_heading(heading, dot) -> str:
    """What the indexing works on, such as a workspace and how much of it."""
    name, detail = (_text(part) for part in ((*heading, '', '')[:2] if isinstance(heading, list | tuple) else ('', '')))
    return f'{name} {dot} {detail}' if name and detail else name


def _rebuild_stage(rebuild, dot) -> str:
    """The step it is on, with its count against a known total or as a running tally."""
    stage = _text(rebuild.get('stage'))
    if not stage:
        return ''
    stage = stage[:1].lower() + stage[1:]
    done, total, tally = rebuild.get('done'), rebuild.get('total'), _text(rebuild.get('tally'))
    if type(done) is not int:
        return stage
    if type(total) is int and total > 0:
        return f'{stage} {done:,} of {total:,}'
    return f'{stage} {dot} {done:,} {tally}' if tally else stage


def _rebuild_label(rebuild, dot):
    """The background indexing as the live row shows it: what it works on, the phase with its count,
    the file it is on, and when it started; ``running`` until its first report."""
    reported = (_rebuild_heading(rebuild.get('heading'), dot), _rebuild_stage(rebuild, dot), _text(rebuild.get('place')))
    parts = [part for part in reported if part] or ['running']
    started = rebuild.get('started_at')
    if isinstance(started, int | float):
        parts.append(f'started {term.format_ago(time.time() - started)}')
    return f' {dot} '.join(parts)


def render_installation(snapshot, dot, *, verbose, stream):
    corpus = (snapshot.live_updates or {}).get('corpus') or {}
    rebuild = corpus.get('index_rebuild')
    problem = state_problem(snapshot)
    term.panel('Installation', [
        ('state', installation_state(snapshot, problem).replace('·', dot)),
        *state_problem_rows(snapshot, problem),
        *warming_rows(snapshot),
        *refusal_rows(snapshot),
        *search_timeout_rows(snapshot),
        ('last update', _last_outcome(snapshot, _LAST_UPDATE, never='none recorded', dot=dot)),
        *_update_problem_rows(snapshot.last_update),
        ('automatic backup', _automatic_backup(snapshot)),
        ('manual backup', _last_outcome(snapshot, _LAST_BACKUP, dot=dot,
                                        never=f'none yet {dot} daecore memory backup <path>')),
        ('automatic sync', _sync_label(snapshot, dot)),
        *((('workspace files', _rebuild_label(rebuild, dot)),) if isinstance(rebuild, dict) else ()),
        ('compute', compute_label(snapshot, dot)),
        *_acceleration_rows(snapshot.acceleration_check),
        *_old_folder_rows(snapshot.old_folder, dot, verbose=verbose),
    ], stream=stream)
