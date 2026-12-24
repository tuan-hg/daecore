"""What the Installation block says about the service: its state, why it needs attention and the fix."""
from __future__ import annotations

from daecore.status.problems import PROBLEMS


def refused(daemon, *scopes):
    """Whether the running service refuses calls in one of these scopes, such as every read."""
    return any(refusal['refuses'] in scopes for refusal in daemon.read_refusals or ())


def refusal_rows(snapshot):
    """Why the service refuses its tools, and the fix for each."""
    if snapshot.daemon.state != 'running':
        return ()
    return tuple(row for refusal in snapshot.daemon.read_refusals or ()
                 for row in (('', refusal['reason']), ('', f"fix: {refusal['fix']}")))


def _recall_state(daemon):
    phase = (daemon.readiness or {}).get('phase')
    # A service that lists its refusals says when a failed warm-up still stands.
    if refused(daemon, 'search') if daemon.read_refusals is not None else phase == 'failed':
        return 'unavailable'
    if (daemon.search_timeouts or {}).get('repeating') is True:
        return 'timing out'
    if daemon.recall_ready is True:
        return 'ready'
    if phase in {'pending', 'warming'} or daemon.recall_ready is False:
        return 'warming'
    return 'unknown'


def search_timeout_rows(snapshot):
    """Why recall reads as timing out: the searches that ran out of time, and the step that used most of it."""
    from daecore.observability.rolling import describe_search_timeouts

    timeouts = snapshot.daemon.search_timeouts or {}
    if snapshot.daemon.state == 'running' and timeouts.get('repeating') is True:
        return (('', describe_search_timeouts(timeouts)), ('', 'fix: daecore doctor'))
    return ()


def warming_rows(snapshot):
    """Why recall is still warming, such as a model waiting for free memory."""
    readiness = snapshot.daemon.readiness or {}
    if (snapshot.daemon.state == 'running' and readiness.get('phase') in {'pending', 'warming'}
            and readiness.get('detail')):
        return (('Warming', readiness['detail']),)
    return ()


def state_problem(snapshot) -> str | None:
    """The listed problem the state row names, unless a plainer state such as disabled or draining comes first."""
    found, scope, daemon = snapshot.degradation, snapshot.workspace, snapshot.daemon
    if 'startup_blocked' in found:
        return 'startup_blocked'
    if scope.user_disabled or scope.user_sentinel_state != 'enabled':
        return None
    for code in ('runtime_state_unreadable', 'runtime_pointer_broken', 'runtime_ownership_unresolved'):
        if code in found:
            return code
    plainer = snapshot.runtime.state in {'draining', 'starting', 'down'} or daemon.locked
    if plainer or refused(daemon, 'all', 'reads'):
        return None
    return 'setup_unfinished' if 'setup_unfinished' in found else None


def state_problem_rows(snapshot, code):
    """Beneath the state row: why it needs attention and the fix, where Doctor would not name them."""
    if code == 'startup_blocked':
        return (('', snapshot.startup_block['detail']),)
    if code is None or PROBLEMS[code].fix is None:
        return ()
    return ('', PROBLEMS[code].words), ('', f'fix: {PROBLEMS[code].fix}')


def _running_state(snapshot) -> str:
    if snapshot.runtime.state == 'down':
        return 'service running · runtime down'
    if refused(snapshot.daemon, 'all'):
        return 'online · memory unavailable'
    if refused(snapshot.daemon, 'reads'):
        return 'online · reads refused'
    return f'online · recall {_recall_state(snapshot.daemon)}'


def installation_state(snapshot, problem):
    daemon, scope = snapshot.daemon, snapshot.workspace
    # Only a listed problem needs attention, so this row and the closing mark always agree.
    if problem is not None:
        return f'needs attention · {PROBLEMS[problem].state}'
    if scope.user_disabled:
        return 'disabled'
    if scope.user_sentinel_state != 'enabled':
        return 'scope unavailable'
    if snapshot.runtime.state in {'draining', 'starting'}:
        return snapshot.runtime.state
    if daemon.locked:
        return 'locked · memory unavailable'
    return _running_state(snapshot) if daemon.state == 'running' else daemon.state.replace('_', ' ')
