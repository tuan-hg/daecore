"""What `daecore memory health` reports: memories that need an agent's
attention, and how saved memory is made up.

Every figure is a read-only look at the canonical store, plus the index's
citation support judgments. Population counts come from the exact-count owner
agents reach through ``fetch_stats``, so both read the same numbers. Each
section reads independently and says when it could not.
"""
from __future__ import annotations

from contextlib import closing, nullcontext
from datetime import timedelta

from daecore import exception_text

MEMORY_HEALTH_SCHEMA_VERSION = 1
# Ages of saved memories in days since saving; each bucket ends where the next
# begins, and the last one holds everything older.
AGE_BOUNDS = (7, 30, 90)
# The recent-change window in days, today included.
CHANGE_DAYS = 7
# A worklist line quotes at most this much of a memory's opening, so an id,
# its reason and the opening fit one 80-column line.
OPENING_CHARS = 40
# A section in one of these states is a whole answer.
_COMPLETE_STATES = frozenset({'available', 'not_applicable'})


def build_memory_health(*, store=None) -> dict:
    """One report over one store; an unprovisioned store reads as empty memory.

    ``store`` is an open store to read instead of opening this account's
    store read-only; the caller keeps it open.
    """
    from daecore.config import load_config
    from daecore.memory.store import MemoryStore, StoreNotProvisionedError
    from daecore.time_utils import calendar, utc_now

    now = utc_now()
    config = load_config()
    owned = store is None
    if owned:
        try:
            store = MemoryStore(config, create=False, recovery_ro=True)
        except StoreNotProvisionedError:
            store = None
    today = calendar().wall(now).date()
    with closing(store) if owned and store is not None else nullcontext():
        return {
            'observed_at': calendar().show(now),
            'citations': _section(lambda: _citations(store, config)),
            'composition': _section(lambda: _composition(store, now)),
            'age': _section(lambda: _age(store, today)),
            'clients': _section(lambda: _creators(store, 'creator_client')),
            'models': _section(lambda: _creators(store, 'creator_model')),
            'changes': _section(lambda: _changes(store, today)),
        }


def report_complete(report: dict) -> bool:
    """Whether every section answered, including a section that does not apply."""
    return all(report[name]['state'] in _COMPLETE_STATES
               for name in ('citations', 'composition', 'age', 'clients', 'models', 'changes'))


def _section(read) -> dict:
    try:
        return {'state': 'available', **read()}
    except _NotApplicable as exc:
        return {'state': 'not_applicable', 'reason': str(exc)}
    except Exception as exc:  # noqa: BLE001 - one unreadable section never hides the others
        return {'state': 'unavailable', 'error': exception_text.reason(exc)}


class _NotApplicable(Exception):
    """A section with nothing to read in this installation, which is not a failure."""


def _citations(store, config) -> dict:
    """Every visible citation needing rechecking, and each memory holding one."""
    from daecore.documents.excerpts import bounded_prefix
    from daecore.memory.citation_upkeep import SUPPORT_PRIORITY, read_citation_upkeep
    from daecore.storage.index import profiles

    if store is None:
        return {'counts': _empty_backlog(), 'memories': []}
    # The same index MCP health reads its support judgments from.
    profile = profiles.read_index_profile(config.index_path)
    if not profile.exists:
        # Support judgments live in the index; memory alone has none to read.
        raise _NotApplicable('no search index has been built yet')
    flagged = []
    counts = read_citation_upkeep(store.backend, profile.resolved_index_path, flagged=flagged)
    flagged.sort(key=lambda item: (SUPPORT_PRIORITY.index(item['status']), item['id']))
    memories = []
    for item in flagged:
        text = ' '.join(item['content'].split())
        opening = bounded_prefix(text, OPENING_CHARS)
        memories.append({'id': item['id'], 'status': item['status'],
                         'opening': opening if opening == text else opening.rstrip() + '…'})
    return {'counts': dict(counts), 'memories': memories}


def _empty_backlog() -> dict:
    return dict.fromkeys(('needs_rechecking', 'gone', 'changed', 'moved', 'pending', 'current', 'checked'), 0)


def _composition(store, now) -> dict:
    """Saved memory by tier and use, imports by agent, and how much cites a source."""
    from daecore.memory.consent import consent_state
    from daecore.memory.store import empty_inventory_counts

    counts = (store.backend.inventory_counts(consent=consent_state(), now=now)
              if store is not None else empty_inventory_counts())
    saved = counts['saved']
    cited = _stats(store, {'id_prefix': ['mem_']}, include=('citations',))['citations']['cited'] if store else 0
    return {
        'saved': {key: saved[key] for key in ('current', 'long_term', 'short_term', 'active', 'dormant')},
        'imported': counts['imported']['usable'],
        'providers': [{'name': provider['name'], 'count': provider['usable']}
                      for provider in counts['providers'].values() if provider['usable']],
        'usable': counts['usable'],
        'cited': cited,
    }


def _age(store, today) -> dict:
    """Current saved memories by how long ago each was saved."""
    if store is None:
        return {'buckets': [{'from_days': low, 'to_days': high, 'count': 0}
                            for low, high in zip((0, *AGE_BOUNDS), (*AGE_BOUNDS, None), strict=True)]}
    total = _stats(store, {'id_prefix': ['mem_']})['totals']['records']
    # Saved within each bound, today included: a running total, then differences.
    within = [_stats(store, {'id_prefix': ['mem_'],
                             'recorded_from': (today - timedelta(days=days - 1)).isoformat()})['totals']['records']
              for days in AGE_BOUNDS]
    counts = [later - earlier for earlier, later in zip((0, *within), (*within, total), strict=True)]
    return {'buckets': [{'from_days': low, 'to_days': high, 'count': count}
                        for low, high, count in zip((0, *AGE_BOUNDS), (*AGE_BOUNDS, None), counts, strict=True)]}


def _creators(store, dimension: str) -> dict:
    """Current saved memories by the client that saved them, or the model that
    wrote them, as recorded; memories with none recorded stay apart."""
    if store is None:
        return {'counts': [], 'unknown': 0}
    buckets = _stats(store, {'id_prefix': ['mem_']}, group_by=(dimension,))['groups']['buckets']
    return {'counts': [{'name': bucket['key'][dimension], 'count': bucket['records']}
                       for bucket in buckets if bucket['key'][dimension] is not None],
            'unknown': sum(bucket['records'] for bucket in buckets if bucket['key'][dimension] is None)}


def _changes(store, today) -> dict:
    """Saved memories changed in the window, by kind of change; zero kinds are absent."""
    if store is None:
        return {'days': CHANGE_DAYS, 'actions': {}}
    window = {'from': (today - timedelta(days=CHANGE_DAYS - 1)).isoformat(), 'to': today.isoformat()}
    buckets = _stats(store, {'id_prefix': ['mem_'], 'state': 'all', 'contributed_by': window},
                     group_by=('contributor_action',))['groups']['buckets']
    return {'days': CHANGE_DAYS,
            'actions': {bucket['key']['contributor_action']: bucket['records'] for bucket in buckets
                        if bucket['records']}}


def _stats(store, raw_filters, *, group_by=(), include=()) -> dict:
    """One exact count over saved memory, as ``fetch_stats`` reads it for agents."""
    import dataclasses

    from daecore.memory.consent import consent_state
    from daecore.memory.filtering import compile_filters
    from daecore.server.reads.exact import compile_group_by, fetch_stats
    from daecore.server.scoping import CorpusWorkspaceSelection
    from daecore.time_utils import calendar
    from daecore.workspace.registry import load_registry_cached

    def policy_snapshot():
        return {'registry': dataclasses.asdict(load_registry_cached()), 'consent': consent_state()}

    def no_workspace(name):
        raise ValueError(f'memory health names no workspace: {name}')

    result = fetch_stats(
        compile_filters(raw_filters, resolve_workspace=no_workspace, calendar=calendar()),
        searcher=None, memory_backend=store.backend, selection=CorpusWorkspaceSelection.pinned(),
        policy_snapshot=policy_snapshot, group_by=compile_group_by(list(group_by)) if group_by else (),
        include=frozenset(include),
    )
    if not result['complete']:
        raise RuntimeError(result.get('reason') or 'the count did not finish')
    return result


__all__ = ['AGE_BOUNDS', 'CHANGE_DAYS', 'MEMORY_HEALTH_SCHEMA_VERSION', 'build_memory_health', 'report_complete']
