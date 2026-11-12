"""What `daecore memory health` reports: memories that need an agent's
attention, and how saved memory is made up.

Every figure is a read-only look at the canonical store, plus the index's
citation support judgments. Population counts come from the exact-count owner
agents reach through ``fetch_stats``, so both read the same numbers. Each
section reads independently and says when it could not.
"""
from __future__ import annotations

from contextlib import closing, nullcontext
from datetime import UTC, datetime, timedelta

from daecore import exception_text
from daecore.request_deadline import ReadBudgetExceeded, check_read_budget, read_budget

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


@read_budget()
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
            'code_references': _section(lambda: _names(store, config)),
            'composition': _section(lambda: _composition(store, now)),
            'age': _section(lambda: _age(store, today)),
            'clients': _section(lambda: _creators(store, 'creator_client')),
            'models': _section(lambda: _creators(store, 'creator_model')),
            'changes': _section(lambda: _changes(store, today)),
        }


def report_complete(report: dict) -> bool:
    """Whether every section answered, including a section that does not apply."""
    return all(report[name]['state'] in _COMPLETE_STATES
               for name in ('citations', 'code_references', 'composition', 'age', 'clients', 'models', 'changes'))


def _section(read) -> dict:
    try:
        check_read_budget()
        result = read()
        check_read_budget()
        return {'state': 'available', **result}
    except _NotApplicable as exc:
        return {'state': 'not_applicable', 'reason': str(exc)}
    except ReadBudgetExceeded:
        return {'state': 'unavailable', 'error': 'the report reached its read deadline'}
    except Exception as exc:  # noqa: BLE001 - one unreadable section never hides the others
        return {'state': 'unavailable', 'error': exception_text.reason(exc)}


class _NotApplicable(Exception):
    """A section with nothing to read in this installation, which is not a failure."""


def _citations(store, config) -> dict:
    """Every visible citation needing rechecking, and each memory holding one."""
    from daecore.documents.excerpts import bounded_prefix
    from daecore.memory.citation_upkeep import read_citation_upkeep
    from daecore.storage.index import profiles

    if store is None:
        return {'counts': _empty_backlog(), 'memories': []}
    # The same index MCP health reads its support judgments from.
    profile = profiles.read_index_profile(config.index_path)
    if not profile.exists:
        # Support judgments live in the index; memory alone has none to read.
        raise _NotApplicable('no search index has been built yet')
    flagged = []  # worst first, as MCP health lists them
    counts = read_citation_upkeep(store, profile.resolved_index_path, config=config, flagged=flagged)
    memories = []
    for item in flagged:
        text = ' '.join(item['content'].split())
        opening = bounded_prefix(text, OPENING_CHARS)
        memories.append({'id': item['id'], 'status': item['status'],
                         'opening': opening if opening == text else opening.rstrip() + '…'})
    return {'counts': dict(counts), 'memories': memories}


def _empty_backlog() -> dict:
    return dict.fromkeys(('needs_rechecking', 'gone', 'changed', 'unresolved', 'moved', 'pending', 'current', 'checked'), 0)


def _names(store, config) -> dict:
    from daecore.daemon.trust import owned_daemon_start
    from daecore.retrieval.name_history import observation_epoch, read_names_upkeep
    from daecore.storage.index import profiles
    from daecore.time_utils import calendar

    if store is None:
        return {'flagged_memories': 0, 'recently_missing': 0, 'unchecked': 0, 'not_tracked': 0,
                'recently_missing_references': []}
    profile = profiles.read_index_profile(config.index_path)
    if not profile.exists:
        raise _NotApplicable('no search index has been built yet')
    owner = owned_daemon_start()
    recent = []
    totals = read_names_upkeep(store, profile.resolved_index_path, config=config,
                               boot_id=observation_epoch(*owner) if owner is not None else None, recent=recent)
    # The operator's view of each countdown: what is missing, and since when, the first
    # to flag first. Unknown, like the count, when the names cannot be read.
    return {**totals, 'recently_missing_references': None if totals['recently_missing'] is None else [
        {'id': record_id, 'reference': name, 'since': calendar().show(datetime.fromtimestamp(since, UTC))}
        for record_id, name, since in sorted(recent, key=lambda entry: (entry[2], entry[0], entry[1]))]}


def _composition(store, now) -> dict:
    """Saved memory by tier and use, imports by agent, and how much cites a source."""
    from daecore.memory.consent import consent_state
    from daecore.memory.store import empty_inventory_counts

    counts = (store.database.inventory_counts(consent=consent_state(), now=now)
              if store is not None else empty_inventory_counts())
    saved = counts['saved']
    cited = (_stats(store, {'where': {'id_prefix': ['mem_']}, 'reports': ['citations']})['citations']['cited']
             if store else 0)
    return {
        'saved': {key: saved[key] for key in ('current', 'long_term', 'short_term', 'active', 'dormant')},
        'imported': counts['imported']['usable'],
        'providers': [{'name': provider['name'], 'count': provider['usable']}
                      for provider in counts['providers'].values() if provider['usable']],
        'usable': counts['usable'],
        'cited': cited,
    }


def _age(store, today) -> dict:
    """Current saved memories by how long ago each was saved.

    Each bucket counts its own days, so a memory saved while the counts run
    can never make another bucket negative.
    """
    def count(low, high):
        if store is None:
            return 0
        # Saved `low` days ago through the day before `high` days ago; today is day 0.
        days = {'recorded_from': (today - timedelta(days=high - 1)).isoformat()} if high is not None else {}
        if low:
            days['recorded_to'] = (today - timedelta(days=low)).isoformat()
        return _stats(store, {'where': {'id_prefix': ['mem_'], **days}})['totals']['records']

    return {'buckets': [{'from_days': low, 'to_days': high, 'count': count(low, high)}
                        for low, high in zip((0, *AGE_BOUNDS), (*AGE_BOUNDS, None), strict=True)]}


def _creators(store, dimension: str) -> dict:
    """Current saved memories by the client that saved them, or the model that
    wrote them, as recorded; memories with none recorded stay apart."""
    if store is None:
        return {'counts': [], 'unknown': 0}
    buckets = _stats(store, {'where': {'id_prefix': ['mem_']}, 'group': [dimension]})['groups']['buckets']
    return {'counts': [{'name': bucket['key'][dimension], 'count': bucket['records']}
                       for bucket in buckets if bucket['key'][dimension] is not None],
            'unknown': sum(bucket['records'] for bucket in buckets if bucket['key'][dimension] is None)}


def _changes(store, today) -> dict:
    """Saved memories changed in the window, by kind of change; zero kinds are absent.

    Each kind counts the memories with that change inside the window; grouping
    one windowed count by kind would also count each matching memory's older
    changes, so a memory saved long ago and annotated today would read as saved.
    """
    from daecore.read_vocabulary import CONTRIBUTION_ACTIONS

    if store is None:
        return {'days': CHANGE_DAYS, 'actions': {}}
    window = {'from': (today - timedelta(days=CHANGE_DAYS - 1)).isoformat(), 'to': today.isoformat()}
    counts = {action: _stats(store, {'where': {'id_prefix': ['mem_'], 'state': 'all',
                                               'contributed_by': {**window, 'action': action}}})['totals']['records']
              for action in CONTRIBUTION_ACTIONS}
    return {'days': CHANGE_DAYS, 'actions': {action: count for action, count in counts.items() if count}}


def _stats(store, query) -> dict:
    """One exact count over saved memory, asked as an agent asks ``fetch_stats``."""
    import dataclasses

    from daecore.memory.consent import consent_state
    from daecore.server.reads.exact import compile_request, fetch_stats
    from daecore.server.scoping import CorpusWorkspaceSelection
    from daecore.time_utils import calendar
    from daecore.workspace.registry import load_registry_cached

    def policy_snapshot():
        return {'registry': dataclasses.asdict(load_registry_cached()), 'consent': consent_state()}

    def no_workspace(name):
        raise ValueError(f'memory health names no workspace: {name}')

    request = compile_request('fetch_stats', query, resolve_workspace=no_workspace, calendar=calendar())
    options = dict(searcher=None, memory_database=store.database, selection=CorpusWorkspaceSelection.pinned(),
                   policy_snapshot=policy_snapshot)
    result, cursor = None, None
    while True:
        check_read_budget()
        page = fetch_stats(request, **options, cursor=cursor)
        if not page['complete']:
            raise RuntimeError(page.get('reason') or 'the count did not finish')
        if result is None:
            result = page
        else:
            result['groups']['buckets'].extend(page['groups']['buckets'])
        cursor = page.get('cursor')
        if cursor is None:
            break
    result.pop('cursor', None)
    result.pop('_group_page', None)
    return result


__all__ = ['AGE_BOUNDS', 'CHANGE_DAYS', 'build_memory_health', 'report_complete']
