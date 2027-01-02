"""Names evidence reaches every served view without changing result selection."""
import json
from contextlib import closing
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import ANY

import pytest

from daecore.memory import index_projection
from daecore.memory.code_references import limits
from daecore.memory.code_references.results import ABSENCE_SECONDS
from daecore.memory.code_references.targets import outside_every_root, root_parts, target_key
from daecore.storage.index import connections
from daecore.time_utils import utc_now
from daecore.workspace.registry import Registry, load_registry
from tests._helpers.evidence_ids import shown
from tests._helpers.name_rounds import publish_round
from tests._helpers.replies import rendered
from tests._helpers.workspace_registry import save_registry
from tests.server.test_memory_read_facts import _views
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('index_and_store_write_authority')


# Health's code reference block from a published check, with nothing flagged, awaiting a check or inconclusive:
# the flagged count always, and each other count only when it is not zero.
QUIET = {'flagged_memories': 0, 'published_at': ANY}


NEVER_RETURNED = {'last_returned_by_recall': None, 'times_returned_by_recall': 0, 'distinct_returns': 0}


def missing(count):
    """A listing's count of a memory's missing names; one test below pins the date it carries."""
    return {'missing': count, 'since': ANY}


def remember(served, text, *, project=True):
    _, base, store = served
    record = store.remember(text, now=utc_now() - timedelta(days=3)).record
    if project:
        with closing(connections.open_db(base)) as conn:
            index_projection.project_record(conn, record, [1., 0., 0.])
            conn.commit()
    return record


def observe(served, *, present=False, age=0, unchecked=None, cancelled=None, store=None):
    """One hourly check of every enabled project, which publishes unless stopped: each check found every name
    or none (``present``), ``unchecked`` maps a project it could not check to the reason, and a path no enabled
    project's root holds is set aside, as the daemon's round does. ``store`` runs it elsewhere, as the daemon's
    own process does."""
    store = served[2] if store is None else store
    enabled = [entry for entry in load_registry().workspaces if not entry.disabled]
    roots = root_parts(entry.root_path for entry in enabled)
    capture = store.capture_name_targets()
    aside = frozenset(target_key(target) for target in capture.targets if outside_every_root(target.reference, roots))
    return publish_round(store, utc_now().timestamp() - age, present, capture=capture, set_aside=aside,
                         workspaces=tuple(entry.workspace_id for entry in enabled), unchecked=unchecked,
                         cancelled=cancelled)


def flag(served):
    observe(served, present=True, age=ABSENCE_SECONDS * 2)
    observe(served, age=ABSENCE_SECONDS + 100)
    observe(served)


def test_every_listing_counts_the_missing_names_and_inspect_lists_them(served, monkeypatch):
    from datetime import timezone

    from daecore import time_utils
    from daecore.local_zone import tzinfo_zone

    local = time_utils.LocalCalendar(tzinfo_zone(timezone(timedelta(hours=-5))))
    monkeypatch.setattr(time_utils, 'calendar', lambda: local)
    tools, _, _ = served
    record = remember(served, 'The installer uses `OldInstaller.py` and `old.py`.')
    flag(served)
    counts = []
    for name, item in _views(tools, record.id):
        assert item['recorded_at'] and item['time_basis'] == 'recorded', (name, item)
        if name == 'explore_link':
            # The link map shows each link's state, not the memory's support.
            assert 'support' not in item, item
            continue
        # A listing, and inspect's summary, count the names; inspect's section lists them.
        assert item['support']['code_references'] == missing(2), name
        counts.append(item['support']['code_references'])
    inspected = rendered(tools['inspect'](id=record.id, include=['code_references']))
    assert inspected['code_references']['total'] == 2
    # Each count's date is when no check could find the names any more: their latest disappearance.
    latest = max(workspace['missing_since'] for name in inspected['code_references']['items']
                 for workspace in name['workspaces'])
    assert latest.endswith('-05:00') and all(count['since'] == latest for count in counts)
    assert inspected['code_references']['items'][0]['workspaces'][0]['first_seen'].endswith('-05:00')
    assert inspected['code_references']['items'][0]['workspaces'][0]['checked_at'].endswith('-05:00')
    # Each section says once when the check behind it was published.
    assert inspected['code_references']['published_at'].endswith('-05:00')
    health = rendered(tools['health'](include=['code_references']))
    assert health['code_references']['published_at'] == inspected['code_references']['published_at']
    assert health['code_references'] == {**QUIET, 'flagged_memories': 1,
                                         'review': [{**NEVER_RETURNED, 'id': shown(record.id), 'missing': 2, 'since': latest}]}
    assert [notice['code'] for notice in health['notices']] == ['missing_code_references']
    # One call lists every flagged memory.
    (listing,) = health['next']
    assert listing['tool'] == 'health' and listing['arguments']['queue'] == 'code_references'
    assert rendered(tools['health'](**listing['arguments']))['code_references'] == health['code_references']


def test_health_counts_a_name_missing_for_under_a_day_while_no_memory_is_flagged(served):
    tools, _, _ = served
    remember(served, 'The installer uses `OldInstaller.py`.')
    observe(served, present=True, age=ABSENCE_SECONDS)
    observe(served)
    assert rendered(tools['health'](include=['code_references']))['code_references'] == {
        **QUIET, 'recently_missing': 1}


def test_a_memory_page_cursor_expires_when_another_check_publishes(served):
    """A listing's pages show each memory's code reference count, so they all come from one published check."""
    tools, _, _ = served
    for number in range(21):
        remember(served, f'The installer uses `OldInstaller{number}.py`.')
    flag(served)
    arguments = {'query': {'where': {'id_prefix': ['mem_']}}, 'workspaces': 'all'}
    first = rendered(tools['browse'](**arguments))
    assert first.get('cursor') and len(first['items']) == 20
    observe(served, age=-60)
    stale = rendered(tools['browse'](**arguments, cursor=first['cursor']))
    assert stale['error']['code'] == 'cursor_stale', stale


def test_a_flagged_listing_or_count_says_when_its_check_was_published(served):
    """browse and fetch_stats under the flagged condition say once when the check behind the flags was
    published, as health and the operator's report do, and so does a reply that finds nothing flagged."""
    from daecore.status.memory_health import build_memory_health

    tools, _, store = served
    remember(served, 'The installer uses `OldInstaller.py`.')
    observe(served, present=True, age=ABSENCE_SECONDS * 2.5)
    flagged = {'where': {'code_references': 'flagged'}}
    nothing = rendered(tools['browse'](query=flagged))
    assert nothing.get('items', []) == [] and nothing['checks_published_at']
    flag(served)
    listing = rendered(tools['browse'](query=flagged))
    counted = rendered(tools['fetch_stats'](query=flagged))
    health = rendered(tools['health'](include=['code_references']))['code_references']
    assert len(listing['items']) == 1
    assert listing['checks_published_at'] == counted['checks_published_at'] == health['published_at']
    assert build_memory_health(store=store)['code_references']['published_at']


def test_inspect_pages_a_flagged_name_no_project_reports_a_missing_interval_for(served):
    """A flag carried while the only project that saw the loss is disabled and another, which saw the name only
    while the first still held it, cannot be read: the name still takes a row, so it can be read and
    acknowledged."""
    tools, _, store = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    start = utc_now().timestamp() - 2 * ABSENCE_SECONDS - 1_000
    both = ('alpha', 'beta')
    publish_round(store, start, True, workspaces=both)
    publish_round(store, start + 100, lambda _target, workspace: workspace == 'alpha', workspaces=both)
    publish_round(store, start + 200, False, workspaces=('alpha',))
    publish_round(store, start + 300 + ABSENCE_SECONDS, False, workspaces=('alpha',))
    publish_round(store, start + 400 + ABSENCE_SECONDS, False, workspaces=('beta',),
                  unchecked={'beta': 'scan_incomplete'})
    page = rendered(tools['inspect'](id=record.id, include=['code_references']))
    assert page['outcome'] == 'served', page
    [name] = page['code_references']['items']
    assert (name['reference'], name['workspaces']) == ('OldInstaller.py', [])


def test_inspect_watches_no_path_that_no_enabled_project_holds(served):
    tools, _, _ = served
    record = remember(served, 'Edit `~/.codex/config.toml` and `src/old_tool.py`.')
    flag(served)
    assert rendered(tools['inspect'](id=record.id))['watched_files'] == ['src/old_tool.py']


def test_health_shows_the_first_flagged_memories_and_browse_lists_them_all(served, monkeypatch):
    from daecore.memory.annotation_writes import annotate_record
    from daecore.memory.code_references.support import NameSupportRead
    from daecore.memory.records.annotations import MORE_NOTES_HINT
    from daecore.status.memory_health import build_memory_health
    from tests._helpers.memory_revisions import reviewed_revisions
    from tests._helpers.recall_returns import deliver

    tools, _, store = served
    records = [remember(served, f'The installer uses `OldInstaller{number}.py`.') for number in range(7)]
    flag(served)
    noted = {shown(record.id) for record in records[::2]}
    for record in records[::2]:
        annotate_record(store, record.id, content='Checked against the release notes.',
                        expected_revisions=reviewed_revisions(store, record.id))
    ordered = sorted(records, key=lambda record: record.id)
    deliver(store, [ordered[-1].id, ordered[-2].id], name='earlier', at='2026-12-01T10:00:00Z')
    deliver(store, [ordered[3].id], name='later', at='2026-12-01T11:00:00Z', rank=17)
    expected = [ordered[3], ordered[-2], ordered[-1], *ordered[:3], ordered[4]]
    preview = rendered(tools['health'](include=['code_references']))
    names = preview['code_references']
    assert [row['id'] for row in names['review']] == [shown(r.id) for r in expected[:5]]
    assert [(row['times_returned_by_recall'], row['distinct_returns']) for row in names['review']] == [
        (1, 0), (1, 1), (1, 1), (0, 0), (0, 0)]
    (opening,) = preview['next']
    first = rendered(tools['health'](**opening['arguments']))
    assert first['code_references']['review'] == names['review']
    (following,) = first['next']
    last = rendered(tools['health'](**following['arguments']))
    assert [row['id'] for row in last['code_references']['review']] == [shown(r.id) for r in expected[5:]]
    assert 'next' not in last and 'cursor' not in last
    cli = build_memory_health(store=store)['code_references']['memories']
    assert [{**row, 'id': shown(row['id'])} for row in cli] == names['review'] + last['code_references']['review']
    # A delivery reorders known flags. Neither finding flags nor counting name coverage needs another scan.
    for method in ('counts', 'queue'):
        monkeypatch.setattr(NameSupportRead, method, lambda *args, **kwargs: pytest.fail('rescanned unchanged names'))
    deliver(store, [ordered[0].id], name='backdated', at='2026-10-01T00:00:00Z')
    assert rendered(tools['health'](**following['arguments']))['error']['code'] == 'cursor_stale'
    assert rendered(tools['health'](queue='citations', cursor=first['cursor']))['error']['code'] == 'invalid_cursor'
    refreshed = rendered(tools['health'](queue='code_references'))['code_references']
    assert refreshed['review'][3]['id'] == shown(ordered[0].id)
    assert names['flagged_memories'] == 7 and len(names['review']) == 5
    assert all(item['missing'] == 1 for item in names['review'])
    listed = rendered(tools['browse'](query={'where': {'code_references': 'flagged'}}))
    assert {item['id'] for item in listed['items']} == {shown(record.id) for record in records}
    # Each review item counts its memory's notes, which inspect shows; no count means none.
    for item in names['review']:
        expected = {'total': 1, 'hint': MORE_NOTES_HINT} if item['id'] in noted else None
        assert item.get('annotations') == expected, item


def test_presence_clears_every_view_without_changing_revisions_or_recall_order(served):
    tools, _, store = served
    first = remember(served, 'The installer uses `OldInstaller.py`.')
    remember(served, 'The installer also uses `OtherInstaller.py`.')
    flag(served)
    before = rendered(tools['recall'](query='installer', workspaces='all'))
    revisions = (store.database.query_revision(), store.observe(first.id).memory_revision)
    for name, item in _views(tools, first.id):
        if name == 'explore_link':
            assert 'support' not in item, name
        else:
            assert item['support']['code_references'] == missing(1), name
    observe(served, present=True)
    after = rendered(tools['recall'](query='installer', workspaces='all'))
    assert [(item['id'], item['rank']) for item in before['items']] == [
        (item['id'], item['rank']) for item in after['items']]
    assert revisions == (store.database.query_revision(), store.observe(first.id).memory_revision)
    for name, item in _views(tools, first.id):
        assert 'code_references' not in item.get('support', {}), name
    assert rendered(tools['health'](include=['code_references']))['code_references'] == QUIET


def test_a_round_cut_short_changes_nothing_until_the_next_round_publishes(served, monkeypatch):
    monkeypatch.setattr(limits, 'ROUND_BATCH_ROWS', 1)
    monkeypatch.setattr(limits, 'ROUND_BATCH_PAUSE_SECONDS', 0)
    tools, _, _ = served
    records = [remember(served, f'The installer uses `OldInstaller{number}.py`.') for number in range(2)]
    flag(served)
    flagged = {'query': {'where': {'code_references': 'flagged'}}, 'workspaces': 'all'}

    def listed():
        return {item['id'] for item in rendered(tools['browse'](**flagged)).get('items', ())}

    assert listed() == {shown(record.id) for record in records}
    # The names came back, but the round stops after its first batch: readers keep the published result.
    checks = iter([False] * 4 + [True])
    with pytest.raises(InterruptedError):
        observe(served, present=True, cancelled=lambda: next(checks))
    assert listed() == {shown(record.id) for record in records}
    for record in records:
        for name, item in _views(tools, record.id):
            if name != 'explore_link':
                assert item['support']['code_references'] == missing(1), name
    observe(served, present=True)
    assert not listed()
    assert rendered(tools['health'](include=['code_references']))['code_references'] == QUIET


def test_a_project_the_next_round_could_not_check_keeps_the_published_flag(served):
    """A scan that ends unfinished leaves its project unchecked: the round carries the project's result, so the
    flag stands. Reads take nothing from the daemon's process or its scans, so a restart changes nothing either."""
    tools, _, _ = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    flag(served)
    observe(served, unchecked={entry.workspace_id: 'scan_incomplete' for entry in load_registry().workspaces})
    for name, item in _views(tools, record.id):
        if name != 'explore_link':
            assert item['support']['code_references'] == missing(1), name
    health = rendered(tools['health'](include=['code_references']))
    assert health['code_references'] == {**QUIET, 'flagged_memories': 1,
                                         'review': [{**NEVER_RETURNED, 'id': shown(record.id), 'missing': 1, 'since': ANY}]}
    # Nothing awaits a check and no check was inconclusive, so telemetry shows no names figures.
    assert 'code_references' not in rendered(tools['health'](include=['telemetry']))


def test_exact_names_continue_without_duplicates_and_expire_with_a_later_check(served, monkeypatch):
    from daecore.memory.code_references import published_round

    tools, _, store = served
    expected = [f'old_name_{number:03}.py' for number in range(70)]
    record = remember(served, 'The installer uses ' + ' '.join(f'`{name}`' for name in expected))
    flag(served)
    page = rendered(tools['inspect'](id=record.id, include=['code_references']))
    assert page['code_references']['total'] == 70 and len(page['code_references']['items']) == 32
    first_page, first_cursor = page['code_references'], page['cursor']
    published = published_round.NameRound(store.database).published_at()
    found = [row['reference'] for row in page['code_references']['items']]
    while page.get('cursor'):
        page = rendered(tools['inspect'](id=record.id, include=['code_references'], cursor=page['cursor']))
        found.extend(row['reference'] for row in page['code_references']['items'])
    assert found == expected
    # A check that could not check the project publishes the same details, even to the second it shows, yet a
    # page binds the check it came from.
    monkeypatch.setattr(published_round.NameRound, 'published_at', lambda _round: published)
    observe(served, unchecked={entry.workspace_id: 'scan_incomplete' for entry in load_registry().workspaces})
    assert rendered(tools['inspect'](id=record.id, include=['code_references']))['code_references'] == first_page
    stale = rendered(tools['inspect'](id=record.id, include=['code_references'], cursor=first_cursor))
    assert stale['outcome'] == 'refused' and stale['error']['code'] == 'cursor_stale'


def test_a_names_cursor_goes_on_after_the_correction_history_finished_first(served):
    from daecore.memory.correction import CorrectionRequest, Replacement, merge_records
    from tests._helpers.memory_revisions import reviewed_revisions

    tools, _, store = served
    expected = [f'old_name_{number:03}.py' for number in range(33)]
    winner = remember(served, 'The installer uses ' + ' '.join(f'`{name}`' for name in expected))
    targets = [remember(served, f'An earlier installer note {number}.').id for number in range(2)]
    # Merged before the scans that find the names missing, as a later merge would assert them afresh.
    merge_records(store, targets, CorrectionRequest(
        reason='Consolidate the installer notes.', now=utc_now() - timedelta(days=2.5),
        expected_revisions=reviewed_revisions(store, targets, winner=store.get(winner.id)),
    ), replacement=Replacement(store.get(winner.id)))
    flag(served)
    include = ['lineage', 'code_references']
    first = rendered(tools['inspect'](id=winner.id, include=include))
    assert first['lineage']['relationships_total'] == 2 and len(first['code_references']['items']) == 32
    # The correction history finished on the first page; the names go on from where they stopped.
    second = rendered(tools['inspect'](id=winner.id, include=include, cursor=first['cursor']))
    assert second['outcome'] == 'served', second
    found = [row['reference'] for page in (first, second) for row in page['code_references']['items']]
    assert found == expected and 'cursor' not in second


def test_memory_flag_does_not_depend_on_resolving_a_document_workspace(served, tmp_path):
    from tests._helpers.mcp_context import request_context

    tools, _, _ = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    flag(served)
    ctx, _ = request_context(meta={'cwd': str(tmp_path)})
    for tool, arguments in [('browse', {'query': {'where': {'id_prefix': ['mem_']}}}),
                            ('recent_context', {})]:
        page = rendered(tools[tool](**arguments, ctx=ctx))
        item = next(item for item in page['items'] if item['id'] == shown(record.id))
        assert item['support']['code_references'] == missing(1), (tool, page)


def test_the_operator_count_reads_the_published_check_and_matches_mcp(served):
    from daecore.status.memory_health import build_memory_health

    tools, _, store = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    flag(served)
    # No daemon runs here: the published check is in the store, so the operator reads it directly.
    assert build_memory_health(store=store)['code_references'] == {
        'state': 'available', 'flagged_memories': 1, 'recently_missing': 0, 'awaiting_check': 0, 'inconclusive': 0,
        'not_tracked': 0, 'out_of_view': 0, 'recently_missing_references': [], 'published_at': ANY, 'complete': True,
        'memories': [{**NEVER_RETURNED, 'id': record.id, 'missing': 1, 'since': ANY}]}
    assert rendered(tools['health'](include=['code_references']))['code_references']['flagged_memories'] == 1


def test_only_owned_memories_flag_and_due_erasure_bounds_the_health_count(served, tmp_path):
    from types import SimpleNamespace

    from daecore.memory.consent import consent_state
    from daecore.memory.forget import FORGET_DELAY, plan_forget, schedule_forget
    from daecore.memory.records.coordinates import Origin
    from daecore.operations.contract import Initiator
    from daecore.operations.runtime import operation_scope
    from daecore.server.lifecycle import get_context
    from daecore.status.memory_health import build_memory_health
    from daecore.sync.consent import grant_install_sources
    from tests._helpers.memory_state import set_exact_record_state
    from tests._helpers.records import make_record

    tools, base, store = served
    source = tmp_path / 'imported'
    source.mkdir()
    grant_install_sources([SimpleNamespace(kind='codex', consent_key='imported:codex', workspace_id=None,
                                           path=source, files=(), segment_key='')])
    imported = make_record('The imported installer uses `OldInstaller.py` from `installer/setup.py`.',
        origin=Origin.IMPORTED, origin_subtype='codex', created_at=utc_now() - timedelta(days=3),
        metadata={'_daecore_source_id': consent_state()['imported:codex']['source_id']})
    set_exact_record_state(store, [imported])
    with closing(connections.open_db(base)) as index:
        index_projection.project_record(index, imported, [1., 0., 0.])
        index.commit()
    owned = remember(served, 'The owned installer uses `OldInstaller.py` from `installer/setup.py`.')
    flag(served)
    # The agent that wrote the import keeps it, so the same vanished names flag the owned memory alone, and
    # inspect leaves the import's code reference section and watched files out, not empty.
    assert rendered(tools['inspect'](id=owned.id))['support']['code_references'] == missing(2)
    assert rendered(tools['inspect'](id=owned.id))['watched_files']
    assert 'support' not in rendered(tools['inspect'](id=imported.id))
    asked = rendered(tools['inspect'](id=imported.id, include=['code_references']))
    assert 'code_references' not in asked and 'watched_files' not in asked
    assert [notice['code'] for notice in asked['notices']] == ['sections_not_applicable']
    names = rendered(tools['health'](include=['code_references']))['code_references']
    assert names['flagged_memories'] == 1
    assert [item['id'] for item in names['review']] == [shown(owned.id)]
    # The import has no names to acknowledge or withdraw.
    for operation in ('acknowledge', 'withdraw'):
        refused = _acknowledge(tools, imported, store, ['installer/setup.py'], operation=operation)
        assert refused['error']['code'] == 'code_references_not_flagged', refused
    assert store.database.name_reviews((imported.id,)) == {}
    config = get_context().config()
    asked = utc_now() - FORGET_DELAY - timedelta(minutes=1)
    with operation_scope('daecore.cli.forget.schedule', initiator=Initiator.CLI):
        schedule_forget(config, plan_forget(config, reference=owned.id), now=asked)
    assert build_memory_health(store=store)['code_references']['state'] == 'unavailable'
    refused = rendered(tools['health'](include=['code_references']))
    assert 'code_references' not in refused
    assert 'code_reference_queue_unavailable' in {notice['code'] for notice in refused['notices']}


def test_one_name_can_page_its_complete_workspace_group(served, tmp_path):
    from daecore.paths import home
    from daecore.workspace.registry import WorkspaceEntry
    from tests._authority_fixtures import write_authority

    tools, _, _ = served
    entries = list(load_registry().workspaces)
    for number in range(40):
        root = tmp_path / str(number)
        root.mkdir()
        entries.append(WorkspaceEntry(workspace_id=f'ws-{number:03}', display_name=f'Project {number:03}',
                                      root_path=str(root)))
    save_registry(Registry(tuple(entries)))
    write_authority(home(), workspace_ids=tuple(entry.workspace_id for entry in entries))
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    flag(served)
    page = rendered(tools['inspect'](id=record.id, include=['code_references']))
    assert page['support']['code_references'] == missing(1)
    found = []
    while True:
        assert page['code_references']['total'] == 1
        [name] = page['code_references']['items']
        assert name['reference'] == 'OldInstaller.py' and name['workspaces_total'] == 41
        assert name['workspace_offset'] == len(found)
        found.extend(row['workspace'] for row in name['workspaces'])
        if not page.get('cursor'):
            break
        page = rendered(tools['inspect'](id=record.id, include=['code_references'], cursor=page['cursor']))
    assert len(found) == len(set(found)) == 41
    assert set(found) == {entry.display_name for entry in entries}


def test_one_oversized_name_stays_exact_and_does_not_hide_the_next(served):
    tools, _, _ = served
    long_name = 'A' + 'name_' * 7000 + '.py'
    record = remember(served, f'The installer uses `{long_name}` and `Z_name.py`.')
    flag(served)
    first = rendered(tools['inspect'](id=record.id, include=['code_references']))
    assert first['support']['code_references'] == missing(2)
    assert [row['reference'] for row in first['code_references']['items']] == [long_name]
    second = rendered(tools['inspect'](id=record.id, include=['code_references'], cursor=first['cursor']))
    assert [row['reference'] for row in second['code_references']['items']] == ['Z_name.py']
    assert 'cursor' not in second and second['code_references']['total'] == 2


def test_an_unindexed_memory_keeps_its_missing_names_on_inspect_only(served):
    tools, _, _ = served
    record = remember(served, 'The installer uses `OldInstaller.py`.', project=False)
    flag(served)
    page = rendered(tools['recall'](query='installer', workspaces='all'))
    assert 'pending' not in page and shown(record.id) not in [item['id'] for item in page['items']]
    detail = rendered(tools['inspect'](id=record.id))
    assert detail['support']['code_references'] == missing(1)
    assert detail['recorded_at'] and detail['time_basis'] == 'recorded'


def test_an_unreadable_project_list_leaves_the_review_queue_unknown(served, monkeypatch):
    tools, _, _ = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    flag(served)

    def unavailable(*_args, **_kwargs):
        raise OSError('the project list could not be read')

    monkeypatch.setattr('daecore.workspace.registry.load_registry_cached', unavailable)
    unknown = rendered(tools['health'](include=['code_references']))
    assert 'code_references' not in unknown
    assert 'code_reference_queue_unavailable' in {notice['code'] for notice in unknown['notices']}
    inspected = rendered(tools['inspect'](id=record.id))
    assert inspected['content'] == record.content and 'code_references' not in inspected.get('support', {}), inspected


def test_unreadable_canonical_history_is_still_an_inspection_failure(served, monkeypatch):
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError

    tools, _, _ = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    flag(served)

    def unreadable(*_args, **_kwargs):
        raise MemoryStoreIntegrityError('canonical history is damaged')

    monkeypatch.setattr(CanonicalDatabase, 'name_round_names', unreadable)
    page = rendered(tools['inspect'](id=record.id))
    assert page['outcome'] == 'error' and page['error']['code'] == 'memory_store_integrity'


def _disappearances(tools, record):
    """Each missing or acknowledged name of the memory with the disappearance inspect shows, over every page."""
    shown, cursor = {}, None
    while True:
        page = rendered(tools['inspect'](id=record.id, include=['code_references'],
                                         **({'cursor': cursor} if cursor else {})))
        names = page.get('code_references') or {}
        shown.update((item['reference'], item['disappearance'])
                     for item in (*names.get('items', ()), *names.get('acknowledged', ())))
        cursor = page.get('cursor')
        if not cursor:
            return shown


def _acknowledge(tools, record, store, names, *, operation='acknowledge', content='Dated report; the code moved later.',
                 seen=None):
    """Acknowledge or withdraw ``names``, each echoing the disappearance inspect shows now, or ``seen``'s."""
    current = {**_disappearances(tools, record), **(seen or {})}
    references = [{'reference': name, 'disappearance': current.get(name, 'never-shown')} for name in names]
    arguments = {'content': content} if operation == 'acknowledge' else {}
    return rendered(tools['annotate_memory'](id=record.id, model='test-model', operation=operation,
                                             references=references,
                                             memory_revision=store.observe(record.id).memory_revision, **arguments))


def test_acknowledging_before_any_check_publishes_can_be_retried(served):
    tools, _, store = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')

    reply = _acknowledge(tools, record, store, ['OldInstaller.py'])

    assert (reply['outcome'], reply['error']['code'], reply['error']['retryable']) == (
        'error', 'code_references_unavailable', True)


def test_acknowledged_names_leave_every_view_until_withdrawn(served):
    tools, _, store = served
    record = remember(served, 'The installer uses `OldInstaller.py` and `old.py`.')
    flag(served)
    revision = store.observe(record.id).memory_revision
    reply = _acknowledge(tools, record, store, ['OldInstaller.py'])
    assert (reply['outcome'], reply['still_flagged']) == ('acknowledged', 1) and 'references' not in reply
    assert reply['memory_revision'] == revision == store.observe(record.id).memory_revision
    assert rendered(tools['health'](include=['code_references']))['code_references']['review'][0]['missing'] == 1
    inspected = rendered(tools['inspect'](id=record.id, include=['code_references']))['code_references']
    assert inspected['total'] == 1 and [row['reference'] for row in inspected['items']] == ['old.py']
    [acknowledged] = inspected['acknowledged']
    assert (acknowledged['reference'], acknowledged['reason']) == ('OldInstaller.py', 'Dated report; the code moved later.')
    assert _acknowledge(tools, record, store, ['old.py'])['still_flagged'] == 0
    assert rendered(tools['health'](include=['code_references']))['code_references'] == QUIET
    for name, item in _views(tools, record.id):
        assert 'code_references' not in item.get('support', {}), name
    reply = _acknowledge(tools, record, store, ['old.py'], operation='withdraw')
    assert (reply['outcome'], reply['still_flagged']) == ('withdrawn', 1)
    assert rendered(tools['health'](include=['code_references']))['code_references']['review'][0]['missing'] == 1


def test_an_acknowledgment_is_saved_by_the_commit_that_marks_its_call(served, monkeypatch):
    """An error before that mark says that nothing changed, and every later one that it may have."""
    from daecore.memory.canonical import retry_outcomes
    from daecore.storage.database import open_encrypted_db

    tools, _, store = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    flag(served)

    def reviews():
        with closing(open_encrypted_db(store.database.store_path, store.database._key)) as conn:
            return conn.execute('SELECT COUNT(*) FROM name_reviews').fetchone()[0]

    marked = []
    monkeypatch.setattr(retry_outcomes, 'note_saving', lambda: marked.append(reviews()))
    assert _acknowledge(tools, record, store, ['OldInstaller.py'])['outcome'] == 'acknowledged'
    assert (marked, reviews()) == ([0], 1)


def test_an_acknowledgment_covers_only_names_flagged_now_and_only_their_sighting(served):
    from daecore.memory.code_references.results import NameReview
    from daecore.memory.code_references.targets import assertion_basis, current_targets

    tools, _, store = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    refused = _acknowledge(tools, record, store, ['NeverWritten'])
    assert (refused['outcome'], refused['error']['code']) == ('error', 'code_references_unavailable')
    flag(served)
    refused = _acknowledge(tools, record, store, ['OldInstaller.py', 'NeverWritten'], operation='withdraw')
    assert refused['error']['code'] == 'code_references_not_flagged' and refused.get('references') == ['NeverWritten'], refused
    # A flagged name already holds the state a withdrawal sets.
    reply = _acknowledge(tools, record, store, ['OldInstaller.py'], operation='withdraw')
    assert (reply['outcome'], reply['still_flagged']) == ('withdrawn', 1), reply
    # An acknowledgment of an earlier disappearance does not cover the current one.
    events = store.database.subject_events_for_record(record.id)
    current = store.get(record.id)
    basis = assertion_basis(current, events, store.database.undone_effects_for_record(record.id))
    [target] = current_targets(current, basis)
    store.database.change_name_reviews(
        record.id, memory_revision=store.observe(record.id).memory_revision,
        assertion_id=basis.identity, seen={target.key: _disappearances(tools, record)['OldInstaller.py']},
        entries={target.key: NameReview('an-older-one', 'An older disappearance.', 2.0, None, None)})
    assert rendered(tools['health'](include=['code_references']))['code_references']['flagged_memories'] == 1
    # A memory that is no longer current flags nothing, so it has nothing to acknowledge.
    retired = rendered(tools['correct_memory'](
        operation='retire', correction_reason='The installer was replaced.', model=None,
        targets=[{'id': record.id, 'memory_revision': store.observe(record.id).memory_revision}]))
    assert retired['outcome'] == 'retired', retired
    for operation in ('acknowledge', 'withdraw'):
        refused = _acknowledge(tools, record, store, ['OldInstaller.py'], operation=operation)
        assert (refused['error']['code'], refused.get('references')) == ('code_references_not_flagged', ['OldInstaller.py']), refused


def _elsewhere(served, monkeypatch, checks):
    """Run ``checks`` from another process's store just before the acknowledgment's write, as the daemon may."""
    from daecore.memory.canonical.database import CanonicalDatabase
    from daecore.memory.store import MemoryStore
    from daecore.server.lifecycle import get_context

    write = CanonicalDatabase.change_name_reviews

    def after_the_checks(database, *args, **kwargs):
        monkeypatch.setattr(CanonicalDatabase, 'change_name_reviews', write)
        with closing(MemoryStore(get_context().config())) as daemon:
            checks(daemon)
        return write(database, *args, **kwargs)

    monkeypatch.setattr(CanonicalDatabase, 'change_name_reviews', after_the_checks)


def test_an_acknowledgment_stands_across_checks_that_confirm_the_disappearance(served, monkeypatch):
    """A check that confirms the same disappearance, even one publishing while the acknowledgment is written,
    leaves the value the reader saw current."""
    tools, _, store = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    flag(served)
    seen = _disappearances(tools, record)
    observe(served, age=-60)
    _elsewhere(served, monkeypatch, lambda daemon: observe(served, age=-120, store=daemon))

    reply = _acknowledge(tools, record, store, ['OldInstaller.py'], seen=seen)
    assert (reply['outcome'], reply['still_flagged']) == ('acknowledged', 0), reply
    assert rendered(tools['health'](include=['code_references']))['code_references']['flagged_memories'] == 0


@pytest.mark.parametrize('raced', (False, True), ids=('before-the-call', 'while-it-writes'))
def test_a_request_naming_a_disappearance_that_changed_changes_nothing(served, monkeypatch, raced):
    """One of two names returned and went again since the reader saw them: the request is refused whole, the
    other name included, whether that published before the call or while it was being written."""
    tools, _, store = served
    record = remember(served, 'The installer uses `OldInstaller.py` and `old_tool.py`.')
    flag(served)
    seen = _disappearances(tools, record)
    assert set(seen) == {'OldInstaller.py', 'old_tool.py'}
    day = ABSENCE_SECONDS

    def return_and_go_again(daemon=None):
        observe(served, present=lambda target, _workspace: target.reference.value == 'OldInstaller.py', age=-day / 2,
                store=daemon)
        observe(served, age=-day * 0.6, store=daemon)
        observe(served, age=-day * 1.7, store=daemon)

    if raced:
        _elsewhere(served, monkeypatch, return_and_go_again)
    else:
        return_and_go_again()
    reply = _acknowledge(tools, record, store, ['OldInstaller.py', 'old_tool.py'], seen=seen)
    assert (reply['error']['code'], reply['references']) == ('code_references_changed', ['OldInstaller.py']), reply
    assert store.database.name_reviews((record.id,)) == {}
    assert _disappearances(tools, record)['OldInstaller.py'] != seen['OldInstaller.py']
    review = rendered(tools['health'](include=['code_references']))['code_references']['review']
    assert [(item['id'], item['missing']) for item in review] == [(shown(record.id), 2)]


def test_a_withdrawn_acknowledgment_counts_its_name_only_if_flagged_again(served):
    """Withdrawing returns a name to its state now, which need not be flagged: here the only
    workspace that ever held the name is disabled, so after the next check no workspace tracks it."""
    from daecore.paths import home
    from daecore.workspace.registry import WorkspaceEntry
    from tests._helpers.workspace_registry import register_workspace

    tools, _, store = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    flag(served)
    assert _acknowledge(tools, record, store, ['OldInstaller.py'])['still_flagged'] == 0
    second = Path.home() / 'second-workspace'
    second.mkdir()
    with (home() / 'daecore.toml').open('a', encoding='utf-8') as authority:
        authority.write('[[workspace."ws-second".sources]]\nname = "notes"\npath = "notes.md"\n')
    register_workspace(WorkspaceEntry(workspace_id='ws-second', display_name='second', root_path=str(second)))
    observe(served)
    save_registry(Registry(tuple(replace(entry, disabled=True) if entry.workspace_id == 'ws-test' else entry
                                 for entry in load_registry().workspaces)))
    observe(served)

    reply = _acknowledge(tools, record, store, ['OldInstaller.py'], operation='withdraw')

    assert (reply['outcome'], reply['still_flagged']) == ('withdrawn', 0), reply
    assert rendered(tools['health'](include=['code_references']))['code_references']['flagged_memories'] == 0


def test_acknowledgment_changes_always_run_so_a_repeat_follows_the_latest_change(served):
    tools, _, store = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    flag(served)

    def change(operation, content='Dated report; the code moved later.'):
        reply = _acknowledge(tools, record, store, ['OldInstaller.py'], operation=operation, content=content)
        # Identical arguments cannot tell a lost reply's retry from a repeat
        # after the opposite change, so no acknowledgment reply is replayed.
        assert not reply.get('retry', {}).get('replayed'), reply
        return reply['outcome'], reply['still_flagged']

    def flagged():
        return rendered(tools['health'](include=['code_references']))['code_references']['flagged_memories']

    assert change('acknowledge') == ('acknowledged', 0)
    assert change('withdraw') == ('withdrawn', 1)
    assert change('acknowledge') == ('acknowledged', 0) and flagged() == 0
    assert change('acknowledge', 'Checked again; still a dated report.') == ('acknowledged', 0)
    assert change('withdraw') == ('withdrawn', 1) and flagged() == 1
    # A repeat, as a retry after a lost reply sends it, changes nothing more.
    assert change('withdraw') == ('withdrawn', 1) and flagged() == 1


def test_acknowledged_names_page_after_missing_ones_within_the_budget(served):
    from daecore.server.reads.inspection_pages import INSPECTION_BUDGET_BYTES

    tools, _, store = served
    # Long names and full-length reasons make bytes, not rows, end each page.
    expected = [f'old_name_{number:03}_' + 'x' * 300 + '.py' for number in range(60)]
    record = remember(served, 'The installer uses ' + ' '.join(f'`{name}`' for name in expected))
    flag(served)
    reply = _acknowledge(tools, record, store, expected[:50], content='Dated report. ' + 'r' * 498)
    assert reply['still_flagged'] == 10, reply
    page = rendered(tools['inspect'](id=record.id, include=['code_references']))
    pages, missing, acknowledged = 0, [], []
    while True:
        pages += 1
        names = page['code_references']
        assert len(json.dumps(names, separators=(',', ':'))) <= INSPECTION_BUDGET_BYTES
        assert (names['total'], names.get('acknowledged_total')) == (10, 50)
        missing.extend(row['reference'] for row in names['items'])
        acknowledged.extend(row['reference'] for row in names.get('acknowledged', ()))
        if not page.get('cursor'):
            break
        page = rendered(tools['inspect'](id=record.id, include=['code_references'], cursor=page['cursor']))
    assert missing == expected[50:] and acknowledged == expected[:50] and pages > 2


def test_inspect_reads_each_name_once_and_details_only_what_it_shows(served, monkeypatch):
    from daecore.memory.code_references import support

    tools, _, _ = served
    record = remember(served, 'The installer uses `OldInstaller.py` and `old.py`.')
    flag(served)
    calls = {'assess': 0, 'details': 0}
    assess, details = support.NameSupportRead.assess, support.names_details

    def assessed(reader, *args, **kwargs):
        calls['assess'] += 1
        return assess(reader, *args, **kwargs)

    def detailed(*args, **kwargs):
        calls['details'] += 1
        return details(*args, **kwargs)

    monkeypatch.setattr(support.NameSupportRead, 'assess', assessed)
    monkeypatch.setattr(support, 'names_details', detailed)
    default = rendered(tools['inspect'](id=record.id))
    # The warning counts the names; their details wait until asked for, and are still offered.
    assert default['support']['code_references'] == missing(2) and 'code_references' in default['more']
    assert calls == {'assess': 1, 'details': 0}
    calls.update(assess=0, details=0)
    inspected = rendered(tools['inspect'](id=record.id, include=['code_references']))
    assert inspected['code_references']['total'] == 2 and calls == {'assess': 1, 'details': 1}


def test_the_flagged_condition_lists_and_counts_exactly_the_memories_health_flags(served):
    tools, _, _ = served
    first = remember(served, 'The installer uses `OldInstaller.py`.')
    second = remember(served, 'The builder uses `old_builder.py`.')
    flag(served)
    # Saved after the scans, its name awaits a check rather than being missing.
    remember(served, 'The runner uses `FreshRunner.py`.')
    where = {'id_prefix': ['mem_'], 'code_references': 'flagged'}

    page = rendered(tools['browse'](query={'where': where, 'include': ['totals']}, workspaces='all'))
    counted = rendered(tools['fetch_stats'](query={'where': where}, workspaces='all'))

    assert {item['id'] for item in page['items']} == {shown(first.id), shown(second.id)}
    assert page['totals'] == counted['totals']
    # The page explains what a flag means, once, and says nothing about unknown coverage.
    assert [notice['code'] for notice in page['notices']] == ['missing_code_references']
    assert rendered(tools['health'](include=['code_references']))['code_references']['flagged_memories'] == 2


def test_a_reply_explains_missing_code_references_only_while_it_shows_a_flagged_memory(served):
    tools, _, _ = served
    flagged = remember(served, 'The installer uses `OldInstaller.py`.')
    flag(served)
    plain = remember(served, 'A note that names no code at all.')

    def explained(reply):
        return [notice['code'] for notice in reply.get('notices', ())].count('missing_code_references')

    assert explained(rendered(tools['inspect'](id=flagged.id))) == 1
    assert explained(rendered(tools['inspect'](id=plain.id))) == 0
    both = rendered(tools['browse'](query={'where': {'id_prefix': ['mem_']}}, workspaces='all'))
    assert {item['id'] for item in both['items']} == {shown(flagged.id), shown(plain.id)} and explained(both) == 1
    alone = rendered(tools['browse'](query={'where': {'contains': 'names no code'}}, workspaces='all'))
    assert [item['id'] for item in alone['items']] == [shown(plain.id)] and explained(alone) == 0


def test_health_explains_its_review_once_and_reads_every_figure_with_its_queue(served):
    tools, _, _ = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    flag(served)

    def explained(reply):
        return [notice['code'] for notice in reply.get('notices', ())].count('missing_code_references')

    both = rendered(tools['health'](include=['code_references', 'telemetry']))
    assert both['code_references'] == {**QUIET, 'flagged_memories': 1,
                                       'review': [{**NEVER_RETURNED, 'id': shown(record.id), 'missing': 1, 'since': ANY}]}
    assert explained(both) == 1
    # The explanation describes the review; it never changes how the service itself is doing.
    assert both['outcome'] == rendered(tools['health']())['outcome']
    figures = rendered(tools['health'](include=['telemetry']))
    assert 'code_references' not in figures
    assert explained(figures) == 0


def test_the_flagged_condition_says_flags_are_unknown_until_a_check_publishes(served):
    tools, _, _ = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    flagged = {'query': {'where': {'code_references': 'flagged'}}, 'workspaces': 'all'}

    page = rendered(tools['browse'](**flagged))
    assert not page.get('items')
    assert 'code_references_incomplete' in [notice['code'] for notice in page['notices']]
    flag(served)
    page = rendered(tools['browse'](**flagged))
    assert [item['id'] for item in page['items']] == [shown(record.id)]
    assert 'code_references_incomplete' not in [notice['code'] for notice in page['notices']]


def test_the_flagged_queue_is_read_once_until_a_memory_or_its_names_change(served, monkeypatch):
    from daecore.memory.code_references import support

    tools, _, store = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    flag(served)
    reads = []
    queue = support.NameSupportRead.queue

    def counted(view):
        reads.append(view)
        return queue(view)

    monkeypatch.setattr(support.NameSupportRead, 'queue', counted)
    flagged = {'query': {'where': {'code_references': 'flagged'}}, 'workspaces': 'all'}

    for _ in range(2):
        assert [item['id'] for item in rendered(tools['browse'](**flagged))['items']] == [shown(record.id)]
    assert len(reads) == 1
    # A new memory changes what could be flagged, so the queue is read again.
    remember(served, 'The builder uses `old_builder.py`.')
    assert [item['id'] for item in rendered(tools['browse'](**flagged))['items']] == [shown(record.id)]
    assert len(reads) == 2
    # An acknowledged disappearance no longer flags the memory.
    assert _acknowledge(tools, record, store, ['OldInstaller.py'])['outcome'] == 'acknowledged'
    assert not rendered(tools['browse'](**flagged)).get('items')
    assert len(reads) == 3


def test_saving_a_flagged_memory_again_waits_for_a_new_check_of_its_names(served):
    tools, _, store = served
    record = remember(served, 'The installer uses `OldInstaller.py`.')
    flag(served)
    flagged = {'query': {'where': {'code_references': 'flagged'}}, 'workspaces': 'all'}
    assert [item['id'] for item in rendered(tools['browse'](**flagged))['items']] == [shown(record.id)]

    # The same text saved again is a new assertion, which the next scan must check.
    assert store.remember('The installer uses `OldInstaller.py`.').disposition.value == 'reaffirmed'

    assert not rendered(tools['browse'](**flagged)).get('items')


def test_a_cursor_through_the_flagged_queue_ends_when_the_queue_changes(served):
    tools, _, store = served
    records = [remember(served, f'The installer uses `OldInstaller{number}.py`.') for number in range(21)]
    flag(served)
    flagged = {'query': {'where': {'code_references': 'flagged'}}, 'workspaces': 'all'}
    first = rendered(tools['browse'](**flagged))
    assert len(first['items']) == 20 and first['cursor']

    assert _acknowledge(tools, records[0], store, ['OldInstaller0.py'])['outcome'] == 'acknowledged'
    stale = rendered(tools['browse'](**flagged, cursor=first['cursor']))

    assert stale['error']['code'] == 'cursor_stale', stale
