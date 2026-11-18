"""How a memory ended, and the records a fact cannot describe, count and list as the same sets."""
from datetime import UTC, datetime, timedelta

import pytest

from daecore import read_vocabulary as vocabulary
from daecore.memory.correction import merge_records, revert_correction, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.filter_request import compile_filters
from daecore.memory.filtering import FilterError
from daecore.server.reads.exact import Request, fetch_stats, read_exact_page
from tests._helpers.evidence_ids import shown
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.records import commit_test_records, make_record, source_id_fixture
from tests._helpers.replies import rendered
from tests.server._link_fixture import served as served
from tests.server.test_exact_search import exact_population as exact_population

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
NOW = datetime(2026, 11, 9, 12, tzinfo=UTC)


def _buckets(served, where, dimension):
    packet = rendered(served.stats(query={'where': where, 'group': [dimension]}, workspaces=['test']))
    return {row['key'][dimension]: row['records'] for row in packet['groups']['buckets']}


def _listed(served, where):
    return {item['id'] for item in rendered(served.browse(query={'where': where}, workspaces=['test'])).get('items', [])}


def _retire(served, record, *, replacement=None, at=NOW):
    return supersede_record(served.store, record.id, CorrectionRequest(
        reason='The wording no longer holds.', now=at,
        expected_revisions=reviewed_revisions(served.store, record.id, winner=replacement),
    ), **({'replacement': Replacement(replacement)} if replacement is not None else {}))


def test_each_way_a_memory_ended_counts_and_lists_the_same_memories(served):
    old = served.store.remember('The former setting.', now=NOW).record
    new = served.store.remember('The replacement setting.', now=NOW).record
    dropped = served.store.remember('Advice withdrawn outright.', now=NOW).record
    _retire(served, old, replacement=new, at=NOW + timedelta(seconds=1))
    _retire(served, dropped, at=NOW + timedelta(seconds=2))
    everything = {'id_prefix': ['mem_'], 'state': 'all'}
    expected = {
        'retired_how': {'replaced': {shown(old.id)}, 'retired_outright': {shown(dropped.id)},
                        'inapplicable': {shown(new.id)}},
        'state': {'retired': {shown(old.id), shown(dropped.id)}, 'current': {shown(new.id)}},
    }
    for dimension, groups in expected.items():
        assert _buckets(served, everything, dimension) == {key: len(ids) for key, ids in groups.items()}
    for key, ids in expected['retired_how'].items():
        assert _listed(served, {**everything, 'retired_how': [key]}) == ids
    for key, ids in expected['state'].items():
        assert _listed(served, {'id_prefix': ['mem_'], 'state': key}) == ids
    # Several ways select any of them.
    assert _listed(served, {**everything, 'retired_how': ['replaced', 'retired_outright']}) == {
        shown(old.id), shown(dropped.id)}
    # Passages are always current, so they count and list beside current memory, never under a retirement.
    with_passages = _buckets(served, {'state': 'all'}, 'retired_how')
    assert {key: with_passages[key] for key in ('replaced', 'retired_outright')} == {'replaced': 1, 'retired_outright': 1}
    unretired = _listed(served, {'state': 'all', 'retired_how': ['inapplicable']})
    assert with_passages['inapplicable'] == len(unretired) and shown(new.id) in unretired
    assert any(reference.startswith('corp_') for reference in unretired)


def test_a_retirement_asked_of_current_memory_is_refused_not_answered_empty():
    """The default state is current, where no retirement exists; an empty answer would read as none retired."""
    with pytest.raises(FilterError, match='set state to retired or all'):
        compile_filters({'retired_how': ['replaced']}, resolve_workspace=lambda name: name)
    for where in ({'retired_how': ['inapplicable']}, {'retired_how': ['replaced', 'inapplicable']},
                  {'state': 'retired', 'retired_how': ['replaced']}):
        assert compile_filters(where, resolve_workspace=lambda name: name).retired_how == tuple(where['retired_how'])


def test_a_merge_is_named_by_its_decision_even_when_the_winner_cannot_be_read(served):
    from tests.server.test_link_consistency import hold

    first, second, winner = [served.store.remember(words).record
                             for words in ('First fragment.', 'Second fragment.', 'Unified account.')]
    merge_records(served.store, [first.id, second.id], CorrectionRequest(
        reason='One account combines both fragments.',
        expected_revisions=reviewed_revisions(served.store, [first.id, second.id, winner.id]),
    ), replacement=Replacement(winner))
    hold(served, winner.id)
    retired = {'id_prefix': ['mem_'], 'state': 'retired'}
    assert _buckets(served, retired, 'retired_how') == {'merged': 2}
    assert _listed(served, {**retired, 'retired_how': ['merged']}) == {shown(first.id), shown(second.id)}


def test_an_undone_correction_no_longer_names_how_a_memory_ended(served):
    record = served.store.remember('Advice that was withdrawn and then restored.', now=NOW).record
    correction = _retire(served, record, at=NOW + timedelta(seconds=1))
    assert _buckets(served, {'id_prefix': ['mem_'], 'state': 'all'}, 'retired_how') == {'retired_outright': 1}
    revert_correction(served.store, correction['correction_id'], now=NOW + timedelta(seconds=2))
    assert _buckets(served, {'id_prefix': ['mem_'], 'state': 'all'}, 'retired_how') == {'inapplicable': 1}


def test_an_old_notice_distinguishes_an_absent_winner_from_an_explicit_retirement(exact_population):
    """An explicit empty winner records an outright retirement. An absent field leaves the reason unknown."""
    from daecore.memory.records.contracts import MemoryEventType
    from tests._helpers.historical_memory_event import HistoricalEvent as MemoryEvent

    _, database, deps = exact_population
    silent, outright = [make_record(f'Owned history {index}.', invalid_at=NOW) for index in range(2)]
    commit_test_records(database, [silent, outright], [
        MemoryEvent(record_id=silent.id, event_type=MemoryEventType.SUPERSEDED, created_at=NOW,
                    reason='Retired in an early cleanup.'),
        MemoryEvent(record_id=outright.id, event_type=MemoryEventType.SUPERSEDED, created_at=NOW,
                    reason='Retired with no replacement.', metadata={'winner_id': None}),
    ])
    retired = compile_filters({'id_prefix': ['mem_'], 'state': 'retired'}, resolve_workspace=lambda name: name)
    report = fetch_stats(Request(retired, group=('retired_how',)), **deps)
    named = {row['key']['retired_how']: row['records'] for row in report['groups']['buckets']}
    assert named == {'unknown': 1, 'retired_outright': 1}
    for kind, record in (('unknown', silent), ('retired_outright', outright)):
        where = compile_filters({'id_prefix': ['mem_'], 'state': 'retired', 'retired_how': [kind]},
                                resolve_workspace=lambda name: name)
        assert [match.id for match in read_exact_page(Request(where), **deps).matches] == [record.id]


def test_a_memory_whose_retirement_is_unknown_still_lists_with_its_history(served):
    """Lineage reads the silent event as before, so the listing renders; only the retirement name differs."""
    from daecore.memory.records.contracts import MemoryEventType
    from tests._helpers.evidence_ids import corr_ref
    from tests._helpers.historical_memory_event import HistoricalEvent as MemoryEvent

    silent = make_record('Owned history from an early cleanup.', invalid_at=NOW)
    commit_test_records(served.store.database, [silent], [MemoryEvent(
        record_id=silent.id, event_type=MemoryEventType.SUPERSEDED, created_at=NOW,
        reason='Retired in an early cleanup.', metadata={'correction_id': corr_ref('old notice')})])
    retired = {'id_prefix': ['mem_'], 'state': 'retired'}
    assert _buckets(served, retired, 'retired_how') == {'unknown': 1}
    assert _listed(served, {**retired, 'retired_how': ['unknown']}) == {shown(silent.id)}


def test_an_imported_memory_is_never_retired(exact_population):
    """An import its source withdrew is deleted, so every import reads as current with no retirement."""
    _, database, deps = exact_population
    commit_test_records(database, [make_record('Imported text.', origin='imported')])
    deps['policy_snapshot']()['consent'] = {'imported:codex': {'enabled': True, 'source_id': source_id_fixture()}}
    everything = compile_filters({'id_prefix': ['imp_'], 'state': 'all'}, resolve_workspace=lambda name: name)
    for dimension, expected in (('retired_how', {'inapplicable': 1}), ('state', {'current': 1})):
        report = fetch_stats(Request(everything, group=(dimension,)), **deps)
        assert {row['key'][dimension]: row['records'] for row in report['groups']['buckets']} == expected


@pytest.mark.parametrize('field', ['lifecycle', 'tier'])
def test_inapplicable_selects_exactly_the_records_a_fact_cannot_describe(served, field):
    """Retired memory and passages follow no lifecycle, so they count and list under inapplicable, never unknown."""
    live = served.store.remember('Current text follows its deadlines.', now=NOW).record
    gone = served.store.remember('Retired text follows none.', now=NOW).record
    _retire(served, gone, at=NOW + timedelta(seconds=1))
    everything = {'state': 'all'}
    counts = _buckets(served, everything, field)
    apart = _listed(served, {**everything, field: vocabulary.INAPPLICABLE})
    assert counts[vocabulary.INAPPLICABLE] == len(apart)
    assert shown(gone.id) in apart and shown(live.id) not in apart
    assert any(reference.startswith('corp_') for reference in apart), 'passages cannot carry the fact either'
    # Every other value of the field belongs to current owned memory alone.
    described = set().union(*(_listed(served, {**everything, field: value})
                              for value in vocabulary.field(vocabulary.WHERE, field).values
                              if value != vocabulary.INAPPLICABLE))
    assert shown(live.id) in described and not described & apart
    assert all(reference.startswith('mem_') for reference in described)
    assert sum(counts.values()) == len(apart) + len(described)


def test_only_a_field_that_has_the_value_reads_inapplicable_as_what_cannot_carry_it():
    """A file that happens to be called inapplicable is still a named file, which no passage carries."""
    named = compile_filters({'named_file': 'inapplicable'}, resolve_workspace=lambda name: name)
    asked = compile_filters({'lifecycle': 'inapplicable'}, resolve_workspace=lambda name: name)
    assert named.excluded_by('corp_') == 'named_file' and not named.wants_corpus
    assert asked.excluded_by('corp_') is None and asked.wants_corpus
