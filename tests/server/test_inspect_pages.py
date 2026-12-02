"""Exact indexed text and related memory bodies remain reachable across pages."""
from __future__ import annotations

import hashlib
import json
from contextlib import closing

import pytest

from daecore.documents.identity import document_id, heading_id
from daecore.documents.outline import outline_document
from daecore.memory.correction import merge_records, supersede_record
from daecore.memory.correction_request import CorrectionRequest, Replacement
from daecore.memory.correction_state import review_retirement
from daecore.memory.records.contracts import MemoryEventType
from daecore.memory.records.remember import ReadoptionIntent
from daecore.memory.records.schema import MemoryEvent
from daecore.memory.records.succession import UNAVAILABLE_SUCCESSION
from daecore.storage.index import connections
from daecore.storage.index.document_writers import IndexedDocument, delete_document, write_document
from tests._helpers.evidence_ids import shown
from tests._helpers.memory_revisions import reviewed_revisions
from tests._helpers.memory_state import append_historical_events
from tests._helpers.replies import rendered
from tests._helpers.stored_corrections import seed_history
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _write(base, text, *, path='docs/read.md', records=False, scope='ws-test',
           origin='corpus', markdown=True, extraction=None, units=()):
    with closing(connections.open_db(base)) as conn:
        write_document(conn, IndexedDocument(
            workspace_id=scope, source_path=path, corpus_state='live', origin=origin, extraction=extraction,
            input_sha256=hashlib.sha256(text.encode()).hexdigest(),
            outline=None if records or units else outline_document(text, markdown=markdown),
            record_units=units or ((text,) if records else None),
        ))
        conn.commit()
    return document_id(scope, path)


def _pages(inspect, reference, **options):
    cursor = None
    for _ in range(100):
        reply = inspect(id=reference, cursor=cursor, **options)
        page = rendered(reply)
        assert page['outcome'] == 'served', page
        yield page, reply.content[0].text
        cursor = page.get('cursor')
        if cursor is None:
            return
    pytest.fail('inspection continuation did not finish')


@pytest.mark.parametrize('heading', [False, True])
@pytest.mark.parametrize('short', [False, True])
def test_document_and_heading_pages_reassemble_the_indexed_text(served, heading, short):
    tools, base, _store = served
    selected = '# Selected\n' + ('quoted "words" \\ 日本語 😀\n' * 2200) + '## Child\nchild text\n'
    text = 'file opening\n' + selected + '# Other\nnot selected\n'
    reference = _write(base, text)
    if heading:
        reference = heading_id('ws-test', 'docs/read.md', ('Selected',), 0)
    if short:
        reference = reference[:20]
    expected = selected if heading else text
    # The indexed snapshot is sufficient: this path is not a file on disk.
    pages = list(_pages(tools['inspect'], reference))
    assert len(pages) > 1
    offset = 0
    for page, wire in pages:
        assert len(wire.encode('utf-8')) <= 24_000
        assert page['offset_chars'] == offset
        assert page['original_chars'] == len(expected) and page['shortened'] is True
        assert page['source_path'] == 'docs/read.md'
        assert 'indexed snapshots' in page['evidence_policy']
        offset += len(page['content'])
    assert ''.join(page['content'] for page, _ in pages) == expected
    assert offset == len(expected)


def test_document_cursor_binds_text_but_survives_an_unchanged_rewrite(served):
    tools, base, _store = served
    text = '# Topic\n' + 'The original indexed text.\n' * 3000
    reference = _write(base, text)
    first = rendered(tools['inspect'](id=reference))
    assert first['outcome'] == 'served', first
    cursor = first['cursor']
    with closing(connections.open_db(base)) as conn:
        assert delete_document(conn, 'ws-test', 'docs/read.md')
        conn.commit()
    _write(base, text)
    continued = rendered(tools['inspect'](id=reference, cursor=cursor))
    assert continued['offset_chars'] == len(first['content'])
    _write(base, text.replace('original', 'changed'))
    stale = rendered(tools['inspect'](id=reference, cursor=cursor))
    assert stale['outcome'] == 'refused' and stale['error']['code'] == 'cursor_stale'
    assert 'content' not in stale


@pytest.mark.parametrize('suffix', ['csv', 'json', 'jsonl', 'ndjson', 'log'])
def test_a_records_file_reads_whole_as_browse_shows_it(served, suffix):
    tools, base, _store = served
    units = ('first record', 'second record', 'third record')
    reference = _write(base, '', path=f'rows.{suffix}', units=units)
    page = rendered(tools['inspect'](id=reference))
    assert page['outcome'] == 'served', page
    assert page['content'] == 'first record\n\nsecond record\n\nthird record'
    assert page['source_path'] == f'rows.{suffix}' and 'cursor' not in page
    listed = rendered(tools['browse'](query={'where': {'source_path': f'rows.{suffix}', 'id_prefix': ['doc_']},
                                             'include': ['full_text']}, workspaces='all'))
    whole, = listed['full_text']
    assert whole['content'] == page['content'] and not whole.get('shortened'), listed


def test_a_long_records_file_pages_to_its_end_and_its_cursor_binds_the_records(served):
    tools, base, _store = served
    units = tuple(f'{{"row": {index}, "text": "日本語 record"}}' for index in range(2_000))
    reference = _write(base, '', path='rows.jsonl', units=units)
    pages = list(_pages(tools['inspect'], reference))
    assert len(pages) > 1 and all(len(wire.encode('utf-8')) <= 24_000 for _, wire in pages)
    assert ''.join(page['content'] for page, _ in pages) == '\n\n'.join(units)
    cursor = pages[0][0]['cursor']
    _write(base, '', path='rows.jsonl', units=(*units[:-1], 'a changed last record'))
    stale = rendered(tools['inspect'](id=reference, cursor=cursor))
    assert stale['outcome'] == 'refused' and stale['error']['code'] == 'cursor_stale', stale


def test_exact_document_lookup_ignores_search_scope(served):
    tools, base, _store = served
    reference = _write(base, '# Old notes\nRetained indexed words.\n', path='archive/read.md')
    page = rendered(tools['inspect'](id=reference))
    assert page['outcome'] == 'served', page
    assert 'archived' not in page and page['content'].endswith('Retained indexed words.\n')
    # A workspace selection belongs to the link view: an exact read refuses it before reading.
    refused = rendered(tools['inspect'](id=reference, workspaces=['not a registered workspace']))
    assert (refused['outcome'], refused['error']['field']) == ('refused', 'workspaces')


def _family(store, contents):
    winner = store.remember('The consolidated statement for inspection.').record
    targets = [store.remember(content).record for content in contents]
    merge_records(store, [record.id for record in targets], CorrectionRequest(
        reason='Consolidate related statements.',
        expected_revisions=reviewed_revisions(store, [record.id for record in targets], winner=winner),
    ), replacement=Replacement(winner),
    )
    return winner, targets


def _replace(store, target, winner):
    return supersede_record(store, target.id, CorrectionRequest(
        reason='A later decision.',
        expected_revisions=reviewed_revisions(store, target.id, winner=store.get(winner.id)),
    ), replacement=Replacement(store.get(winner.id)))


def _chain(store, *words):
    records = [store.remember(f'The {word} statement.').record for word in words]
    for before, after in zip(records, records[1:], strict=False):
        _replace(store, before, after)
    return records


def _wording(*records):
    return {shown(record.id): record.content for record in records}


def test_inspect_pages_corrections_whose_predecessors_were_forgotten(served):
    tools, _base, store = served
    winner = store.remember('The surviving policy.').record
    targets = [store.remember(f'Old policy number {index}.').record for index in range(34)]
    corrections = {_replace(store, target, winner)['correction_id'] for target in targets}
    store.database.commit_erasure({target.id: target.incarnation_id for target in targets})

    def inspect(cursor=None):
        return rendered(tools['inspect'](id=winner.id, include=['lineage'], cursor=cursor))

    first = inspect()
    assert len(first['correction']['events']) == 4
    assert first['lineage']['events'] == []
    decisions = first['lineage']['corrections_with_forgotten_predecessors']
    assert len(decisions) == 32 and first['lineage']['complete'] is False
    second = inspect(first['cursor'])
    assert second['lineage']['complete'] and 'cursor' not in second
    decisions += second['lineage']['corrections_with_forgotten_predecessors']
    assert len(decisions) == 34
    assert {item['correction_id'] for item in decisions} == {shown(identity) for identity in corrections}
    assert all(item['at'] and item['reason'] == 'A later decision.' and item['replaced_forgotten'] == 1
               for item in decisions)
    assert all(shown(target.id) not in json.dumps(decisions) for target in targets)
    later = store.remember('One more previous policy.').record
    _replace(store, later, winner)
    store.database.commit_erasure({later.id: later.incarnation_id})
    assert inspect(first['cursor'])['error']['code'] == 'cursor_stale'


def test_forgotten_decisions_follow_the_last_full_page_of_surviving_relationships(served, monkeypatch):
    tools, _base, store = served
    monkeypatch.setattr('daecore.memory.read_facts.LINEAGE_RELATIONSHIPS', 2)
    winner, targets = _family(store, ['First earlier rule.', 'Second earlier rule.'])
    lost = store.remember('An earlier forgotten rule.').record
    correction = _replace(store, lost, winner)
    store.database.commit_erasure({lost.id: lost.incarnation_id})

    def inspect(cursor=None):
        return rendered(tools['inspect'](id=targets[0].id, include=['lineage'], cursor=cursor))

    first = inspect()
    assert not first['lineage']['complete'] and first['lineage']['relationships_shown'] == 2
    assert 'corrections_with_forgotten_predecessors' not in first['lineage']
    second = inspect(first['cursor'])
    assert second['lineage']['complete'] and not second['lineage']['events']
    only, = second['lineage']['corrections_with_forgotten_predecessors']
    assert only['correction_id'] == shown(correction['correction_id']) and only['replaced_forgotten'] == 1


def test_one_request_reads_every_version_of_a_chain(served):
    tools, _base, store = served
    first, second, third, last = _chain(store, 'first', 'second', 'third', 'last')
    newest = rendered(tools['inspect'](id=last.id, include=['lineage', 'bodies']))
    assert newest['bodies'] == _wording(first, second, third)
    assert newest['body_dates'].keys() == newest['bodies'].keys()
    assert newest['lineage']['relationships_total'] == 3
    # From inside a chain the versions on both sides count.
    middle = rendered(tools['inspect'](id=second.id, include=['bodies']))
    assert middle['bodies'] == _wording(first, third, last)


def test_a_merge_reads_each_target_from_either_side(served):
    tools, _base, store = served
    winner, targets = _family(store, ['One view.', 'Another view.'])
    assert rendered(tools['inspect'](id=winner.id, include=['bodies']))['bodies'] == _wording(*targets)
    assert rendered(tools['inspect'](id=targets[0].id, include=['bodies']))['bodies'] == _wording(targets[1], winner)


def _older_chain(store, *words):
    """Corrections saved before events named a replacement's exact copy, their stored links gone."""
    from tests._helpers.evidence_ids import corr_ref
    from tests._helpers.records import make_created_event, make_old_retirement, make_record

    newest = make_record(words[-1])
    at = newest.created_at
    records = [*(make_record(text, invalid_at=at, succession=UNAVAILABLE_SUCCESSION) for text in words[:-1]), newest]
    seed_history(store.database, records, [
        *(make_created_event(record.id, at=record.created_at) for record in records),
        *(make_old_retirement(before.id, winner_id=after.id, at=at, correction_id=corr_ref(f'older-{index}'),
                                authored=True)
          for index, (before, after) in enumerate(zip(records, records[1:], strict=False))),
    ])
    return records


def test_a_correction_without_its_stored_link_still_shows_its_wording(served):
    tools, _base, store = served
    target, winner = _older_chain(store, 'The older wording.', 'The wording that replaced it.')
    assert 'bodies' in rendered(tools['inspect'](id=winner.id))['more']
    assert rendered(tools['inspect'](id=winner.id, include=['bodies']))['bodies'] == _wording(target)
    assert rendered(tools['inspect'](id=target.id, include=['bodies']))['bodies'] == _wording(winner)


def test_an_old_chain_with_no_stored_links_reads_whole_from_either_end(served):
    tools, _base, store = served
    oldest, middle, newest = _older_chain(store, 'The oldest wording.', 'The middle wording.', 'The newest wording.')
    assert rendered(tools['inspect'](id=newest.id, include=['bodies']))['bodies'] == _wording(oldest, middle)
    assert rendered(tools['inspect'](id=oldest.id, include=['bodies']))['bodies'] == _wording(middle, newest)


def test_a_merge_stays_whole_when_only_its_correction_joins_the_targets(served):
    tools, _base, store = served
    winner, (first, second) = _family(store, ['The first merged view.', 'The second merged view.'])
    with store._locked():
        store.database.commit_erasure({winner.id: winner.incarnation_id})
    assert rendered(tools['inspect'](id=first.id, include=['bodies']))['bodies'] == _wording(second)
    assert rendered(tools['inspect'](id=second.id, include=['bodies']))['bodies'] == _wording(first)


def test_a_forgotten_middle_version_still_offers_the_wording_around_it(served):
    tools, _base, store = served
    first, middle, last = _chain(store, 'first', 'middle', 'last')
    with store._locked():
        store.database.commit_erasure({middle.id: middle.incarnation_id})
    assert 'bodies' in rendered(tools['inspect'](id=first.id))['more']
    assert rendered(tools['inspect'](id=first.id, include=['bodies']))['bodies'] == _wording(last)


@pytest.mark.parametrize('cycles', [4, 32], ids=['past the short summary', 'past the full summary'])
def test_older_wording_is_still_offered_however_much_history_follows_it(served, cycles):
    tools, _base, store = served
    old = store.remember('The earliest wording of the rule.').record
    rule = store.remember('The rule as it stands now.').record
    _replace(store, old, rule)
    for cycle in range(cycles):
        supersede_record(store, rule.id, CorrectionRequest(
            reason='It no longer applies.', expected_revisions=reviewed_revisions(store, rule.id)))
        review = review_retirement(store.database, rule.id)
        store.remember(rule.content, readopt=ReadoptionIntent(review.token, f'It applies again {cycle}.'))
    assert 'bodies' in rendered(tools['inspect'](id=rule.id))['more']
    assert rendered(tools['inspect'](id=rule.id, include=['bodies']))['bodies'] == _wording(old)


def test_a_retirement_with_no_replacement_offers_no_other_wording(served):
    tools, _base, store = served
    retired = store.remember('A claim retired outright.').record
    supersede_record(store, retired.id, CorrectionRequest(
        reason='It no longer applies.', expected_revisions=reviewed_revisions(store, retired.id)))
    assert 'bodies' not in rendered(tools['inspect'](id=retired.id))['more']
    assert not rendered(tools['inspect'](id=retired.id, include=['bodies'])).get('bodies')


def test_an_undone_correction_leaves_no_wording_behind(served):
    from daecore.memory.correction import revert_correction

    tools, _base, store = served
    kept = store.remember('The statement that stays.').record
    mistaken = store.remember('The statement replaced by mistake.').record
    operation = _replace(store, mistaken, kept)
    revert_correction(store, operation['correction_id'])
    assert 'bodies' not in rendered(tools['inspect'](id=kept.id))['more']
    assert not rendered(tools['inspect'](id=kept.id, include=['bodies'])).get('bodies')


def test_every_related_body_is_reachable_past_the_first_32(served):
    tools, _base, store = served
    winner, targets = _family(store, [f'Prior statement {index}.' for index in range(41)])
    default = rendered(tools['inspect'](id=winner.id))
    assert 'bodies' in default['more']
    pages = list(_pages(tools['inspect'], winner.id, include=['bodies']))
    assert len(pages) == 2
    assert [len(page['bodies']) for page, _ in pages] == [32, 9]
    bodies = {key: value for page, _ in pages for key, value in page['bodies'].items()}
    assert bodies == {shown(record.id): record.content for record in targets}
    assert sum(len(page['bodies']) for page, _ in pages) == len(bodies)
    by_id = {shown(record.id): record for record in targets}
    for page, _ in pages:
        assert page['body_dates'].keys() == page['bodies'].keys()
        for identity, dates in page['body_dates'].items():
            assert dates['time_basis'] == 'recorded'
            assert dates['recorded_at'] == by_id[identity].created_at.replace(microsecond=0).isoformat()


def test_an_oversized_body_is_whole_and_alone(served):
    tools, _base, store = served
    huge = '\x01' * (200 * 1024)
    winner, targets = _family(store, ['Small earlier claim.', huge, 'Another small earlier claim.'])
    pages = list(_pages(tools['inspect'], winner.id, include=['bodies']))
    bodies = {key: value for page, _ in pages for key, value in page['bodies'].items()}
    assert bodies == {shown(record.id): record.content for record in targets}
    oversized = [page for page, _ in pages if huge in page['bodies'].values()]
    assert len(oversized) == 1 and len(oversized[0]['bodies']) == 1
    for page, _ in pages:
        if page is not oversized[0]:
            assert len(json.dumps(page['bodies'], ensure_ascii=False, separators=(',', ':')).encode()) <= 24_000


@pytest.mark.parametrize(('event_count', 'body_count'), [(0, 41), (110, 2), (110, 41)])
def test_composite_cursor_does_not_repeat_a_finished_section(served, event_count, body_count):
    tools, _base, store = served
    winner, targets = _family(store, [f'Prior statement {index}.' for index in range(body_count)])
    if event_count:
        append_historical_events(store, [MemoryEvent(winner.id, MemoryEventType.REINFORCED, reason=f'entry {i}')
                                         for i in range(event_count)])
    # Exercise the longest request binding while both inner streams continue.
    include = ['events', 'bodies', 'delivered_queries', 'scores', 'lineage', 'lifecycle_details', 'hashes', 'provenance']
    pages = list(_pages(tools['inspect'], winner.id, include=include))
    bodies = [(key, value) for page, _ in pages for key, value in page.get('bodies', {}).items()]
    events = [row['event_id'] for page, _ in pages for row in page.get('events', {}).get('rows', [])]
    assert len(bodies) == len(targets) and dict(bodies) == {shown(r.id): r.content for r in targets}
    assert len(events) == len(set(events)) == len(store.subject_events_for_record(winner.id))
    finished = 'bodies' if event_count else 'events'
    assert finished not in pages[-1][0]
    assert all('cursor' not in page.get('events', {}) for page, _ in pages)
    assert all(len(page.get('cursor', '')) <= 2048 for page, _ in pages)


def test_composite_cursor_refuses_different_sections_or_reference(served):
    tools, _base, store = served
    winner, _ = _family(store, [f'Prior statement {index}.' for index in range(35)])
    first = rendered(tools['inspect'](id=winner.id, include=['events', 'bodies']))
    assert first['outcome'] == 'served', first
    cursor = first['cursor']
    other = store.remember('An unrelated record.').record
    for reference, include in ((winner.id, ['bodies']), (other.id, ['events', 'bodies'])):
        page = rendered(tools['inspect'](id=reference, include=include, cursor=cursor))
        assert page['outcome'] == 'refused' and page['error']['code'] == 'invalid_cursor'


@pytest.mark.parametrize('access', ['disabled', 'unregistered', 'unreadable'])
def test_document_pages_recheck_workspace_access_and_recover(served, access):
    from dataclasses import replace

    from daecore.workspace.registry import load_registry, registry_path, save_registry

    tools, base, _store = served
    reference = _write(base, '# Private\n' + 'Retained workspace text.\n' * 2000)
    first = rendered(tools['inspect'](id=reference))
    assert first['outcome'] == 'served', first
    cursor = first['cursor']
    path = registry_path()
    original = path.read_bytes()
    registry = load_registry()
    if access == 'unreadable':
        path.write_text('invalid TOML [', encoding='utf-8')
    else:
        entries = () if access == 'unregistered' else tuple(replace(entry, disabled=True) for entry in registry.workspaces)
        save_registry(replace(registry, workspaces=entries))
    for value in (reference, reference[:20]):
        for continuation in (None, cursor):
            page = rendered(tools['inspect'](id=value, cursor=continuation))
            assert page['outcome'] == ('error' if access == 'unreadable' else 'refused')
            assert page['error']['code'] == ('workspace_registry_unavailable' if access == 'unreadable'
                                             else 'not_found')
            assert page['error']['action_by'] == ('operator' if access == 'unreadable' else 'agent')
            assert page['error']['retryable'] is False
            assert 'content' not in page and 'Retained workspace text' not in repr(page)
    path.write_bytes(original)
    continued = rendered(tools['inspect'](id=reference[:20], cursor=cursor))
    assert continued['outcome'] == 'served' and continued['offset_chars'] == len(first['content'])


def test_imported_document_pages_recheck_source_consent(served, tmp_path):
    from types import SimpleNamespace

    from daecore.memory.consent import consent_state
    from daecore.sync.consent import grant_install_sources
    from tests._helpers.native_import import _revoke_consent

    tools, base, _store = served
    source_path = tmp_path / 'native'
    source_path.mkdir()
    source = SimpleNamespace(kind='codex', consent_key='imported:codex', workspace_id=None,
                             path=source_path, files=(), segment_key='')
    grant_install_sources([source])
    scope = consent_state()[source.consent_key]['source_id']
    reference = _write(base, '# Imported\n' + 'Provider snapshot.\n' * 2000,
                       path='notes.md', scope=scope, origin='imported')
    first = rendered(tools['inspect'](id=reference))
    assert first['outcome'] == 'served', first
    cursor = first['cursor']
    _revoke_consent(source)
    for value in (reference, reference[:20]):
        for continuation in (None, cursor):
            refused = rendered(tools['inspect'](id=value, cursor=continuation))
            assert refused['outcome'] == 'refused' and refused['error']['code'] == 'not_found'
            assert 'content' not in refused and 'Provider snapshot' not in repr(refused)


def test_bodies_keyset_survives_erasure_and_skips_unavailable_bodies(served):
    from daecore.memory.canonical.record_holds import PayloadFailure, create_hold

    tools, _base, store = served
    winner, targets = _family(store, [f'Prior statement {index}.' for index in range(40)])
    targets.sort(key=lambda record: record.id)
    first = rendered(tools['inspect'](id=winner.id, include=['bodies']))
    assert list(first['bodies']) == [shown(record.id) for record in targets[:32]]
    erased = [targets[31], targets[34]]
    with store._locked():
        store.database.commit_erasure({record.id: record.incarnation_id for record in erased})
    held = targets[35]
    conn = store.database._connection()
    raw = conn.execute('SELECT payload FROM records WHERE id=?', (held.id,)).fetchone()[0]
    create_hold(conn, record_id=held.id, raw_payload=raw,
                failure=PayloadFailure('payload_schema_invalid', held.schema_version), current_runtime_identity='test-held')
    conn.commit()
    continued = rendered(tools['inspect'](id=winner.id, include=['bodies'], cursor=first['cursor']))
    assert continued['outcome'] == 'served', continued
    assert continued['bodies'] == {shown(record.id): record.content for record in targets[32:]
                                  if record not in [*erased, held]}
    assert 'cursor' not in continued


def test_bodies_cursor_refuses_a_recreated_root(served):
    tools, _base, store = served
    winner, _targets = _family(store, [f'Prior statement {index}.' for index in range(35)])
    first = rendered(tools['inspect'](id=winner.id, include=['bodies']))
    with store._locked():
        store.database.commit_erasure({winner.id: winner.incarnation_id})
    recreated = store.remember(winner.content).record
    assert recreated.id == winner.id and recreated.incarnation_id != winner.incarnation_id
    refused = rendered(tools['inspect'](id=winner.id, include=['bodies'], cursor=first['cursor']))
    assert refused['outcome'] == 'refused' and refused['error']['code'] == 'cursor_stale'
    assert 'bodies' not in refused


def test_body_page_target_counts_json_escapes_and_continuation(served):
    tools, _base, store = served
    winner, targets = _family(store, [f'{i}: ' + '\x01日本語\\"\n' * 170 for i in range(12)])
    pages = list(_pages(tools['inspect'], winner.id, include=['bodies']))
    assert len(pages) > 1
    for page, _ in pages:
        selected = {key: page[key] for key in ('bodies', 'cursor') if key in page}
        assert len(json.dumps(selected, ensure_ascii=False, separators=(',', ':')).encode('utf-8')) <= 24_000
    assert {key: value for page, _ in pages for key, value in page['bodies'].items()} == {
        shown(record.id): record.content for record in targets}


def test_imported_memory_has_no_related_bodies_to_page(served, tmp_path):
    from types import SimpleNamespace

    from daecore.memory.consent import consent_state
    from daecore.memory.records.coordinates import Origin
    from daecore.sync.consent import grant_install_sources
    from tests._helpers.memory_state import set_exact_record_state
    from tests._helpers.records import make_record

    tools, _base, store = served
    path = tmp_path / 'native'
    path.mkdir()
    grant_install_sources([SimpleNamespace(kind='codex', consent_key='imported:codex', workspace_id=None,
                                          path=path, files=(), segment_key='')])
    record = make_record('An imported observation.', origin=Origin.IMPORTED, origin_subtype='codex',
                         metadata={'_daecore_source_id': consent_state()['imported:codex']['source_id']})
    set_exact_record_state(store, [record])
    page = rendered(tools['inspect'](id=record.id, include=['bodies', 'events']))
    assert page['outcome'] == 'served', page
    assert page['content'] == record.content and 'bodies' not in page and 'cursor' not in page


def test_shared_inspection_keeps_cli_document_text_and_bodies_unbounded(served, monkeypatch):
    from daecore.cli.commands.retrieval.inspection import render_inspection_markdown
    from daecore.retrieval.contracts import RetrievalRequest, RetrievalResponse
    from daecore.server.lifecycle import get_context
    from daecore.server.reads.execution import execute_inspection

    tools, base, store = served
    text = 'Exact plain text, with no live file.\n' * 2000
    reference = _write(base, text, path='notes.txt', markdown=False)
    monkeypatch.setattr(get_context(), 'searcher', lambda **_kwargs: pytest.fail('exact reads must not open a searcher'))
    execution = execute_inspection(RetrievalRequest.inspect(reference))
    response = RetrievalResponse.from_payload(execution.response.to_payload())
    assert response.inspection['document']['content'] == text
    assert text in render_inspection_markdown(response.inspection)
    page = rendered(tools['inspect'](id=reference))
    assert len(page['content']) < len(text) and page['cursor']
    winner, targets = _family(store, [f'Prior statement {index}.' for index in range(35)])
    payload = execute_inspection(RetrievalRequest.inspect(winner.id, include_bodies=True)).response.inspection
    assert payload['expanded_bodies'] == {record.id: record.content for record in targets}


def test_document_lookup_keeps_its_normalized_reference_when_paging(served):
    tools, base, _store = served
    text = 'Source text.\n' * 3000
    reference = _write(base, text)
    pages = list(_pages(tools['inspect'], f' {reference}\n'))
    assert ''.join(page['content'] for page, _ in pages) == text
    assert all(len(wire.encode('utf-8')) <= 24_000 for _, wire in pages)


@pytest.mark.parametrize('extension', ['pdf', 'docx', 'pptx', 'html'])
def test_extracted_document_pages_keep_source_locations(served, extension):
    tools, base, _store = served
    path = f'docs/extracted.{extension}'
    from tests._helpers.extracted_documents import native_outline

    outline = native_outline(extension, 'Guide', 'Extracted words.\n' * 2500, {'page': 1})
    text = outline.text
    extraction = {'format': extension, 'class': 'native_text', 'contract': 2, 'input_sha256': 'a' * 64,
                  'sections': [{'heading': 'Guide', 'location': {'page': 1}}]}
    with closing(connections.open_db(base)) as conn:
        write_document(conn, IndexedDocument(workspace_id='ws-test', source_path=path, corpus_state='live',
                                             input_sha256='a' * 64, outline=outline, extraction=extraction))
        conn.commit()
    reference = heading_id('ws-test', path, ('Guide',), 0)
    pages = list(_pages(tools['inspect'], reference))
    assert len(pages) > 1 and ''.join(page['content'] for page, _ in pages) == text
    for page, wire in pages:
        assert page['source_document'] == {key: value for key, value in extraction.items() if key != 'sections'} | {
            'locations': [{'page': 1}]}
        assert page['section_path'] == 'Guide' and len(wire.encode('utf-8')) <= 24_000


def test_a_page_of_a_long_document_never_renders_more_text_than_fits(served, monkeypatch):
    """No page can hold more characters than its byte budget, so fitting never renders
    a longer slice of a large document than that."""
    from daecore.server.reads import inspection_pages

    tools, base, _store = served
    reference = _write(base, '# Long\n' + 'plain words for paging\n' * 50_000)
    tried = []
    size = inspection_pages.serialized_size

    def measured(packet, *args, **kwargs):
        tried.append(len(packet['inspection']['document']['content']))
        return size(packet, *args, **kwargs)

    monkeypatch.setattr(inspection_pages, 'serialized_size', measured)
    page = rendered(tools['inspect'](id=reference))
    assert page['outcome'] == 'served' and page['shortened'] is True
    assert max(tried) <= inspection_pages.INSPECTION_BUDGET_BYTES


def _without(reply, *keys):
    return {key: value for key, value in reply.items() if key not in {'duration_ms', *keys}}


def test_a_memory_shows_its_own_text_on_its_first_page_only_and_never_when_left_out(served):
    tools, _base, store = served
    winner, _targets = _family(store, [f'Prior statement {index}.' for index in range(41)])
    (first, _), (later, _) = _pages(tools['inspect'], winner.id, include=['bodies'])
    assert first['content'] == winner.content and 'content' not in later
    assert later['memory_revision'] == first['memory_revision'] and len(later['bodies']) == 9

    whole = rendered(tools['inspect'](id=winner.id))
    left_out = rendered(tools['inspect'](id=winner.id, body=False))
    # Only the text goes; every fact about the memory stays.
    assert _without(left_out) == _without(whole, 'content')
    refused = rendered(tools['inspect'](id=winner.id, links=True, body=False))
    assert (refused['outcome'], refused['error']['code'], refused['error']['field']) == (
        'refused', 'invalid_request', 'body')


def test_a_passage_or_document_without_its_text_keeps_every_other_fact(served):
    from daecore.storage.index import chunk_projection
    from tests._helpers.chunks import make_chunk, project_chunks

    tools, base, _store = served
    with closing(connections.open_db(base)) as conn:
        chunk, = project_chunks([make_chunk('A passage read without its words.', source_path='docs/item.md')])
        rowid = chunk_projection.insert_chunk(conn, chunk=chunk, embedding=[1., 0., 0.], now_epoch=0)
        passage = conn.execute('SELECT id FROM chunks WHERE rowid=?', (rowid,)).fetchone()[0]
        conn.commit()
    whole = rendered(tools['inspect'](id=passage, include=['occurrence']))
    assert _without(rendered(tools['inspect'](id=passage, include=['occurrence'], body=False))) == _without(
        whole, 'content')

    text = '# Long\n' + 'plain words for paging\n' * 5_000
    document = rendered(tools['inspect'](id=_write(base, text), body=False))
    # A document's page is its text: without it the reply gives its length, and no next page.
    assert document['original_chars'] == len(text) and document['source_path'] == 'docs/read.md'
    assert not {'content', 'offset_chars', 'shortened', 'cursor'} & set(document)


def test_a_document_too_large_to_describe_within_a_reply_is_refused_with_or_without_its_text(served):
    tools, base, _store = served
    # A heading whose title alone is larger than a reply.
    title = 'Heading ' * 3_125 + 'end'
    _write(base, f'# {title}\nShort text.\n')
    reference = heading_id('ws-test', 'docs/read.md', (title,), 0)
    for body in (True, False):
        refused = rendered(tools['inspect'](id=reference, body=body))
        assert refused['error']['code'] == 'document_too_large', (body, refused)
        assert 'passages' in refused['error']['action'], refused


def test_a_page_of_other_wording_reads_only_the_bodies_it_can_show(served, monkeypatch):
    from daecore.server.reads.inspection_pages import INSPECTION_BODY_LIMIT

    tools, _base, store = served
    winner, targets = _family(store, [f'Prior statement {index}.' for index in range(41)])
    # A read's pooled reader is the store database's own kind.
    database = type(store.database)
    observed = []
    observe = database.observe_record

    def counted(reader, record_id):
        observed.append(record_id)
        return observe(reader, record_id)

    monkeypatch.setattr(database, 'observe_record', counted)
    related = {record.id for record in targets}
    shown, reads = {}, []
    for page, _ in _pages(tools['inspect'], winner.id, include=['bodies']):
        shown.update(page['bodies'])
        reads.append(sum(identity in related for identity in observed))
        observed.clear()
    # Each page reads one body more than it holds, to know whether more remain.
    assert reads == [INSPECTION_BODY_LIMIT + 1, 9]
    assert len(shown) == len(related)


@pytest.mark.parametrize('include', [
    [], ['events'], ['delivered_queries', 'lifecycle_details', 'hashes', 'provenance'], ['lineage', 'bodies'],
    ['events', 'delivered_queries', 'lineage', 'lifecycle_details', 'hashes', 'bodies', 'provenance',
     'code_references'],
])
def test_reading_only_the_sections_asked_for_changes_no_reply(served, monkeypatch, include):
    from daecore.server.reads import execution as read_execution

    tools, _base, store = served
    winner, _targets = _family(store, [f'Prior statement {index}.' for index in range(41)])
    lean = [_without(page) for page, _ in _pages(tools['inspect'], winner.id, include=include)]
    read = read_execution.execute_inspection
    # The same pages, with every section read in full.
    monkeypatch.setattr(read_execution, 'execute_inspection',
                        lambda request, *, sections=None, **options: read(request, **options))
    assert [_without(page) for page, _ in _pages(tools['inspect'], winner.id, include=include)] == lean
