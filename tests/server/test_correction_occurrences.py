"""A genuine return to retained wording is a new correction of the same memory."""
from __future__ import annotations

import pytest

from daecore.memory.annotation_writes import annotate_record
from daecore.memory.citation_upkeep import read_citation
from daecore.memory.correction_state import resolve_successor
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.citations import CitationInput
from daecore.memory.records.contracts import memory_id
from tests._helpers.evidence_ids import shown, stored
from tests._helpers.memory_revisions import reviewed_revisions, reviewed_targets
from tests._helpers.replies import shown_packet
from tests.server.test_recall_support import _write
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def _replace(tools, store, target, content, reason):
    target_state = store.observe(target)
    winner = store.observe(memory_id(content))
    return shown_packet(tools['correct_memory'](
        operation='replace', targets=[{'id': target, 'memory_revision': target_state.memory_revision}],
        replacement_revision=winner.memory_revision if winner else None,
        new_content=content, correction_reason=reason, model=None,
    ))


def _return_to_retained(tools, store):
    source = store.remember('The configuration documents port 3001.').record
    original = store.remember('Use port 3001.', citations=(CitationInput(source.id),)).record
    annotate_record(store, original.id, content='Confirmed against the original configuration.',
                    expected_revisions=reviewed_revisions(store, original.id))
    original = store.get(original.id)
    citing = store.remember('The startup procedure follows the saved port policy.',
                            citations=(CitationInput(original.id),)).record
    first = _replace(tools, store, original.id, 'Use port 3002.', 'The policy changed.')
    assert first['ok'], first
    retired = store.observe(original.id)
    replacement = store.get(memory_id('Use port 3002.'))
    assert read_citation(citing.citations[0], None, store.get, lambda _record: True).status == 'gone'
    second = _replace(tools, store, replacement.id, original.content, 'Choose the earlier port again.')
    assert second['ok'], second
    return original, replacement, citing, retired, first, second


def test_reopening_keeps_dated_context_and_restores_unchanged_citation_resolution(served):
    tools, _base, store = served
    original, replacement, citing, retired, first, second = _return_to_retained(tools, store)

    current = store.observe(original.id)
    closed = store.get(replacement.id)
    assert current.record.id == original.id and current.record.incarnation_id == original.incarnation_id
    assert current.record.is_current and current.record.superseded_by is None
    assert not closed.is_current and closed.superseded_by == original.id
    assert current.record.content == original.content and current.record.created_at == original.created_at
    assert current.record.metadata['annotations'] == original.metadata['annotations']
    assert current.record.citations == original.citations
    assert read_citation(citing.citations[0], None, store.get, lambda _record: True).status == 'current'
    assert first['correction_id'] != second['correction_id']
    assert second['id'] == shown(original.id) and current.memory_revision != retired.memory_revision
    assert store.database.correction_events(stored(store, first['correction_id']))
    assert store.database.correction_events(stored(store, second['correction_id']))


def test_undo_of_reopening_restores_prior_states_without_deleting_either_record(served):
    tools, _base, store = served
    original, replacement, citing, retired, _first, second = _return_to_retained(tools, store)
    result = shown_packet(tools['revert_correction'](correction_id=second['correction_id'], model=None))
    assert result['ok'], result

    restored = store.observe(original.id)
    assert not restored.record.is_current
    assert restored.record.invalid_at == retired.record.invalid_at
    assert restored.record.superseded_by == replacement.id
    assert restored.record.content == original.content
    assert restored.record.metadata['annotations'] == original.metadata['annotations']
    assert restored.record.citations == original.citations
    assert restored.record.linked_memory_ids == retired.record.linked_memory_ids
    assert restored.record.dormancy_basis_event_id == retired.record.dormancy_basis_event_id
    assert restored.memory_revision != retired.memory_revision
    assert store.get(replacement.id).is_current
    assert read_citation(citing.citations[0], None, store.get, lambda _record: True).status == 'gone'


def test_reopening_requires_the_current_endpoint_not_an_unrelated_target(served):
    tools, _base, store = served
    original = store.remember('Use port 4001.').record
    unrelated = store.remember('Keep application logs for one week.').record
    assert _replace(tools, store, original.id, 'Use port 4002.', 'The first new policy.')['ok']
    middle = memory_id('Use port 4002.')
    assert _replace(tools, store, middle, 'Use port 4003.', 'The next policy.')['ok']
    endpoint = memory_id('Use port 4003.')
    before = [record.to_dict() for record in store.list_records(include_inactive=True)]
    events = store.list_events()

    refused = _replace(tools, store, unrelated.id, original.content, 'Return to the first policy.')
    assert not refused['ok'] and refused['code'] == 'current_replacement_required'
    assert shown(endpoint) in refused['error']
    assert [record.to_dict() for record in store.list_records(include_inactive=True)] == before
    assert store.list_events() == events

    accepted = _replace(tools, store, endpoint, original.content, 'Return to the first policy.')
    assert accepted['ok'], accepted
    route = resolve_successor(store.get(middle), store.get)
    assert route.state == 'current' and route.last_available.id == original.id
    assert store.get(original.id).superseded_by is None


def test_merging_into_retained_wording_restores_every_target_on_safe_undo(served):
    tools, _base, store = served
    original = store.remember('Use the documented retry policy.').record
    assert _replace(tools, store, original.id, 'Use three retry attempts.', 'The retry policy changed.')['ok']
    replacement = store.observe(memory_id('Use three retry attempts.'))
    peer = store.remember('Retries should follow the current policy.').record
    retired = store.observe(original.id)
    result = shown_packet(tools['correct_memory'](
        operation='merge', targets=reviewed_targets(store, [replacement.record.id, peer.id]),
        new_content=original.content, replacement_revision=retired.memory_revision,
        correction_reason='Return both claims to the documented policy.', model=None,
    ))
    assert result['ok'], result
    assert store.get(original.id).is_current
    assert all(store.get(target).superseded_by == original.id for target in (replacement.record.id, peer.id))

    undone = shown_packet(tools['revert_correction'](correction_id=result['correction_id'], model=None))
    assert undone['ok'], undone
    assert all(store.get(target).is_current for target in (replacement.record.id, peer.id))
    assert store.get(original.id).invalid_at == retired.record.invalid_at
    assert store.get(original.id).superseded_by == replacement.record.id


def test_explicit_merge_can_cross_workspace_origins_without_rewriting_them(served):
    tools, _base, store = served
    first = store.remember('Every retry uses the documented policy.', author=MemoryAuthor(workspace_id='ws-first')).record
    second = store.remember('The documented policy governs retries.', author=MemoryAuthor(workspace_id='ws-second')).record
    result = shown_packet(tools['correct_memory'](
        operation='merge', targets=reviewed_targets(store, [first.id, second.id]),
        new_content='Use the documented retry policy.', correction_reason='The two memories state the same rule.',
        model=None,
    ))
    assert result['ok'], result
    winner = store.get(memory_id('Use the documented retry policy.'))
    assert winner.is_current
    assert store.get(first.id).workspace_id == 'ws-first'
    assert store.get(second.id).workspace_id == 'ws-second'
    assert all(store.get(target).superseded_by == winner.id for target in (first.id, second.id))
    # Their different predecessor wording is not an independent exact-text
    # assertion of the winner by either workspace.
    assert not {'ws-first', 'ws-second'} & set(winner.metadata.get('corroboration_origins', ()))


@pytest.mark.parametrize('kind', ['citation', 'retired_citation', 'body', 'encoded_body', 'alternate', 'note', 'encoded_note',
                                 'source'])
def test_reopening_undo_preserves_new_retained_references(served, kind):
    tools, base, store = served
    original, _replacement, _citing, _retired, _first, second = _return_to_retained(tools, store)
    holder = store.remember('A later decision depends on the chosen port.').record
    named = holder
    if kind in {'citation', 'retired_citation'}:
        holder = store.remember(holder.content, citations=(CitationInput(original.id),)).record
        if kind == 'retired_citation':
            retired = shown_packet(tools['correct_memory'](
                operation='retire', targets=reviewed_targets(store, [holder.id]),
                correction_reason='Keep this as history.', model=None,
            ))
            assert retired['ok'], retired
    elif kind in {'body', 'encoded_body'}:
        reference = shown(original.id)
        if kind == 'encoded_body':
            reference = f'[port]({reference.replace("_", "%5F")})'
        named = store.remember(f'The new startup procedure follows {reference}.').record
    elif kind == 'alternate':
        named = store.remember('A retained deployment instruction.', metadata={
            'alternate_phrasings': [f'The deployment follows {shown(original.id)}.'],
        }).record
    elif kind in {'note', 'encoded_note'}:
        reference = shown(original.id)
        if kind == 'encoded_note':
            reference = f'<a href="{reference.replace("_", "&#95;")}">port</a>'
        note = shown_packet(tools['annotate_memory'](
            id=holder.id, memory_revision=store.observe(holder.id).memory_revision,
            content=f'The new procedure relies on {reference}.', model=None,
        ))
        assert note['ok'], note
    else:
        _write(base, f'# Deployment\n\nUse {shown(original.id)} for the port decision.\n')
    before = [record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()

    refused = shown_packet(tools['revert_correction'](correction_id=second['correction_id'], model=None))

    assert not refused['ok'] and refused['code'] == 'correction_has_dependents', refused
    # The refusal names the work by its kind: a memory, a note on one, or an indexed file.
    found = {(blocker['message'], blocker.get('id')) for blocker in refused['blockers']}
    if kind == 'source':
        assert any(message == 'This indexed file names the replacement.' for message, _id in found), found
    else:
        sentence = ('A note on this memory names the replacement.' if kind in {'note', 'encoded_note'}
                    else 'This memory names, cites or links to the replacement.')
        assert (sentence, shown(named.id)) in found, found
    assert ([record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()) == before


def test_an_unrelated_note_does_not_turn_an_older_citation_into_a_new_dependency(served):
    tools, _base, store = served
    original, replacement, citing, _retired, _first, second = _return_to_retained(tools, store)
    annotate_record(store, citing.id, content='The deployment checklist also includes log rotation.',
                    expected_revisions=reviewed_revisions(store, citing.id))

    undone = shown_packet(tools['revert_correction'](correction_id=second['correction_id'], model=None))

    assert undone['ok'], undone
    assert store.get(replacement.id).is_current and not store.get(original.id).is_current
    assert store.get(citing.id).metadata['annotations'][0]['content'].endswith('log rotation.')


@pytest.mark.parametrize('work', ['note', 'citation', 'reaffirmation'])
def test_reopening_undo_preserves_later_authored_work_on_the_reopened_memory(served, work):
    tools, _base, store = served
    original, _replacement, _citing, _retired, _first, second = _return_to_retained(tools, store)
    if work == 'note':
        annotate_record(store, original.id, content='A later independent qualification.',
                        expected_revisions=reviewed_revisions(store, original.id))
    elif work == 'citation':
        evidence = store.remember('A new independent validation of the port.').record
        store.remember(original.content, citations=(CitationInput(evidence.id),))
    else:
        store.remember(original.content)
    before = [record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()

    refused = shown_packet(tools['revert_correction'](correction_id=second['correction_id'], model=None))

    assert not refused['ok'] and refused['code'] == 'correction_has_dependents', refused
    assert ([record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()) == before


@pytest.mark.parametrize('case', ['unsplit', 'split', 'missing_parent', 'independent', 'missing_document',
                                'missing_children', 'partial_children', 'missing_units'])
def test_record_source_dependencies_need_whole_retained_text(served, case):
    from contextlib import closing
    from hashlib import sha256

    from daecore.storage.index import chunk_projection, connections
    from daecore.storage.index.document_writers import IndexedDocument, write_document
    from tests._helpers.chunk_geometry import character_geometry
    from tests._helpers.chunks import make_chunk, project_chunks

    tools, base, store = served
    original, _replacement, _citing, _retired, _first, second = _return_to_retained(tools, store)
    split = case not in {'unsplit', 'missing_document'}
    linked = case != 'independent'
    retain_parent = case != 'missing_parent'
    document = case != 'missing_document'
    text = f'{{"policy": "{shown(original.id) if linked else "independent words"}"}}'
    projection = character_geometry(8 if split else 1024).project(project_chunks([
        make_chunk(text, source_path='docs/policy.json', section_path='policy'),
        make_chunk('Other.', source_path='docs/policy.json', section_path='unrelated'),
    ]))
    parent_id = projection.passages[0]['parent_id']
    with closing(connections.open_db(base)) as connection:
        if document:
            write_document(connection, IndexedDocument(
                workspace_id='ws-test', source_path='docs/policy.json', corpus_state='live',
                input_sha256=sha256(text.encode()).hexdigest(), outline=None,
                record_units=(text, 'Other.'),
            ))
        if retain_parent:
            for parent in projection.overflow_parents:
                chunk_projection.stage_chunk_parent(connection, chunk=parent, now_epoch=1)
        for passage in projection.passages:
            if passage['parent_id'] == parent_id and (case == 'missing_children'
                                                     or case == 'partial_children' and passage['passage_ordinal'] == 0):
                continue
            chunk_projection.stage_chunk(connection, chunk=passage, now_epoch=1)
        if case == 'missing_units':
            from daecore.storage.index.payloads import payloads

            invalid = payloads(connection).stage(b'{"schema_version":1,"units":[]}')
            connection.execute("UPDATE documents SET record_units_ref_bytes=? WHERE format='records'", (invalid,))
        connection.commit()
    before = [record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()

    result = shown_packet(tools['revert_correction'](correction_id=second['correction_id'], model=None))

    if not linked:
        assert result['ok'], result
    else:
        assert not result['ok'], result
        # Complete parser units still prove a link when search fragments or an
        # overflow parent are incomplete. Missing source evidence remains a refusal.
        assert result['code'] == ('correction_has_dependents' if case in {'unsplit', 'split', 'missing_parent', 'partial_children'}
                                  else 'correction_isolation_unavailable')
        assert ([record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()) == before


@pytest.mark.parametrize('suffix', ['.jsonl', '.json', '.csv'])
def test_source_link_crossing_a_passage_boundary_still_blocks_undo(served, tmp_path, suffix,
                                                                    index_and_store_write_authority):
    import csv
    import hashlib
    import json
    from contextlib import closing
    from pathlib import Path
    from types import SimpleNamespace

    from daecore.config import Config, LiveReindexConfig, SourceConfig
    from daecore.documents.identity import document_id
    from daecore.documents.links import written_links
    from daecore.documents.readers import file_reader
    from daecore.retrieval import file_ingest
    from daecore.retrieval.rebuild import build_global_index
    from daecore.server.lifecycle import get_context
    from daecore.storage.index import connections
    from daecore.storage.index.document_reads import retained_document_texts
    from daecore.workspace.registry import load_registry
    from tests._authority_fixtures import sync_authority_with_registry
    from tests._helpers.chunk_geometry import character_geometry
    from tests._helpers.model_stubs import model_free_release_stack

    tools, base, store = served
    original, _replacement, _citing, _retired, _first, second = _return_to_retained(tools, store)
    geometry = character_geometry(1024)
    registry = load_registry()
    root = Path(registry.get('ws-test').root_path)
    path = root / ('record' + suffix)
    sync_authority_with_registry({'ws-test': f'[[workspace."ws-test".sources]]\nname = "records"\npath = "{path.name}"\n'})

    def names_target(texts):
        return any(original.id.startswith(link.target) for text in texts
                   for link in written_links(text, markdown_text=False, id_mentions=True))

    # Exercise the record reader's actual framing, then place the reference across a
    # passage boundary. Pieces end between words, so the reference sits in
    # one word longer than a piece, the only word cut where the piece ends.
    # The tail keeps the record longer than one passage while the cut moves
    # through the reference. Neither resulting passage can resolve the written ID.
    for padding in range(800, 1040):
        payload = 'x' * padding + '(' + shown(original.id) + ')' + 'z' * 400
        if suffix == '.csv':
            with path.open('w', newline='', encoding='utf-8') as handle:
                csv.writer(handle).writerows([['field'], [payload]])
        else:
            path.write_text(json.dumps({'field': payload}), encoding='utf-8')
        raw = path.read_bytes()
        read = file_ingest.packed_files.read_file(
            file_reader(path.name, declared=True), path, size=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
            source=SimpleNamespace(parser_options={}), source_path=path.name, workspace_id='ws-test', geometry=geometry)
        assert read.outcome.disposition == 'parsed' and names_target(read.result.retained_units)
        if not names_target(packed.passage.text for packed in read.packed.passages):
            break
    else:
        pytest.fail('the reference did not cross a passage boundary in the exercised reader output')
    served_config = get_context().config()
    config = Config(repo_root=root, config_path=None, index_path=base,
                    memory_root=served_config.memory_root, workspace_id='ws-test',
                    embedder_model=served_config.embedder_model, reranker_model=served_config.reranker_model,
                    live_reindex=LiveReindexConfig(),
                    sources=(SourceConfig(name='records', path=path.name, parser='auto'),))

    class Embedder:
        def embed(self, texts, **_options):
            return [[1., 0., 0.] for _ in texts]

        def close(self):
            pass

    from unittest.mock import patch

    with model_free_release_stack(geometry=geometry), patch('daecore.retrieval.embedders.make_embedder', return_value=Embedder()):
        projected = build_global_index(config, registry, cold=True)
    assert 'publication_incomplete' not in projected, projected
    with closing(connections.open_db(base)) as connection:
        retained = [text for _unit, identity, _format, _digest, text in retained_document_texts(connection)
                    if identity == document_id('ws-test', path.name)]
    assert any(shown(original.id) in text for text in retained)
    before = [record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()
    result = shown_packet(tools['revert_correction'](correction_id=second['correction_id'], model=None))
    assert not result['ok'] and result['code'] == 'correction_has_dependents', result
    assert ([record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()) == before


def test_a_native_hyperlink_to_the_replaced_memory_blocks_undo(served, index_and_store_write_authority):
    """A native document keeps a hyperlink's destination outside its text, yet the link still relies on the memory."""
    from contextlib import closing
    from pathlib import Path
    from unittest.mock import patch

    from daecore.config import Config, LiveReindexConfig, SourceConfig
    from daecore.documents.identity import document_id
    from daecore.retrieval.rebuild import build_global_index
    from daecore.server.lifecycle import get_context
    from daecore.storage.index import connections
    from daecore.storage.index.document_reads import retained_document_texts
    from daecore.workspace.registry import load_registry
    from tests._authority_fixtures import sync_authority_with_registry
    from tests._helpers.chunk_geometry import character_geometry
    from tests._helpers.model_stubs import model_free_release_stack

    tools, base, store = served
    original, _replacement, _citing, _retired, _first, second = _return_to_retained(tools, store)
    registry = load_registry()
    root = Path(registry.get('ws-test').root_path)
    path = root / 'policy.html'
    path.write_text(f'<html><body><p>See <a href="{shown(original.id)}">the earlier port policy</a>.</p></body></html>',
                    encoding='utf-8')
    sync_authority_with_registry({'ws-test': f'[[workspace."ws-test".sources]]\nname = "docs"\npath = "{path.name}"\n'})
    served_config = get_context().config()
    config = Config(repo_root=root, config_path=None, index_path=base,
                    memory_root=served_config.memory_root, workspace_id='ws-test',
                    embedder_model=served_config.embedder_model, reranker_model=served_config.reranker_model,
                    live_reindex=LiveReindexConfig(), sources=(SourceConfig(name='docs', path=path.name),))

    class Embedder:
        def embed(self, texts, **_options):
            return [[1., 0., 0.] for _ in texts]

        def close(self):
            pass

    geometry = character_geometry(1024)
    with model_free_release_stack(geometry=geometry), patch('daecore.retrieval.embedders.make_embedder',
                                                            return_value=Embedder()):
        projected = build_global_index(config, registry, cold=True)
    assert 'publication_incomplete' not in projected, projected
    with closing(connections.open_db(base)) as connection:
        retained = [text for _unit, identity, _format, _digest, text in retained_document_texts(connection)
                    if identity == document_id('ws-test', path.name)]
    # The document's text holds the link's words only; its destination is a unit of its own.
    assert retained and shown(original.id) not in retained[0] and any(shown(original.id) in text for text in retained)
    before = [record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()
    result = shown_packet(tools['revert_correction'](correction_id=second['correction_id'], model=None))
    assert not result['ok'] and result['code'] == 'correction_has_dependents', result
    assert ([record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()) == before


@pytest.mark.parametrize('reject_receipt', [False, True])
def test_source_publication_stays_pinned_until_the_tool_receipt_finishes(served, monkeypatch, reject_receipt):
    from concurrent.futures import ThreadPoolExecutor

    from daecore.server.packets import PendingToolResult
    from daecore.storage.index.generations import GenerationLeaseHeldError, generation_lease

    tools, base, store = served
    _original, _replacement, _citing, _retired, _first, second = _return_to_retained(tools, store)
    before = [record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()
    validate = PendingToolResult.validate
    attempts = []

    def publish_attempt():
        try:
            with generation_lease(base):
                return 'acquired'
        except GenerationLeaseHeldError:
            return 'held'

    def checked(result, function):
        validate(result, function)
        if result.packet['tool'] == 'revert_correction' and result.packet['ok']:
            # Domain work returned, but its successful receipt is not committed.
            with ThreadPoolExecutor(max_workers=1) as pool:
                attempts.append(pool.submit(publish_attempt).result(timeout=5))
            if reject_receipt:
                raise ValueError('injected receipt validation failure')

    monkeypatch.setattr(PendingToolResult, 'validate', checked)
    if reject_receipt:
        result = shown_packet(tools['revert_correction'](correction_id=second['correction_id'], model=None))
        assert not result['ok'] and result['code'] == 'correction_recovery_pending', result
        assert attempts == ['held']
    else:
        result = shown_packet(tools['revert_correction'](correction_id=second['correction_id'], model=None))
        assert result['ok'], result
        # The outer transport guard validates once more after the transaction.
        assert attempts == ['held', 'acquired']
    assert publish_attempt() == 'acquired'
    if reject_receipt:
        assert ([record.to_dict() for record in store.list_records(include_inactive=True)], store.list_events()) == before
        monkeypatch.setattr(PendingToolResult, 'validate', validate)
        recovered = shown_packet(tools['revert_correction'](correction_id=second['correction_id'], model=None))
        assert recovered['ok'] and recovered['retry']['replayed'], recovered
        assert store.get(_replacement.id).is_current
        assert not store.get(_original.id).is_current
