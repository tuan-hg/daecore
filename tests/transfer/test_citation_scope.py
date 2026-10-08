"""A transfer preserves the scope of citations into split native files."""
from daecore.memory.records.citations import CitationInput, reduce_citations
from daecore.memory.records.contracts import memory_id
from tests.transfer._harness import DESTINATION_USER, SOURCE_USER, TransferHomes


def test_split_source_citations_keep_their_scope_across_a_real_transfer(tmp_path):
    homes = TransferHomes(tmp_path)
    paragraphs = [f'Paragraph {n}: ' + 'Keep the deployment checks together. ' * 24 for n in range(24)]
    long_file = '# Policy\n\n' + '\n\n'.join(paragraphs) + '\n\nEXCEPTION: Never deploy during a freeze.'
    seeded = homes.seed_source(native_files={
        'raw_memories.md': long_file,
        'memory_summary.md': '# Short policy\n\nCheck the release signature.',
    })
    imported = homes.read_store(homes.source, SOURCE_USER)['records']
    partial = next(imported[key] for key in seeded['imported_ids'] if 'Paragraph 0:' in imported[key].content)
    complete = next(imported[key] for key in seeded['imported_ids'] if 'Check the release signature.' in imported[key].content)
    assert 'EXCEPTION:' not in partial.content
    assert any('EXCEPTION:' in imported[key].content for key in seeded['imported_ids'])
    citing = homes.remember_on_source('Follow the deployment guidance.', citations=(
        CitationInput(partial.id),
        CitationInput(partial.id, target_quote='Paragraph 0:'),
        CitationInput(complete.id),
    ))
    homes.annotate_source_record(citing, 'The whole policy applies.', cites=[partial.id])
    retired = homes.remember_on_source('The old policy was incomplete.')
    homes.supersede_on_source(retired, 'Use the complete policy.', reason_citations=(CitationInput(partial.id),))
    source = homes.read_store(homes.source, SOURCE_USER)
    original = source['records'][citing]
    unquoted = next(entry for entry in original.citations if entry['target_id'] == partial.id and entry['target_quote'] is None)
    original_reason = next(event for event in source['event_list']
                           if event.record_id == retired and event.event_type.value == 'superseded').metadata['reason_citations']
    homes.prepare_destination()
    outcome, sent = homes.receive()
    assert outcome.ok, outcome.to_dict()
    assert sent['ok']
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    record = destination['records'][citing]
    # An intact locator keeps the original broader source assertion. Quoting
    # a specific fragment and citing a complete short section can still convert.
    assert unquoted in record.citations
    assert any(entry['target_id'] == memory_id(partial.content) and entry['target_quote'] == 'Paragraph 0:'
               for entry in record.citations)
    assert any(entry['target_id'] == memory_id(complete.content) and entry['target_quote'] is None
               for entry in record.citations)
    assert record.metadata['annotations'][0]['citations'] == original.metadata['annotations'][0]['citations']
    reason = next(event for event in destination['event_list']
                  if event.record_id == retired and event.event_type.value == 'superseded').metadata['reason_citations']
    assert reason == original_reason
    history = [event for event in destination['event_list']
               if event.record_id == citing and event.event_type.value == 'citations_changed']
    replayed, revision, consistent = reduce_citations(history, incarnation_id=record.incarnation_id)
    assert consistent and revision == record.citations_revision
    assert replayed == record.citations
