"""A transfer preserves what a memory's citations point at."""
from contextlib import closing

from daecore.config import load_config
from daecore.documents.identity import document_id
from daecore.memory.citation_resolution import resolve_citation_target
from daecore.memory.citation_upkeep import read_citation
from daecore.memory.records.authorship import MemoryAuthor
from daecore.memory.records.citation_history import reduce_citations
from daecore.memory.records.citations import CitationInput
from daecore.memory.records.contracts import memory_id
from daecore.memory.store import MemoryStore
from daecore.storage.index import connections
from daecore.storage.index.citation_reading import IndexCitationView
from daecore.time_utils import utc_now
from daecore.workspace.registry import load_registry
from tests._helpers.serving_index import create_index
from tests._helpers.unquoted_citations import store_unquoted_citations
from tests.transfer._harness import DESTINATION_USER, SOURCE_USER, TransferHomes, canonical_mutation
from tests.transfer._project_fixture import seed_linkable_project


def test_split_source_citations_keep_their_scope_in_an_export_file(tmp_path):
    homes = TransferHomes(tmp_path)
    paragraphs = [f'Paragraph {n}: ' + 'Keep the deployment checks together. ' * 24 for n in range(24)]
    long_file = '# Policy\n\n' + '\n\n'.join(paragraphs) + '\n\nEXCEPTION: Never deploy during a freeze.'
    seeded = homes.seed_source(native_files={
        'MEMORY.md': long_file,
        'memory_summary.md': '# Short policy\n\nCheck the release signature.',
    })
    imported = homes.read_store(homes.source, SOURCE_USER)['records']
    partial = next(imported[key] for key in seeded['imported_ids'] if 'Paragraph 0:' in imported[key].content)
    complete = next(imported[key] for key in seeded['imported_ids'] if 'Check the release signature.' in imported[key].content)
    assert 'EXCEPTION:' not in partial.content
    assert any('EXCEPTION:' in imported[key].content for key in seeded['imported_ids'])
    citing = homes.remember_on_source('Follow the deployment guidance.', citations=(
        CitationInput(partial.id, target_quote='Paragraph 0:'),
    ))
    # Citations without a quote, as a memory can still hold them, cite each import's whole scope.
    with homes.as_source(), closing(MemoryStore(load_config())) as store:
        store_unquoted_citations(store, citing, [
            resolve_citation_target(reference, store=store, corpus_resolver=None)
            for reference in (partial.id, complete.id)
        ], now=utc_now())
    source = homes.read_store(homes.source, SOURCE_USER)
    original = source['records'][citing]
    unquoted = next(entry for entry in original.citations if entry['target_id'] == partial.id and entry['target_quote'] is None)
    homes.prepare_destination()
    exported, outcome = homes.move()
    assert outcome.ok, outcome.to_dict()
    assert exported.ok
    destination = homes.read_store(homes.destination, DESTINATION_USER)
    record = destination['records'][citing]
    # An intact locator keeps the original broader source assertion. Quoting
    # a specific fragment and citing a complete short section can still convert.
    assert unquoted in record.citations
    assert any(entry['target_id'] == memory_id(partial.content) and entry['target_quote'] == 'Paragraph 0:'
               for entry in record.citations)
    assert any(entry['target_id'] == memory_id(complete.content) and entry['target_quote'] is None
               for entry in record.citations)
    history = [event for event in destination['event_list']
               if event.record_id == citing and event.event_type.value == 'citations_changed']
    replayed, revision, consistent = reduce_citations(history, incarnation_id=record.incarnation_id)
    assert consistent and revision == record.citations_revision
    assert replayed == record.citations


def test_a_quote_of_source_code_is_judged_by_the_other_computers_own_file(tmp_path):
    """The project has another id and another folder there. Once the two are linked, its file judges the quote."""
    homes = TransferHomes(tmp_path)
    homes.seed_source(owned=0, imported=False)
    homes.prepare_destination()
    seed_linkable_project(homes)
    path, code = 'src/client.py', 'MAX_RETRIES = 3\n'
    quoted = {'id': document_id('ws-original', path), 'content': '', 'scope': 'ws-original', 'path': path,
              'outline': None, 'input_digest': '', 'source_text': code}
    with homes.as_source(), canonical_mutation(), closing(MemoryStore(load_config())) as store:
        citing = store.remember('The client retries three times.', author=MemoryAuthor(workspace_id='ws-original'),
                                citations=[CitationInput(None, target_path=path, target_quote='MAX_RETRIES = 3')],
                                corpus_resolver=lambda _: quoted).record
    exported, phrase = homes.export()
    assert exported.ok, exported.detail
    imported = homes.import_file(exported.path, phrase, approve_link=lambda _offer: True)
    assert imported.ok, imported.detail

    client, index = homes.workspace / path, tmp_path / 'index.db'
    client.parent.mkdir(exist_ok=True)
    with homes.as_destination(), closing(MemoryStore(load_config())) as store:
        assert store.get(citing.id).citations == citing.citations
        create_index(index)

        def status():
            roots = store.database.project_view(load_registry()).roots()
            with closing(connections.open_db(index)) as conn:
                view = IndexCitationView(conn, None, roots=roots)
                return read_citation(citing.citations[0], view, store.get, lambda _: True).status

        for text, expected in ((code, 'current'), ('MAX_RETRIES = 30\n', 'changed')):
            client.write_text(text, encoding='utf-8')
            assert status() == expected
