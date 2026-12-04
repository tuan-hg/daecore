"""The store's integrity inspection after an import that a memory cited was withdrawn."""
from __future__ import annotations

import hashlib
from contextlib import closing
from dataclasses import replace

import pytest

from daecore.documents.outline import outline_document
from daecore.memory.assurance_provider import inspect_memory_connection
from daecore.memory.canonical.database import CanonicalDatabase
from daecore.memory.records.citations import CitationTarget, DocumentTarget, build_citation_entry
from daecore.memory.records.origin_rights import SOURCE_ID_KEY
from daecore.memory.records.schema import utc_now
from tests._helpers.document_targets import placed
from tests._helpers.records import commit_test_records, make_record

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


def test_the_reference_index_stays_true_to_the_store_through_withdrawal_and_erasure(tmp_path):
    """The index keeps the citation the memory still makes, so a later erasure finds and clears it.

    Disconnecting a source and erasing a memory both remove the citations
    made to them; a withdrawal alone leaves a memory citing a record the
    store no longer holds.
    """
    text = '# Notes\n\nThe installer writes its log beside the binary.\n'
    imported = make_record(text.strip(), origin='imported')
    citer = make_record('The installer has a log we can check.')
    # A citation of an import is written against the note file the import mirrors.
    file = DocumentTarget(imported.metadata[SOURCE_ID_KEY], 'MEMORY.md', outline_document(text, markdown=True),
                          hashlib.sha256(text.encode()).hexdigest(), passage=placed(text, text))
    citer = replace(citer, citations=[build_citation_entry(
        source_record=citer, source_quote=None, now=utc_now(),
        target_quote='The installer writes its log beside the binary.',
        target=CitationTarget(id=imported.id, content=text, document=file))])
    # A structural link, unlike a citation, may only name a record the store holds.
    linker = make_record('A memory that links the import in its structure.', evidence={'related': [imported.id]})
    with closing(CanonicalDatabase(tmp_path / 'memory', b'w' * 32)) as database:
        database.read_records()
        commit_test_records(database, [imported, citer, linker])

        def faults():
            conn = database._connection()
            counts = [conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
                      for table in ('records', 'projection_outbox')]
            found = inspect_memory_connection(conn, record_count=counts[0], search_update_backlog=counts[1])
            return found.reference_index_faults, found.projection_faults, found.event_faults, found.payload_faults

        assert faults() == (0, 0, 0, 0)
        database.commit_mirror_reconciliation(withdrawn={imported.id}, states={})
        kept = database.read_records()
        assert set(kept) == {citer.id, linker.id}
        assert [entry['target_id'] for entry in kept[citer.id].citations] == [imported.id]
        assert kept[linker.id].evidence['related'] == [] and kept[linker.id].content == linker.content
        assert faults() == (0, 0, 0, 0)
        database.commit_erasure({citer.id: citer.incarnation_id})
        assert set(database.read_records()) == {linker.id}
        assert faults() == (0, 0, 0, 0)


def test_a_real_import_withdrawn_and_returned_leaves_a_store_with_no_fault(
    tmp_path, monkeypatch, offline_passage_geometry,
):
    """A withdrawn import had events, a note and absence evidence; all of it goes, and nothing dangles."""
    from daecore.memory.annotation_writes import annotate_record
    from daecore.memory.native_import import (
        discover_native_memory_sources,
        import_native_memory_sources,
    )
    from daecore.memory.store import MemoryStore
    from tests._helpers.memory_revisions import reviewed_revisions
    from tests._helpers.native_import import _config, _grant_consent, _reconciliation, _wire_home

    home = _wire_home(monkeypatch, tmp_path)
    folder = home / '.codex' / 'memories'
    folder.mkdir(parents=True)
    kept, removed = folder / 'memory_summary.md', folder / 'MEMORY.md'
    kept.write_text('A note that stays in its source.', encoding='utf-8')
    removed.write_text('A note its source will withdraw.', encoding='utf-8')
    source = discover_native_memory_sources(home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])

    def faults():
        with closing(MemoryStore(cfg)) as store:
            conn = store.database._connection()
            counts = [conn.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0]
                      for table in ('records', 'projection_outbox')]
            found = inspect_memory_connection(conn, record_count=counts[0], search_update_backlog=counts[1])
            return counts[0], found.consistency_faults

    with closing(MemoryStore(cfg)) as store:
        leaving = next(record for record in store.list_records(include_inactive=True)
                       if record.metadata['_daecore_source_path'].endswith('MEMORY.md'))
        annotate_record(store, leaving.id, content='a note on the text that will leave',
                        expected_revisions=reviewed_revisions(store, leaving.id))
    assert faults() == (2, 0)
    removed.unlink()
    gone = import_native_memory_sources(cfg, [discover_native_memory_sources(home)[0]],
                                        reconciliation=_reconciliation(1, positive_removed_paths=(removed,)))
    assert gone.records_withdrawn == 1 and faults() == (1, 0)
    removed.write_text('A note its source will withdraw.', encoding='utf-8')
    back = import_native_memory_sources(cfg, [discover_native_memory_sources(home)[0]],
                                        reconciliation=_reconciliation(2))
    assert back.records_imported == 1 and faults() == (2, 0)
