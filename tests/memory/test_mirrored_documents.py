"""Mirrored note files become index documents read from the host file itself, published whole from the file's
canonical record.

Every fixture imports a real note file through the native importer, so the
digest a document is checked against is the one a sync really stores.
"""
from __future__ import annotations

import dataclasses
import hashlib
from contextlib import closing
from types import SimpleNamespace

import pytest

from daecore.documents.text import normalize_document_text
from daecore.memory import index_projection, mirrored_documents
from daecore.memory.mirrored_documents import MirroredFiles, publish_imported_files
from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
)
from daecore.memory.projection_outbox import FilePublicationWaiting
from daecore.memory.records.citations import CitationTarget, DocumentTarget, build_citation_entry
from daecore.memory.store import MemoryStore
from daecore.storage.index import connections, document_schema, model_policy
from daecore.storage.index import document_reads as documents
from daecore.time_utils import utc_now
from tests._helpers.native_import import _config, _file_version, _grant_consent, _wire_home
from tests._helpers.records import make_record
from tests._helpers.serving_index import create_index
from tests._helpers.text_decoding import TEXT_CASES

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

NOTE = (
    '# Native Memory\r\n\r\n## First\r\nAlpha context for the first section.\r\n\r\n'
    '## Second\r\nBeta context for the second section.\r\n'
)


def _import(tmp_path, monkeypatch, text=NOTE):
    home = _wire_home(monkeypatch, tmp_path)
    folder = home / '.codex' / 'memories'
    folder.mkdir(parents=True)
    note = folder / 'MEMORY.md'
    note.write_bytes(text.encode('utf-8'))
    source = discover_native_memory_sources(home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    return home, cfg, note


def _accepted(cfg, record) -> str:
    """The digest of the accepted version of the file ``record`` belongs to."""
    return _file_version(cfg, record).digest


def _sync(home, cfg):
    import_native_memory_sources(cfg, [discover_native_memory_sources(home)[0]])


def test_a_files_document_is_dated_by_its_accepted_versions_import(tmp_path, monkeypatch):
    from datetime import UTC, datetime

    from daecore.memory.records.origin_rights import SOURCE_WRITTEN_AT_KEY
    from daecore.memory.records.schema import format_time
    from daecore.time_utils import utc_instant

    def instant(version):
        return utc_instant(format_time(datetime.fromtimestamp(version.imported_at, tz=UTC)))

    home, cfg, note = _import(tmp_path, monkeypatch)
    records = _records(cfg)
    path = _index(tmp_path)
    _project(path, records)
    _publish(path, cfg)
    accepted = _file_version(cfg, records[0])
    with closing(connections.open_db(path)) as conn:
        first = conn.execute('SELECT input_sha256_bytes, recorded_at, time_basis FROM documents').fetchone()
        assert bytes(first['input_sha256_bytes']).hex() == accepted.digest
        assert first['recorded_at'] == instant(accepted)
        assert first['time_basis'] == 'recorded'
    old_section_time = records[0].metadata[SOURCE_WRITTEN_AT_KEY]
    note.write_bytes(NOTE.replace('Beta context', 'Changed Beta context').encode())
    _sync(home, cfg)
    updated = _records(cfg)
    assert updated[0].metadata[SOURCE_WRITTEN_AT_KEY] == old_section_time
    _project(path, updated)
    _publish(path, cfg)
    accepted = _file_version(cfg, updated[0])
    with closing(connections.open_db(path)) as conn:
        changed = conn.execute('SELECT input_sha256_bytes, recorded_at, time_basis FROM documents').fetchone()
        assert bytes(changed['input_sha256_bytes']).hex() == accepted.digest != bytes(first['input_sha256_bytes']).hex()
        assert changed['recorded_at'] == instant(accepted)
        assert changed['time_basis'] == 'recorded'


def _many_files(tmp_path, monkeypatch):
    from daecore.memory.mirrored_documents import MAX_CACHED_FILES

    home = _wire_home(monkeypatch, tmp_path)
    folder = home / '.claude' / 'projects' / '-tmp-project' / 'memory'
    folder.mkdir(parents=True)
    notes = [folder / f'feedback_{number}.md' for number in range(MAX_CACHED_FILES + 1)]
    for note in notes:
        note.write_bytes(NOTE.encode())
    source = discover_native_memory_sources(home)[0]
    _grant_consent(source)
    cfg = _config(tmp_path)
    import_native_memory_sources(cfg, [source])
    return cfg, notes


def _file_order(store) -> dict:
    """Each placed memory's file and its place among that file's memories."""
    return {member.record_id: (key, index) for key in store.database.imported_file_keys()
            for index, member in enumerate(store.database.read_imported_file(*key).members)}


def _records(cfg):
    """The current imported memories, in file order."""
    with closing(MemoryStore(cfg)) as store:
        order = _file_order(store)
        return sorted((record for record in store.list_records(include_inactive=True) if record.is_current),
                      key=lambda record: order.get(record.id, ((), 0)))


def _first_of_each_file(cfg):
    """The first memory of each imported file, in file order."""
    with closing(MemoryStore(cfg)) as store:
        order = _file_order(store)
        return sorted((record for record in store.list_records(include_inactive=True)
                       if order.get(record.id, ((), -1))[1] == 0), key=lambda record: order[record.id])


def _index(tmp_path):
    path = tmp_path / 'index.db'
    create_index(path)
    return path


def _project(path, records):
    vector = [0.25] * model_policy.infer_embed_dim(model_policy.EMBED_MODEL)
    with closing(connections.open_db(path)) as conn:
        for record in records:
            index_projection.project_record(conn, record, vector)
        conn.commit()


def _full_project(path, batches, cfg):
    from daecore.retrieval.build.memory import project_memory_records

    vector = [0.25] * model_policy.infer_embed_dim(model_policy.EMBED_MODEL)
    embedder = SimpleNamespace(embed=lambda texts, **_kwargs: [vector for _ in texts])
    with closing(MemoryStore(cfg)) as store, closing(connections.open_db(path)) as conn:
        return project_memory_records(
            conn, serving=None, record_batches=batches, embedder=embedder,
            embed_batch_size=8, now_epoch=1, files=store.database,
        )


def _publish(path, cfg):
    """Publish every imported file, as a full rebuild does once every memory is in search."""
    with closing(MemoryStore(cfg)) as store, closing(connections.open_db(path)) as conn:
        publish_imported_files(conn, store.database)
        conn.commit()


def _publish_queued(path, cfg):
    """Publish the one queued imported file as the daemon's queue does: only once the memories it holds are in
    search."""
    with closing(MemoryStore(cfg)) as store:
        (queued,) = store.database.pending_file_publications()
        mirrored_documents.publish_queued_file(path, store.database, queued)
        store.database.complete_file_publication(queued.seq)


def _mirrored(path):
    """Mirrored documents by path, each document's members, and the integrity faults."""
    with closing(connections.open_db(path)) as conn:
        ids = [str(row[0]) for row in conn.execute("SELECT id FROM documents WHERE origin = 'imported'")]
        stored = {
            document.source_path: document
            for document in (documents.read_document_by_id(conn, doc_id, include_text=True) for doc_id in ids)
        }
        members = {
            document.source_path: {
                str(row[0]) for row in conn.execute(
                    'SELECT memory_id FROM document_members WHERE document_id = ?', (document.id,),
                )
            }
            for document in stored.values()
        }
        return stored, members, document_schema.document_integrity_faults(conn)


def test_a_mirrored_file_becomes_one_document_holding_its_records(tmp_path, monkeypatch):
    _home, cfg, note = _import(tmp_path, monkeypatch)
    records = _records(cfg)
    path = _index(tmp_path)

    _project(path, records)
    _publish(path, cfg)

    stored, members, faults = _mirrored(path)
    document = stored['MEMORY.md']
    assert document.workspace_id == records[0].metadata['_daecore_source_id']
    assert document.input_sha256 == hashlib.sha256(note.read_bytes()).hexdigest()
    assert document.text == normalize_document_text(NOTE)
    assert [entry.title for entry in document.entries[1:]] == ['Native Memory', 'First', 'Second']
    assert members == {'MEMORY.md': {record.id for record in records}}
    assert faults == []


@pytest.mark.parametrize('case', TEXT_CASES, ids=lambda case: case.name)
def test_import_and_mirror_agree_on_the_file_bytes_and_placed_words(tmp_path, monkeypatch, case):
    home, cfg, note = _import(tmp_path, monkeypatch, text='Previous accepted words.')
    previous, = _records(cfg)
    before = _file_version(cfg, previous)
    note.write_bytes(case.raw)
    digest = hashlib.sha256(case.raw).hexdigest()
    report = import_native_memory_sources(cfg, [discover_native_memory_sources(home)[0]])
    records = _records(cfg)
    if case.replaced or '\x00' in case.text:
        # Text an import refuses is skipped until the file changes, and the accepted version stays.
        assert report.errors == []
        assert [item.path.name for item in report.skipped] == [note.name]
        assert [(r.id, r.content) for r in records] == [(previous.id, 'Previous accepted words.')]
        assert _file_version(cfg, previous) == before
        assert MirroredFiles().of(previous, digest) is None
        return

    assert report.errors == []
    version = _file_version(cfg, records[0])
    assert version.digest == digest
    normalized = case.text.replace('\r\n', '\n')
    mirrored = MirroredFiles().of(records[0], digest)
    assert mirrored.outline.text == normalized
    assert len(version.members) == len(records) > 0
    for member, record in zip(version.members, records, strict=True):
        assert member.record_id == record.id
        words = record.content[record.metadata.get('_daecore_header_length', 0):]
        assert normalized.encode()[member.words_start:member.words_end].decode() == words

    path = _index(tmp_path)
    _project(path, records)
    _publish(path, cfg)
    stored, members, faults = _mirrored(path)
    assert stored['MEMORY.md'].text == normalized
    assert members['MEMORY.md'] == {record.id for record in records}
    assert faults == []


def test_a_file_changed_since_its_sync_has_no_document_until_the_next_sync(tmp_path, monkeypatch):
    home, cfg, note = _import(tmp_path, monkeypatch)
    note.write_bytes(NOTE.replace('Alpha', 'Gamma').encode('utf-8'))
    path = _index(tmp_path)

    _project(path, _records(cfg))
    _publish(path, cfg)

    assert _mirrored(path) == ({}, {}, [])
    changed = _records(cfg)[0]
    assert MirroredFiles().of(changed, _accepted(cfg, changed)) is None

    _sync(home, cfg)
    _project(path, _records(cfg))
    _publish(path, cfg)
    stored, members, faults = _mirrored(path)
    assert 'Gamma context' in stored['MEMORY.md'].text
    assert members['MEMORY.md'] == {record.id for record in _records(cfg)}
    assert faults == []


def test_mirrored_bytes_are_checked_before_parsing_and_reused_for_a_matching_record(tmp_path, monkeypatch):

    from daecore.memory import mirrored_documents

    home, cfg, note = _import(tmp_path, monkeypatch)
    before = _records(cfg)[0]
    earlier = _accepted(cfg, before)
    text = NOTE.replace('Alpha', 'Gamma')
    note.write_bytes(text.encode('utf-8'))
    _sync(home, cfg)
    after = _records(cfg)[0]
    accepted = _accepted(cfg, after)
    parsed, opened = [], []
    parse, open_file = mirrored_documents.outline_document, mirrored_documents.read_bounded_regular

    def observed_parse(*args, **kwargs):
        parsed.append(args[0])
        return parse(*args, **kwargs)

    def observed_open(path, *args, **kwargs):
        if path == note:
            opened.append(path)
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(mirrored_documents, 'outline_document', observed_parse)
    monkeypatch.setattr(mirrored_documents, 'read_bounded_regular', observed_open)
    files = mirrored_documents.MirroredFiles()
    assert files.of(before, earlier) is None
    assert parsed == []
    current = files.of(after, accepted)
    assert current is not None and current.outline.text == normalize_document_text(text)
    assert files.of(before, earlier) is None and files.of(after, accepted) is current
    assert parsed == [normalize_document_text(text)] and opened == [note]


def test_a_file_publishes_once_its_new_memories_are_in_search(tmp_path, monkeypatch):
    home, cfg, note = _import(tmp_path, monkeypatch)
    path = _index(tmp_path)
    _project(path, _records(cfg))
    _publish(path, cfg)
    before = _mirrored(path)[0]['MEMORY.md'].input_sha256

    note.write_bytes((NOTE + '\r\n## Third\r\nGamma context for the third section.\r\n').encode('utf-8'))
    _sync(home, cfg)
    records = _records(cfg)
    [added] = [record for record in records if 'Gamma context' in record.content]
    # The added memory's own search update is still queued: the file waits for it and keeps its document.
    with pytest.raises(FilePublicationWaiting):
        _publish_queued(path, cfg)
    assert _mirrored(path)[0]['MEMORY.md'].input_sha256 == before

    _project(path, [added])
    _publish_queued(path, cfg)
    stored, members, faults = _mirrored(path)
    assert 'Gamma context' in stored['MEMORY.md'].text and stored['MEMORY.md'].input_sha256 != before
    assert members['MEMORY.md'] == {record.id for record in records}
    assert faults == []


def test_a_host_file_is_never_read_past_the_largest_file_the_importer_mirrors(tmp_path, monkeypatch):
    from daecore.input_budget import MAX_NATIVE_MEMORY_BYTES

    _home, cfg, note = _import(tmp_path, monkeypatch)
    [record, _second] = _records(cfg)
    accepted = _accepted(cfg, record)
    note.write_bytes(b'x' * (MAX_NATIVE_MEMORY_BYTES + 4096))
    from daecore import file_read

    monkeypatch.setattr(file_read.os, 'read', lambda *_: pytest.fail('oversized host input was read'))
    assert MirroredFiles().of(record, accepted) is None


def test_a_record_leaving_the_index_leaves_its_document_and_the_last_takes_it(tmp_path, monkeypatch):
    _home, cfg, _note = _import(tmp_path, monkeypatch)
    [first, second] = _records(cfg)
    path = _index(tmp_path)
    _project(path, [first, second])
    _publish(path, cfg)

    with closing(connections.open_db(path)) as conn:
        index_projection.remove_record(conn, first.id)
        conn.commit()
    assert _mirrored(path)[1] == {'MEMORY.md': {second.id}}

    with closing(connections.open_db(path)) as conn:
        index_projection.remove_record(conn, second.id)
        conn.commit()
    assert _mirrored(path) == ({}, {}, [])


def test_a_full_projection_publishes_each_file_once_from_its_record(tmp_path, monkeypatch):
    cfg, notes = _many_files(tmp_path, monkeypatch)
    records = _records(cfg)
    path = _index(tmp_path)
    reads = []
    original = mirrored_documents.read_bounded_regular

    def counted(self, *args, **kwargs):
        reads.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(mirrored_documents, 'read_bounded_regular', counted)
    _full_project(path, [records], cfg)
    assert all(reads.count(note) == 1 for note in notes)
    expected = {}
    for record in records:
        expected.setdefault(record.metadata['_daecore_source_relative_path'], set()).add(record.id)
    assert len(expected) == len(notes)
    assert _mirrored(path)[1] == expected

    # A file whose bytes changed since its sync has no document.
    for note in notes:
        note.write_bytes(b'# Rewritten\n')
    fresh = tmp_path / 'fresh'
    fresh.mkdir()
    other = _index(fresh)
    _full_project(other, [records], cfg)
    assert _mirrored(other) == ({}, {}, [])


@pytest.mark.parametrize('matching', [True, False], ids=['parsed', 'unmatched'])
def test_capture_cache_evicts_old_files_and_rechecks_them_on_next_use(tmp_path, monkeypatch, matching):
    from pathlib import Path

    from daecore.memory.mirrored_documents import MirroredFiles

    cfg, notes = _many_files(tmp_path, monkeypatch)
    records = _first_of_each_file(cfg)
    assert len(records) == len(notes)
    accepted = {record.id: _accepted(cfg, record) for record in records}
    if not matching:
        for note in notes:
            note.write_bytes(b'# Different bytes\n')
    opened = []
    open_file = mirrored_documents.read_bounded_regular

    def counted(path, *args, **kwargs):
        if path in notes:
            opened.append(path)
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(mirrored_documents, 'read_bounded_regular', counted)
    files = MirroredFiles()
    for record in records:
        assert (files.of(record, accepted[record.id]) is not None) is matching
    first_path = Path(records[0].metadata['_daecore_source_path'])
    assert (files.of(records[0], accepted[records[0].id]) is not None) is matching
    assert opened.count(first_path) == 2
    assert len(opened) == len(notes) + 1


def test_capture_cache_bounds_its_bytes_but_keeps_the_newest_capture(tmp_path, monkeypatch):
    from pathlib import Path

    from daecore.memory import mirrored_documents

    cfg, notes = _many_files(tmp_path, monkeypatch)
    first, second = _first_of_each_file(cfg)[:2]
    paths = [Path(record.metadata['_daecore_source_path']) for record in (first, second)]
    one, two = _accepted(cfg, first), _accepted(cfg, second)
    opened = []
    open_file = mirrored_documents.read_bounded_regular

    def counted(path, *args, **kwargs):
        if path in notes:
            opened.append(path)
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(mirrored_documents, 'read_bounded_regular', counted)
    # Less than one capture fits: the newest stays, and the next one evicts it.
    monkeypatch.setattr(mirrored_documents, 'MAX_CACHED_BYTES', len(NOTE.encode()) - 1)
    files = mirrored_documents.MirroredFiles()
    assert files.of(first, one) is not None and files.of(first, one) is not None
    assert files.of(second, two) is not None and files.of(first, one) is not None
    assert opened == [paths[0], paths[1], paths[0]]


def test_a_failed_full_projection_removes_restored_mirrored_documents(tmp_path, monkeypatch):
    _home, cfg, _note = _import(tmp_path, monkeypatch)
    records = _records(cfg)
    path = _index(tmp_path)
    _full_project(path, [records], cfg)
    assert _mirrored(path)[1] == {'MEMORY.md': {record.id for record in records}}

    def interrupted():
        yield records[:1]
        raise OSError('projection input was interrupted')

    with pytest.raises(OSError, match='projection input was interrupted'):
        _full_project(path, interrupted(), cfg)
    assert _mirrored(path) == ({}, {}, [])
    with closing(connections.open_db(path)) as conn:
        assert conn.execute('SELECT COUNT(*) FROM chunks WHERE memory_id IS NOT NULL').fetchone()[0] == 0
    _full_project(path, [records], cfg)
    assert _mirrored(path)[1] == {'MEMORY.md': {record.id for record in records}}


def _citation_status(path):
    with closing(connections.open_db(path)) as conn:
        (status,) = conn.execute('SELECT status, resolved_document_id FROM citation_statuses').fetchall()
        return status[0], status[1]


def test_a_citation_of_mirrored_memory_is_judged_when_its_file_arrives_and_after_edits_around_it(
    tmp_path, monkeypatch,
):
    from daecore.memory.citation_upkeep import judge_document_entries

    home, cfg, note = _import(tmp_path, monkeypatch)
    [first, second] = _records(cfg)
    mirrored, owned = _cite(cfg, first, 'Alpha context for the first section.')
    path = _index(tmp_path)
    # The citing memory reaches the index before the note file's document does: nothing is judged yet, so a
    # correction carries the citation.
    _project(path, [owned])
    assert _citation_status(path) == (None, None)
    with closing(connections.open_db(path)) as conn:
        assert judge_document_entries(conn, owned.citations, roots={}) == [None]
    _project(path, [first, second])
    _publish(path, cfg)
    assert _citation_status(path) == ('current', mirrored.document_id)
    # An edit around the quoted words, once synced, keeps the citation current.
    note.write_bytes(NOTE.replace('Beta', 'Delta').encode('utf-8'))
    _sync(home, cfg)
    _project(path, _records(cfg))
    _publish(path, cfg)
    assert _citation_status(path) == ('current', mirrored.document_id)


def _cite(cfg, record, quote):
    """An owned memory citing ``record`` by ``quote``, bound as a citation through the store binds it."""
    with closing(MemoryStore(cfg)) as store:
        place = store.database.read_file_place(record.id)
    mirrored = MirroredFiles().of(record, place.digest)
    target = CitationTarget(id=record.id, content=record.content, document=DocumentTarget(
        scope=mirrored.scope, path=mirrored.path, outline=mirrored.outline, input_digest=mirrored.digest,
        passage=place.words,
    ))
    owned = make_record(f'An owned memory cites {quote}')
    return mirrored, dataclasses.replace(owned, citations=[build_citation_entry(
        source_record=owned, target=target, source_quote=None, target_quote=quote, now=utc_now(),
    )])


def test_a_citation_is_judged_again_when_its_memory_joins_an_unchanged_document(tmp_path, monkeypatch):
    """A memory not yet in search is no member of its file's document, so a citation of it is not judged yet, and
    a correction keeps it; once the memory joins the document, whose bytes did not change, the citation is judged
    inside its own words."""
    from daecore.memory.citation_upkeep import judge_document_entries

    _home, cfg, _note = _import(tmp_path, monkeypatch)
    [first, second] = _records(cfg)
    mirrored, owned = _cite(cfg, second, 'Beta context for the second section.')
    path = _index(tmp_path)
    _project(path, [first, owned])
    _publish(path, cfg)
    assert _mirrored(path)[1:] == ({'MEMORY.md': {first.id}}, [])
    assert _citation_status(path) == (None, None)
    with closing(connections.open_db(path)) as conn:
        assert judge_document_entries(conn, owned.citations, roots={}) == [None]
    _project(path, [second])
    _publish(path, cfg)
    assert _mirrored(path)[1:] == ({'MEMORY.md': {first.id, second.id}}, [])
    assert _citation_status(path) == ('current', mirrored.document_id)


def test_a_citation_of_a_memory_that_leaves_a_document_its_neighbour_keeps_is_judged_again(tmp_path, monkeypatch):
    """A memory leaving search leaves its file's document, which keeps the other memory: the citation of the one
    that left is judged again there and stops reading current."""
    _home, cfg, _note = _import(tmp_path, monkeypatch)
    [first, second] = _records(cfg)
    mirrored, owned = _cite(cfg, second, 'Beta context for the second section.')
    path = _index(tmp_path)
    _project(path, [first, second, owned])
    _publish(path, cfg)
    assert _citation_status(path) == ('current', mirrored.document_id)
    with closing(connections.open_db(path)) as conn:
        index_projection.remove_record(conn, second.id)
        conn.commit()
    assert _mirrored(path)[1:] == ({'MEMORY.md': {first.id}}, [])
    assert _citation_status(path) == (None, None)
