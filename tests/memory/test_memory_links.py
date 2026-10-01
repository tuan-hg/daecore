"""Links written in an owned memory's text and notes, derived from one revision of each."""
from __future__ import annotations

import dataclasses
from contextlib import closing

import numpy as np
import pytest

from daecore import storage
from daecore.memory import consent as memory_consent
from daecore.memory import index_projection
from daecore.memory.records.coordinates import Origin
from daecore.retrieval.build.memory import clear_projected_memory_rows, project_memory_records
from tests._helpers.annotations import make_annotation
from tests._helpers.memory_links import current_memory_links, stored_memory_links
from tests._helpers.records import make_record
from tests._helpers.serving_index import create_index


@pytest.mark.parametrize('prefix', ['', '\ufeff'])
@pytest.mark.parametrize('ending', ['\r\n', '\r', '\n'])
def test_many_stored_link_spans_keep_raw_bytes_after_normalization(prefix, ending):
    text = prefix + ending * 1000 + ending.join(f'é🙂 [{number}](docs/guide.md)' for number in range(30))
    ((owner, _revision, links),) = index_projection.memory_link_owners(make_record(text))
    assert owner == 'body' and len(links) == 30
    raw = text.encode('utf-8')
    for number, link in enumerate(links):
        written = f'[{number}](docs/guide.md)'.encode()
        assert (link.start, link.end) == (raw.index(written), raw.index(written) + len(written))

BODY = 'Deploys follow `docs/deploy.md` and [the runbook](ops/runbook.md#rollback).'
DIMENSIONS = storage.infer_embed_dim(storage.EMBED_MODEL)


@pytest.fixture
def index(tmp_path):
    path = tmp_path / 'index.db'
    create_index(path)
    with closing(storage.open_db(path)) as conn:
        yield conn


def _project(conn, record):
    consent = {} if record.is_owned else {
        record.metadata['_daecore_source_consent_key']: {
            'enabled': True, 'source_id': record.metadata['_daecore_source_id'],
        },
    }
    index_projection.project_record(conn, record, [0.25] * DIMENSIONS, consent=consent)
    conn.commit()


def _with_note(record, note):
    return dataclasses.replace(record, metadata={**(record.metadata or {}), 'annotations': [note]})


def test_a_projected_memory_records_its_body_and_note_links_at_their_stored_bytes(index):
    note = make_annotation('See [[Glossary]] before editing.')
    # A body stored with Windows line endings: spans still index its stored bytes.
    record = _with_note(make_record(BODY.replace(' and', '\r\nand')), note)
    _project(index, record)

    links = current_memory_links(index, record)
    stored = record.content.encode('utf-8')
    assert [(link.kind, link.target, link.fragment) for link in links['body']] == [
        ('code', 'docs/deploy.md', None), ('markdown', 'ops/runbook.md', 'rollback'),
    ]
    assert [stored[link.start:link.end].decode('utf-8') for link in links['body']] == [
        link.written for link in links['body']
    ]
    noted = links[note['event_id']]
    assert [(link.kind, link.target) for link in noted] == [('wiki', 'Glossary')]
    assert [note['content'].encode()[link.start:link.end].decode() for link in noted] == ['[[Glossary]]']


def test_links_show_only_for_the_revision_they_were_derived_from(index):
    note = make_annotation('See [[Glossary]].')
    record = _with_note(make_record(BODY), note)
    # Before the index catches up every owner is pending, never shown empty.
    assert current_memory_links(index, record) == {'body': None, note['event_id']: None}
    _project(index, record)

    edited = _with_note(record, {**note, 'content': 'See [[Index]].', 'revision': 'f' * 32})
    pending = current_memory_links(index, edited)
    assert pending['body'] is not None and pending[note['event_id']] is None
    _project(index, edited)
    assert [link.target for link in current_memory_links(index, edited)[note['event_id']]] == [
        'Index',
    ]


def test_a_memory_without_links_is_projected_not_pending(index):
    record = make_record('Nothing here points anywhere.')
    _project(index, record)
    assert current_memory_links(index, record) == {'body': ()}


def test_imported_memory_links_come_from_its_note_file_not_its_record():
    """A mirrored record's note file is a document with its own written links."""
    imported = make_record('See `docs/deploy.md`.', origin=Origin.IMPORTED)
    assert index_projection.memory_link_owners(imported) == ()
    assert index_projection.link_revisions(imported) == {}


def test_a_memory_leaving_the_index_takes_its_links(index):
    record = make_record(BODY)
    _project(index, record)
    index_projection.remove_record(index, record.id)
    index.commit()
    assert stored_memory_links(index, record.id) == {}
    assert current_memory_links(index, record) == {'body': None}


def test_imported_notes_follow_consent_and_exclude_archived_notes(index):
    active = make_annotation('See [[Current guide]].')
    archived = make_annotation('See [[Former guide]].')
    record = _with_note(make_record(BODY, origin=Origin.IMPORTED), active)
    record.metadata['annotations_stale'] = [archived]
    _project(index, record)
    assert set(stored_memory_links(index, record.id)) == {active['event_id']}
    assert [link.target for link in current_memory_links(index, record)[active['event_id']]] == ['Current guide']
    assert index_projection.project_record(index, record, [0.25] * DIMENSIONS, consent={}) == 0
    index.commit()
    assert stored_memory_links(index, record.id) == {}
    _project(index, record)
    assert [link.target for link in current_memory_links(index, record)[active['event_id']]] == ['Current guide']


def test_a_link_page_bounds_hydration_across_owners_and_marks_pending(index):
    note = make_annotation(' '.join(f'[note {i}](notes/{i}.md)' for i in range(6)))
    record = _with_note(make_record(' '.join(f'[body {i}](body/{i}.md)' for i in range(6))), note)
    _project(index, record)
    row_factory = index.row_factory
    hydrated = []

    def counted(cursor, row):
        if cursor.description[0][0] == 'ordinal':
            hydrated.append(row)
        return row_factory(cursor, row)

    index.row_factory = counted
    page, after = index_projection.current_memory_link_page(index, record, after=(0, 4), limit=3)
    assert [link.target for _position, _owner, link in page] == ['body/5.md', 'notes/0.md', 'notes/1.md']
    assert after == (1, 1)
    assert len(hydrated) == 4
    pending = _with_note(record, {**note, 'revision': 'f' * 32})
    page, after = index_projection.current_memory_link_page(index, pending, after=(0, 4), limit=1)
    assert len(page) == 1 and after == (0, 5)
    page, after = index_projection.current_memory_link_page(index, pending, after=after, limit=1)
    assert page == (((1, -1), note['event_id'], None),) and after is None


class _Embedder:
    def embed(self, texts, *, batch_size, parallel):
        return [np.full(DIMENSIONS, 0.25, dtype=np.float32) for _ in texts]


@pytest.mark.parametrize('origin', [Origin.AUTHORED, Origin.IMPORTED])
def test_a_full_build_records_the_same_links_as_a_live_save(tmp_path, index, origin):
    note = make_annotation('See [[Glossary]].')
    record = _with_note(make_record(BODY, origin=origin), note)
    if origin is Origin.IMPORTED:
        from daecore.memory import native_import as ni
        from daecore.sync.consent import grant_install_sources

        source_root = tmp_path / 'native'
        source_root.mkdir()
        source = ni.NativeMemorySource('codex', source_root, (), 'imported:codex')
        grant_install_sources([source])
        record.metadata['_daecore_source_id'] = memory_consent.consent_state()[source.consent_key]['source_id']
    stale = make_record('Gone from the store: see `docs/old.md`.')
    _project(index, stale)
    _project(index, record)
    live = stored_memory_links(index, record.id)
    assert [link.target for link in live[note['event_id']][1]] == ['Glossary']
    assert ('body' in live) == (origin is not Origin.IMPORTED)

    built_path = tmp_path / 'built.db'
    create_index(built_path)
    with closing(storage.open_db(built_path)) as built:
        _project(built, stale)
        project_memory_records(
            built, serving=None, record_batches=[[record]], embedder=_Embedder(),
            embed_batch_size=8, now_epoch=0,
        )
        assert stored_memory_links(built, record.id) == live
        # A record the build no longer projects leaves no links behind.
        assert stored_memory_links(built, stale.id) == {}
        clear_projected_memory_rows(built)
        assert stored_memory_links(built, record.id) == {}
