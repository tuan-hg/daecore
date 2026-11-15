"""An imported memory names its place in its file and shows each stored fact once."""
from __future__ import annotations

import json
import time
from contextlib import closing

import pytest

from daecore.memory.evidence_inspection import InspectionOptions, inspect_evidence
from daecore.memory.native_import import (
    discover_native_memory_sources,
    import_native_memory_sources,
)
from daecore.memory.records.origin_rights import (
    CHUNK_COUNT_KEY,
    CHUNK_HASH_KEY,
    CHUNK_INDEX_KEY,
    CONTENT_HASH_KEY,
    PARSER_SECTION_PATH_KEY,
    PROVENANCE_KEY,
    SOURCE_ID_KEY,
    SOURCE_KIND_KEY,
    SOURCE_RELATIVE_PATH_KEY,
    SOURCE_WRITTEN_AT_KEY,
)
from daecore.memory.store import MemoryStore
from daecore.server.packets import inspection_result
from daecore.server.rendering import ReplyView
from daecore.server.reply_views import InspectionExtras
from tests._helpers.evidence_ids import shown
from tests._helpers.native_import import _config, _grant_consent, _wire_home

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

NOTE = '# Notes\n\n## First\nAlpha body words.\n\n## Second\nBeta body words.\n\n## Third\nGamma body words.\n'


def _import(tmp_path, monkeypatch, text=NOTE):
    home = _wire_home(monkeypatch, tmp_path)
    folder = home / '.codex' / 'memories'
    folder.mkdir(parents=True)
    note = folder / 'MEMORY.md'
    note.write_bytes(text.encode('utf-8'))
    source = discover_native_memory_sources(home)[0]
    _grant_consent(source)
    config = _config(tmp_path)
    import_native_memory_sources(config, [source])
    return home, config, note


def _pieces(config) -> dict:
    """The file's pieces, by the last word of their heading."""
    with closing(MemoryStore(config)) as store:
        records = store.list_records(include_inactive=True)
    return {record.metadata[PARSER_SECTION_PATH_KEY].split()[-1]: record for record in records}


def _payload(store, reference):
    return inspect_evidence(reference, store=store, options=InspectionOptions(classifier_installed=False))


def _reply(config, reference, include=()) -> dict:
    """What an agent reads when it inspects ``reference``."""
    with closing(MemoryStore(config)) as store:
        payload = _payload(store, reference)
    result = inspection_result(outcome='served', duration_ms=1.0, inspection=payload)
    result.view = ReplyView(include=frozenset(include), inspection=InspectionExtras())
    return json.loads(result.serialize(time.perf_counter()).content[0].text)


def test_a_piece_names_its_file_heading_place_and_both_neighbours(tmp_path, monkeypatch):
    _home, config, _note = _import(tmp_path, monkeypatch)
    pieces = _pieces(config)
    assert set(pieces) == {'First', 'Second', 'Third'}
    first, second, third = pieces['First'], pieces['Second'], pieces['Third']

    middle = _reply(config, second.id)

    assert middle['source_path'] == 'MEMORY.md'
    assert middle['section_path'] == second.metadata[PARSER_SECTION_PATH_KEY]
    assert middle['piece'] == {'number': 2, 'count': 3, 'previous_id': shown(first.id), 'next_id': shown(third.id)}
    assert _reply(config, first.id)['piece'] == {'number': 1, 'count': 3, 'next_id': shown(second.id)}
    assert _reply(config, third.id)['piece'] == {'number': 3, 'count': 3, 'previous_id': shown(second.id)}


def test_a_whole_file_names_its_file_without_a_piece(tmp_path, monkeypatch):
    _home, config, _note = _import(tmp_path, monkeypatch, '# Notes\n\n## Only\nOne fact.\n')
    (only,) = _pieces(config).values()

    reply = _reply(config, only.id, include=('provenance',))

    assert reply['source_path'] == 'MEMORY.md' and 'piece' not in reply
    # Its position is stated by having no piece, so provenance does not repeat it.
    assert not {CHUNK_INDEX_KEY, CHUNK_COUNT_KEY} & reply['provenance']['metadata'].keys()


def test_neighbours_follow_the_file_after_a_section_is_inserted_above(tmp_path, monkeypatch):
    home, config, note = _import(tmp_path, monkeypatch)
    before = _pieces(config)
    note.write_bytes(NOTE.replace('## First', '## Zeroth\nZeta body words.\n\n## First').encode('utf-8'))
    import_native_memory_sources(config, [discover_native_memory_sources(home)[0]])
    after = _pieces(config)
    assert after['First'].id == before['First'].id and after['Second'].id == before['Second'].id

    reply = _reply(config, after['First'].id)

    assert reply['piece'] == {'number': 2, 'count': 4, 'previous_id': shown(after['Zeroth'].id),
                              'next_id': shown(after['Second'].id)}


@pytest.mark.parametrize('change', [
    # A piece cut from another version of the file.
    f"json_set(payload, '$.metadata.{CONTENT_HASH_KEY}', 'sha256:' || printf('%064d', 0))",
    # A piece of a source this installation is no longer connected to, which an inspection would refuse.
    f"json_set(payload, '$.metadata.{SOURCE_ID_KEY}', 'src_' || printf('%032d', 0))",
    # A payload that is not JSON, and one this version cannot read.
    "'{'",
    "json_set(payload, '$.schema_version', 999)",
])
def test_a_neighbour_the_store_cannot_name_exactly_is_left_out(tmp_path, monkeypatch, change):
    _home, config, _note = _import(tmp_path, monkeypatch)
    pieces = _pieces(config)
    with closing(MemoryStore(config)) as store:
        connection = store.database._connection()
        connection.execute(f'UPDATE records SET payload = {change} WHERE id = ?', (pieces['Third'].id,))
        connection.commit()
        (changed,) = connection.execute('SELECT payload FROM records WHERE id = ?', (pieces['Third'].id,)).fetchone()

    assert _reply(config, pieces['Second'].id)['piece'] == {
        'number': 2, 'count': 3, 'previous_id': shown(pieces['First'].id)}
    # Looking for a neighbour leaves a record it cannot read exactly as it found it.
    with closing(MemoryStore(config)) as store:
        connection = store.database._connection()
        assert connection.execute('SELECT payload FROM records WHERE id = ?', (pieces['Third'].id,)).fetchone()[0] == changed
        assert connection.execute('SELECT COUNT(*) FROM record_holds').fetchone()[0] == 0


def test_a_position_two_pieces_claim_names_neither(tmp_path, monkeypatch):
    _home, config, _note = _import(tmp_path, monkeypatch)
    pieces = _pieces(config)
    with closing(MemoryStore(config)) as store:
        connection = store.database._connection()
        connection.execute(f"UPDATE records SET payload = json_set(payload, '$.metadata.{CHUNK_INDEX_KEY}', 2) "
                           'WHERE id = ?', (pieces['First'].id,))
        connection.commit()

    assert _reply(config, pieces['Second'].id)['piece'] == {'number': 2, 'count': 3}


def test_provenance_shows_each_stored_fact_once(tmp_path, monkeypatch):
    _home, config, _note = _import(tmp_path, monkeypatch)
    second = _pieces(config)['Second']
    stored = second.metadata

    reply = _reply(config, second.id, include=('provenance', 'hashes'))

    provenance = reply['provenance']
    assert provenance['origin'] == 'imported' and provenance['source_provider'] == 'codex'
    # The evidence the importer kept copies its own metadata, so only the metadata shows.
    assert 'provenance' not in provenance
    assert reply['hashes']['file_hash'] == stored[CONTENT_HASH_KEY]
    assert reply['hashes']['piece_hash'] == stored[CHUNK_HASH_KEY]
    shown_elsewhere = {
        SOURCE_RELATIVE_PATH_KEY: reply['source_path'], PARSER_SECTION_PATH_KEY: reply['section_path'],
        SOURCE_KIND_KEY: reply['source_provider'], CONTENT_HASH_KEY: reply['hashes']['file_hash'],
        CHUNK_HASH_KEY: reply['hashes']['piece_hash'], CHUNK_INDEX_KEY: reply['piece']['number'] - 1,
        CHUNK_COUNT_KEY: reply['piece']['count'], PROVENANCE_KEY: f"imported:{provenance['source_provider']}",
    }
    assert all(stored[key] == value for key, value in shown_elsewhere.items())
    # The source's write time is the date the memory is searched by.
    assert reply['time_basis'] == 'source_written'
    elsewhere = {*shown_elsewhere, SOURCE_WRITTEN_AT_KEY}
    kept = provenance['metadata']
    assert not kept.keys() & elsewhere and kept.keys() | elsewhere == stored.keys()
    # A reply without `hashes` keeps both hashes where they are stored.
    alone = _reply(config, second.id, include=('provenance',))
    assert 'hashes' not in alone
    assert {key: alone['provenance']['metadata'][key] for key in (CONTENT_HASH_KEY, CHUNK_HASH_KEY)} == {
        CONTENT_HASH_KEY: stored[CONTENT_HASH_KEY], CHUNK_HASH_KEY: stored[CHUNK_HASH_KEY]}


def test_sections_only_owned_memory_has_are_absent_and_deliveries_are_shown(tmp_path, monkeypatch):
    from daecore.server.return_credit import record_against_current_corpus, returned_links
    from daecore.time_utils import format_time, utc_now

    _home, config, _note = _import(tmp_path, monkeypatch)
    second = _pieces(config)['Second']
    at = utc_now()
    delivered_piece = {'memory_id': second.id, 'incarnation_id': second.incarnation_id, 'rank': 1,
                       'revision_identity': second.correction_revision_identity}
    with closing(MemoryStore(config)) as store:
        written = record_against_current_corpus(
            store=store, index_path=tmp_path / 'absent.db', response_id='resp_piece',
            occurrence={'schema_version': 1, 'occurrence_id': 'occ_piece', 'created_at': format_time(at)},
            links=list(returned_links({'items': [delivered_piece]})), now=at,
        )
    assert [link['memory_id'] for link in written['links']] == [second.id]

    reply = _reply(config, second.id, include=('lineage', 'bodies', 'lifecycle_details', 'delivered_queries'))

    assert not {'lineage', 'bodies', 'lifecycle_details'} & reply.keys()
    delivered = reply['delivered_queries']
    assert delivered['total'] == 1 and delivered['rows'][0]['lifecycle_credit'] is False
    assert not {'lineage', 'bodies', 'lifecycle_details'} & set(_reply(config, second.id).get('more', ()))
