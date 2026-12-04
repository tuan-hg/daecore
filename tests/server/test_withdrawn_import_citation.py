"""A memory that cited an import keeps serving and editing after the import's source withdrew it.

The withdrawn import is deleted, so the citation names a record the store no
longer holds. Nothing else leaves a memory in that state: disconnecting a
source and erasing a memory both remove the citations made to them.
"""
from __future__ import annotations

import hashlib
import json
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace

import pytest

from daecore.documents.outline import outline_document
from daecore.evidence_identity import EvidenceKind, derive
from daecore.memory import index_projection
from daecore.memory.consent import consent_state
from daecore.memory.mirrored_documents import publish_imported_files
from daecore.memory.records.citations import CitationTarget, DocumentTarget, build_citation_entry
from daecore.memory.records.coordinates import Origin
from daecore.memory.records.origin_rights import (
    IMPORTED_SOURCE_UID_KEY,
    SOURCE_CONSENT_KEY,
    SOURCE_ID_KEY,
    SOURCE_PATH_KEY,
    SOURCE_RELATIVE_PATH_KEY,
)
from daecore.storage.index import connections
from daecore.sync.consent import grant_install_sources
from daecore.time_utils import utc_now
from tests._helpers.document_targets import placed
from tests._helpers.evidence_ids import shown
from tests._helpers.memory_revisions import correction_arguments
from tests._helpers.memory_state import set_exact_record_state
from tests._helpers.records import make_record
from tests._helpers.replies import rendered, shown_packet
from tests.server.test_recall_support import _support
from tests.server.test_recall_support import served as served

pytestmark = pytest.mark.usefixtures('canonical_store_authority')
MODEL = 'test-model'


@pytest.fixture
def cited(served, tmp_path):
    """The tools, the store, a memory citing an import, and that import after its source withdrew it."""
    tools, base, store = served
    folder = tmp_path / 'notes'
    folder.mkdir()
    text = '# Notes\n\nThe installer writes its log beside the binary.\n'
    (folder / 'MEMORY.md').write_bytes(text.encode())
    grant_install_sources([SimpleNamespace(kind='codex', consent_key='imported:codex', workspace_id=None,
                                           path=folder, segment_key='', files=())])
    consent = consent_state()
    scope = consent['imported:codex']['source_id']
    digest = hashlib.sha256(text.encode()).hexdigest()
    uid = 'test-imported-target'
    imported = make_record(text, id=derive(EvidenceKind.IMPORTED, uid), origin=Origin.IMPORTED,
                           origin_subtype='codex', metadata={
        IMPORTED_SOURCE_UID_KEY: uid, SOURCE_ID_KEY: scope, SOURCE_CONSENT_KEY: 'imported:codex',
        SOURCE_RELATIVE_PATH_KEY: 'MEMORY.md',
        SOURCE_PATH_KEY: str(folder / 'MEMORY.md'),
    })
    citer = make_record('The installer has a log we can check.')
    citation = build_citation_entry(source_record=citer, source_quote=None, now=utc_now(),
                                    target_quote='The installer writes its log beside the binary.',
                                    target=CitationTarget(id=imported.id, content=text, document=DocumentTarget(
                                        scope, 'MEMORY.md', outline_document(text, markdown=True), digest,
                                        passage=placed(text, text))))
    citer = replace(citer, citations=[citation])
    # An imported memory is a member of its file's record, which is what publishes the file to search.
    store.database.commit_native_file(
        [imported], [], source_id=scope, path='MEMORY.md', digest=digest, imported_at=utc_now().timestamp(),
        members=[SimpleNamespace(record_id=imported.id, incarnation_id=imported.incarnation_id, passage_digest=digest,
                                 words_start=0, words_end=len(text.encode()))], awaiting=[])
    set_exact_record_state(store, [citer])
    with closing(connections.open_db(base)) as conn:
        for record in (imported, citer):
            index_projection.project_record(conn, record, [1., 0., 0.], consent=consent)
        publish_imported_files(conn, store.database)
        conn.commit()
    assert _support([citer.id], store) == ({}, {citer.id: {'cites': 'out'}})
    # The withdrawal is visible before projection removes the old passage from the index.
    store.database.commit_mirror_reconciliation(withdrawn={imported.id}, states={})
    assert store.get(imported.id) is None
    return SimpleNamespace(tools=tools, store=store, citer=citer, imported=imported, edge=citation['edge_id'])


@pytest.mark.parametrize('surface', ['links', 'stats', 'health'])
def test_the_citation_stays_and_every_count_reads_it_as_unresolved(cited, surface):
    tools, store, citer = cited.tools, cited.store, cited.citer
    assert [entry['target_id'] for entry in store.get(citer.id).citations] == [cited.imported.id]
    walked = shown_packet(tools['explore_link'](root=citer.id, workspaces='all', direction='out'))
    assert walked['ok'] and {item['id'] for item in walked['items']} == {shown(citer.id)}
    flags, hints = _support([citer.id], store)
    assert flags[citer.id]['status'] == 'unresolved'
    assert hints == {}
    if surface == 'stats':
        result = tools['fetch_stats'](query={'where': {'id_prefix': ['mem_']}, 'reports': ['links']}, workspaces='all')
        counted = rendered(result)
        assert not result.is_error, counted
        assert counted['links']['citations']['unresolved'] == 1, counted['links']['citations']
    elif surface == 'health':
        result = tools['health'](include=['citations'])
        health = rendered(result)
        assert not result.is_error, health
        assert health['citations']['unresolved'] == 1, health['citations']


def test_the_citing_memory_inspects_whole_and_names_the_repair(cited):
    whole = rendered(cited.tools['inspect'](id=cited.citer.id, include=['provenance', 'events']))
    assert whole['outcome'] == 'served' and whole['id'] == shown(cited.citer.id)
    assert whole['support']['status'] == 'unresolved' and whole['support']['tool'] == 'update_citations'
    assert [entry['target_id'] for entry in whole['citations']] == [shown(cited.imported.id)]
    linked = rendered(cited.tools['inspect'](id=cited.citer.id, links=True, workspaces='all'))
    (link,) = linked['items']
    assert (link['kind'], link['item'], link['status']) == ('cites', shown(cited.imported.id), 'unresolved')


def test_the_dead_citation_can_be_removed(cited):
    whole = rendered(cited.tools['inspect'](id=cited.citer.id))
    result = cited.tools['update_citations'](
        id=cited.citer.id, model=MODEL,
        memory_revision=whole['memory_revision'], remove=[whole['support']['edge_id']])
    assert not result.is_error, rendered(result)
    assert cited.store.get(cited.citer.id).citations == []
    assert 'support' not in rendered(cited.tools['inspect'](id=cited.citer.id))


@pytest.mark.parametrize('operation', ['replace', 'retire'])
def test_the_citing_memory_can_be_corrected(cited, operation):
    arguments = correction_arguments(cited.citer.id)
    if operation == 'replace':
        arguments['new_content'] = 'The installer log sits beside the binary; the import that said so is gone.'
    result = cited.tools['correct_memory'](operation=operation, correction_reason='The cited import was withdrawn.',
                                           model=MODEL, **arguments)
    assert not result.is_error, rendered(result)
    assert not cited.store.get(cited.citer.id).is_current


def test_a_replacement_that_carries_the_dead_citation_never_names_the_withdrawn_import(cited):
    """Its result would name a record the store no longer holds, so the reply and its retry give the outcome only."""
    call = dict(correction_arguments(cited.citer.id), operation='replace', model=MODEL,
                correction_reason='The cited import was withdrawn.',
                new_content='The installer log sits beside the binary; the import that said so is gone.')
    for replayed in (False, True):
        result = cited.tools['correct_memory'](**call)
        reply = rendered(result)
        assert not result.is_error and reply['outcome'] == 'replaced', reply
        assert reply['retry'] == {'replayed': replayed, 'result_availability': 'unavailable'}
        assert shown(cited.imported.id) not in json.dumps(reply)
