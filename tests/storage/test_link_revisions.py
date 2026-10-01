"""The links revision a walk compares: it rises exactly when links a reader can walk may have changed."""

from __future__ import annotations

import dataclasses
import hashlib
from contextlib import closing

import pytest

from daecore import storage
from daecore.documents import outline_document
from daecore.memory import index_projection
from daecore.memory.records.citations import CitationTarget, DocumentTarget, build_citation_entry
from daecore.memory.records.coordinates import Origin
from daecore.source_identity import is_native_source_id
from daecore.storage.documents import (
    IndexedDocument,
    IndexLinkView,
    delete_document,
    document_id,
    links_revision,
    write_document,
)
from daecore.time_utils import utc_now
from tests._helpers.annotations import make_annotation
from tests._helpers.records import make_record
from tests._helpers.serving_index import create_index

TEXT = '# Deploys\n\nRebuild the index before every deploy, as [the guide](guide.md) says.\n'
DIMENSIONS = storage.infer_embed_dim(storage.EMBED_MODEL)


@pytest.fixture
def index(tmp_path):
    path = tmp_path / 'index.db'
    create_index(path)
    with closing(storage.open_db(path)) as conn:
        yield conn


def _write(conn, text=TEXT, *, scope='ws-a', path='docs/deploy.md', state='live'):
    write_document(conn, IndexedDocument(
        workspace_id=scope, source_path=path, corpus_state=state,
        input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
    ))
    conn.commit()


def _project(conn, record):
    index_projection.project_record(conn, record, [0.25] * DIMENSIONS)
    conn.commit()


def _changed(conn, change, scopes=('ws-a',), *, history=False, roots=None):
    """Whether ``change`` moves the watermark of a reader of ``scopes``."""
    def revision():
        view = IndexLinkView(
            conn, [scope for scope in scopes if not is_native_source_id(scope)], history=history, roots=roots,
            imports=[scope for scope in scopes if is_native_source_id(scope)],
        )
        return links_revision(conn, scopes, view.visibility)

    before = revision()
    change()
    return revision() != before


def test_a_document_change_moves_only_its_own_scope(index):
    assert _changed(index, lambda: _write(index))
    assert not _changed(index, lambda: _write(index))
    # Another workspace's new document is invisible to this reader, and
    # rewriting it unchanged moves nothing even for its own readers.
    assert not _changed(index, lambda: _write(index, scope='ws-b'))
    assert not _changed(index, lambda: _write(index, scope='ws-b'), scopes=('ws-b',))
    assert _changed(index, lambda: _write(index, TEXT + 'More.\n'))

    def delete():
        delete_document(index, 'ws-a', 'docs/deploy.md')
        index.commit()

    assert _changed(index, delete)
    assert not _changed(index, delete)


def test_a_memory_moves_it_only_when_its_links_or_citations_change(index):
    _write(index)
    cited = DocumentTarget(
        scope='ws-a', path='docs/deploy.md', outline=outline_document(TEXT, markdown=True),
        input_digest=hashlib.sha256(TEXT.encode()).hexdigest(),
    )
    record = make_record('Deploys follow `docs/deploy.md`.')
    record = dataclasses.replace(record, citations=[build_citation_entry(
        source_record=record, target=CitationTarget(id=document_id('ws-a', 'docs/deploy.md'), content='', document=cited),
        source_quote=None, target_quote=None, now=utc_now(),
    )])
    # Memory is walked by every reader, whatever workspaces it selects.
    assert _changed(index, lambda: _project(index, record), scopes=())
    assert not _changed(index, lambda: _project(index, record), scopes=())
    noted = dataclasses.replace(record, metadata={'annotations': [make_annotation('See [[Glossary]].')]})
    assert _changed(index, lambda: _project(index, noted), scopes=())
    uncited = dataclasses.replace(noted, citations=[])
    assert _changed(index, lambda: _project(index, uncited), scopes=())

    def remove():
        index_projection.remove_record(index, record.id)
        index.commit()

    assert _changed(index, remove, scopes=())
    assert not _changed(index, remove, scopes=())


def test_an_imported_memory_moves_only_the_readers_of_its_source(index):
    _write(index)
    cited = DocumentTarget(
        scope='ws-a', path='docs/deploy.md', outline=outline_document(TEXT, markdown=True),
        input_digest=hashlib.sha256(TEXT.encode()).hexdigest(),
    )
    record = make_record('Deploys rebuild first.', origin=Origin.IMPORTED)
    note = make_annotation('The [deploy notes](docs/deploy.md) agree.', citations=[build_citation_entry(
        source_record=record, target=CitationTarget(id=document_id('ws-a', 'docs/deploy.md'), content='', document=cited),
        source_quote=None, target_quote=None, now=utc_now(),
    )])
    noted = dataclasses.replace(record, metadata={**record.metadata, 'annotations': [note]})
    source = noted.metadata['_daecore_source_id']
    consent = {noted.metadata['_daecore_source_consent_key']: {'enabled': True, 'source_id': source}}

    def project():
        index_projection.project_record(index, noted, [0.25] * DIMENSIONS, consent=consent)
        index.commit()

    def remove():
        index_projection.remove_record(index, noted.id)
        index.commit()

    # A reader whose consent does not admit the source sees nothing move.
    assert not _changed(index, project)
    assert _changed(index, remove, scopes=('ws-a', source))
    assert not _changed(index, project, scopes=())
    assert _changed(index, remove, scopes=(source,))


def test_archived_documents_move_only_a_reader_of_history(index):
    assert not _changed(index, lambda: _write(index, path='old/notes.md', state='sealed'))
    assert _changed(index, lambda: _write(index, TEXT + 'Later.\n', path='old/notes.md', state='sealed'), history=True)
    _write(index)
    # Archiving a visible document takes it out of the ordinary reader's view:
    # both readers see that move.
    for history in (False, True):
        state = 'sealed' if not history else 'live'
        assert _changed(index, lambda state=state: _write(index, state=state), history=history)


def test_a_folder_a_nested_workspace_owns_never_moves_the_enclosing_readers(index):
    roots = {'ws-a': '/work/a', 'ws-inner': '/work/a/vendor/inner'}
    for path in ('vendor/inner/notes.md', 'vendor/inner/deep/more.md'):
        assert not _changed(index, lambda path=path: _write(index, path=path), roots=roots)
    # A sibling whose name merely starts with the nested root's is this scope's.
    assert _changed(index, lambda: _write(index, path='vendor/inner2/notes.md'), roots=roots)
    assert _changed(index, lambda: _write(index, path='vendor/notes.md'), roots=roots)
    # Without the nested registration, the same folder is the reader's own.
    assert _changed(index, lambda: _write(index, TEXT + 'Again.\n', path='vendor/inner/notes.md'))
