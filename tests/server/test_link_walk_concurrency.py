"""Walks while the index changes underneath: a 500-file branch switch and a new generation."""

from __future__ import annotations

import hashlib
import threading
from contextlib import closing, contextmanager

import pytest

from daecore.documents.identity import document_id
from daecore.documents.outline import outline_document
from daecore.server.reads.continuations import ContinuationCache, CursorRestart
from daecore.server.reads.link_graph import IndexGraph
from daecore.server.reads.link_walks import (
    PageLimits,
    WalkRequest,
    walk_page,
)
from daecore.storage.index import connections, pointer
from daecore.storage.index.document_writers import (
    IndexedDocument,
    replace_workspace_documents,
    write_document,
)
from daecore.storage.index.generations import candidates as index_candidates
from tests._helpers.serving_index import create_index, index_memory_snapshot, publish_index

WS = 'ws-a'
ROOTS = {WS: 'C:/work/a'}
HUB = '# Hub\n\nEverything links here.\n'
FILES = 500
REQUEST = WalkRequest(document_id(WS, 'hub.md'), direction='in', max_depth=1, workspaces=(WS,))


def _document(path, text):
    return IndexedDocument(
        workspace_id=WS, source_path=path, corpus_state='live',
        input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
    )


def _branch(name):
    """One branch's files: every one links to the hub."""
    return [
        _document(f'{name}/file{number:03d}.md', f'# {name} {number}\n\nBack to [the hub](../hub.md).\n')
        for number in range(FILES)
    ] + [_document('hub.md', HUB)]


def _checkout(path, name):
    with closing(connections.open_db(path)) as conn:
        conn.execute('BEGIN')
        replace_workspace_documents(conn, WS, _branch(name))
        conn.commit()


def _pages(path, *, between, generation=lambda: 'g'):
    """Page one walk to its end, each page in its own read snapshot, calling
    ``between`` after each page with the pages read so far."""

    @contextmanager
    def graph():
        with closing(connections.open_db(path)) as conn, index_memory_snapshot(conn, None) as (index, snapshot):
            yield IndexGraph(
                conn=index, store=snapshot, request=REQUEST, roots=ROOTS, scopes=(WS,), consent={},
                memory_selection=('SELECT NULL AS id WHERE 0', ()),
                memory_available=False,
            )

    cache, cursor, pages, restarts = ContinuationCache(), None, [], []
    for _ in range(400):
        try:
            page = walk_page(
                REQUEST, cursor=cursor, open_graph=graph, epoch='e', generation=generation(), cache=cache,
                limits=PageLimits(items=20),
            )
        except CursorRestart as restart:
            restarts.append(restart.code)
            break
        pages.append(page)
        between(pages)
        cursor = page.cursor
        if cursor is None:
            break
    return pages, restarts


def test_a_walk_pages_through_a_500_file_branch_switch_without_refusal(tmp_path):
    path = tmp_path / 'index.db'
    create_index(path)
    _checkout(path, 'main')
    staged, commit, committed = threading.Event(), threading.Event(), threading.Event()

    def switch():
        with closing(connections.open_db(path)) as writer:
            writer.execute('BEGIN IMMEDIATE')
            replace_workspace_documents(writer, WS, _branch('feature'))
            staged.set()
            commit.wait(60)
            writer.commit()
        committed.set()

    worker = threading.Thread(target=switch)

    def between(pages):
        if len(pages) == 1:
            worker.start()
            assert staged.wait(60)
        elif len(pages) == 3:
            # Two pages were read while the switch held its write open.
            commit.set()
            worker.join(60)
            assert committed.is_set()

    try:
        pages, restarts = _pages(path, between=between)
    finally:
        # An assertion or read failure must also release the waiting writer.
        commit.set()
        if worker.ident is not None:
            worker.join(60)
        assert not worker.is_alive()
    assert restarts == []
    assert [page.links_changed for page in pages[:3]] == [False, False, False]
    assert pages[3].links_changed and pages[-1].links_changed
    assert pages[-1].status == 'complete' and len(pages) > 4
    reached = [item.item for page in pages for item in page.items]
    assert len(reached) == len(set(reached))


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_new_generation_restarts_the_walk_never_completing_falsely(tmp_path):
    base = tmp_path / 'index.db'
    _checkout(publish_index(base), 'main')

    def rebuild(pages):
        if len(pages) == 2:
            second = publish_index(base)
            with closing(connections.open_db(second)) as conn:
                write_document(conn, _document('hub.md', HUB))
                conn.commit()

    pages, restarts = _pages(base, between=rebuild, generation=lambda: str(pointer.resolve_index_path(base)))
    assert restarts == ['generation_retired']
    assert [page.status for page in pages] == ['partial', 'partial']


@pytest.mark.usefixtures('generation_publication_authority')
def test_a_generation_being_built_refuses_no_page(tmp_path):
    base = tmp_path / 'index.db'
    _checkout(publish_index(base), 'main')
    candidates = []

    def build(pages):
        if len(pages) == 2:
            candidates.append(index_candidates.begin_generation(base))

    pages, restarts = _pages(base, between=build, generation=lambda: str(pointer.resolve_index_path(base)))
    assert candidates and restarts == []
    assert pages[-1].status == 'complete'
    assert sum(len(page.items) for page in pages) == FILES + 1
