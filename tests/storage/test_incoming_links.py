"""Incoming written links: found through the keys stored beside each link, confirmed
by resolving it forward, so they always agree with outgoing resolution."""

from __future__ import annotations

import hashlib
from contextlib import closing

import pytest

from daecore.documents import identity
from daecore.documents.outline import outline_document
from daecore.documents.resolution import LinkSource, resolve_link
from daecore.memory import index_projection
from daecore.storage.index import chunk_projection, connections, document_writers, model_policy
from daecore.storage.index import document_state as documents
from tests._helpers.annotations import make_annotation
from tests._helpers.memory_links import current_memory_links
from tests._helpers.records import make_record

ROOTS = {'ws-a': 'C:/work/a', 'ws-b': 'C:/work/b', 'ws-inner': 'C:/work/a/vendor/inner'}
CORPUS = {
    ('ws-a', 'README.md'): (
        '# A\n\nSee [guide](docs/guide.md#install), [docs](docs/), [shared](../b/shared.md), '
        '[b](C:/work/b/README.md), [inner](vendor/inner/x.md), `docs/guide.md`, '
        '[case](DOCS/GUIDE.MD#install) and [top](#a).\n'
    ),
    ('ws-a', 'docs/README.md'): (
        '# Docs\n\n[[guide-note]] and [[x]], [up](../README.md) and [root](/README.md).\n'
    ),
    ('ws-a', 'docs/guide.md'): (
        '---\nname: guide-note\n---\n# Guide\n\n## Install\n\n'
        'See [self](#install), [docs index](./) and [storage](../specs/storage.md) §7.\n'
    ),
    ('ws-a', 'docs/x.md'): '# Docs x\n\nBack to [the guide](guide.md).\n',
    ('ws-a', 'specs/storage.md'): '# Storage\n\n## 7. Engine\n\nSee `docs/guide.md`.\n',
    ('ws-a', 'vendor/inner/x.md'): '# Shadowed by the inner workspace\n',
    ('ws-b', 'README.md'): '# B\n\nSee [a](../a/README.md) and [case](../A/docs/guide.md).\n',
    ('ws-b', 'shared.md'): '# Shared\n\n[[README]]\n',
    ('ws-inner', 'x.md'): '# Inner\n\nUp [outer](../../README.md).\n',
}
MEMORIES = (
    ('Deploys follow `docs/guide.md` and [storage](specs/storage.md#7-engine).', None),
    ('The shared page is [here](C:/work/b/shared.md).', None),
    ('Noted.', '[[x]] and `x.md` and [readme](README.md).'),
)
DIMENSIONS = model_policy.infer_embed_dim(model_policy.EMBED_MODEL)


def _memories():
    records = []
    for content, note in MEMORIES:
        record = make_record(content)
        if note is not None:
            record.metadata = {'annotations': [make_annotation(note)]}
        records.append(record)
    return records


def _build(path, corpus, records, *, reverse=False):
    conn = connections.open_db(path, encryption_key=b'x' * 32)
    chunk_projection.init_schema(conn)
    conn.execute('BEGIN')
    items = list(corpus.items())
    for (workspace, source_path), text in reversed(items) if reverse else items:
        document_writers.write_document(conn, document_writers.IndexedDocument(
            workspace_id=workspace, source_path=source_path, corpus_state='live',
            input_sha256=hashlib.sha256(text.encode()).hexdigest(),
            outline=outline_document(text, markdown=True),
        ))
    for record in records:
        index_projection.project_record(conn, record, [0.25] * DIMENSIONS)
    conn.commit()
    return conn


def _outgoing(conn, view, records, corpus):
    """Brute force: resolve every visible link forward, grouped by where it lands."""
    landed: dict[str, set] = {}
    for (workspace, path) in corpus:
        visible = view.document(workspace, path)
        if visible is None or visible.id != identity.document_id(workspace, path):
            continue
        stored = documents.read_document_by_id(conn, visible.id)
        for link in stored.links:
            resolution = resolve_link(link, LinkSource(workspace, path), view)
            if resolution.resolved:
                landed.setdefault(resolution.document.id, set()).add((visible.id, None, link.ordinal))
    for record in records:
        for owner, links in current_memory_links(conn, record).items():
            for link in links:
                resolution = resolve_link(link, LinkSource(), view)
                if resolution.resolved:
                    landed.setdefault(resolution.document.id, set()).add((record.id, owner, link.ordinal))
    return landed


def _pages(view, document, *, examine):
    """Every incoming link of one document, a page at a time, in source order."""
    found, after = [], None
    for _page in range(512):
        page, after, examined = view.incoming(document, after=after, examine=examine)
        assert examined <= examine
        found.extend((link.source_id, link.owner or '', link.link.ordinal) for link in page)
        if after is None:
            break
    else:
        pytest.fail('paging never finished')
    assert found == sorted(found) and len(found) == len(set(found))
    return {(source, owner or None, ordinal) for source, owner, ordinal in found}


def _incoming(view, corpus):
    incoming = {}
    for workspace, path in corpus:
        visible = view.document(workspace, path)
        if visible is None or visible.id != identity.document_id(workspace, path):
            continue
        incoming[visible.id] = _pages(view, visible, examine=8)
        # Both page sizes must agree with the independent outgoing oracle.
        assert _pages(view, visible, examine=1) == incoming[visible.id]
    return incoming


def _agrees(conn, records, corpus, selected, fold_case):
    view = documents.IndexLinkView(conn, selected, roots=ROOTS, fold_case=fold_case)
    outgoing = _outgoing(conn, view, records, corpus)
    incoming = _incoming(view, corpus)
    for doc_id, found in incoming.items():
        assert found == outgoing.get(doc_id, set()), doc_id
    assert set(outgoing) <= set(incoming)
    return incoming


@pytest.mark.parametrize('selected', [
    ('ws-a',), ('ws-a', 'ws-b'), ('ws-a', 'ws-b', 'ws-inner'), ('ws-b', 'ws-inner'),
])
@pytest.mark.parametrize('fold_case', [True, False])
def test_incoming_links_are_exactly_the_outgoing_links_that_land_there(tmp_path, selected, fold_case):
    records = _memories()
    conn = _build(tmp_path / 'index.db', CORPUS, records)
    with closing(conn):
        incoming = _agrees(conn, records, CORPUS, selected, fold_case)
        faults = documents.document_integrity_faults(conn)
    assert not {'link key without its link', 'memory link without its owner'} & set(faults)
    if selected == ('ws-a', 'ws-b', 'ws-inner'):
        # Every form lands somewhere: relative, folder page, climbing, absolute,
        # nested, mention, wiki name, self, section and memory links.
        guide = identity.document_id('ws-a', 'docs/guide.md')
        assert {source for source, _owner, _ordinal in incoming[guide]} >= {
            identity.document_id('ws-a', 'README.md'), identity.document_id('ws-a', 'docs/README.md'),
            identity.document_id('ws-a', 'docs/guide.md'), identity.document_id('ws-a', 'docs/x.md'),
            identity.document_id('ws-a', 'specs/storage.md'), records[0].id,
        }


def test_a_moved_file_and_a_cold_rebuild_keep_both_directions_in_agreement(tmp_path):
    moved = dict(CORPUS)
    moved[('ws-a', 'docs/setup/guide.md')] = moved.pop(('ws-a', 'docs/guide.md'))
    selected = ('ws-a', 'ws-b', 'ws-inner')
    records = _memories()
    first = _build(tmp_path / 'first.db', CORPUS, records)
    with closing(first):
        document_writers.delete_document(first, 'ws-a', 'docs/guide.md')
        text = moved[('ws-a', 'docs/setup/guide.md')]
        document_writers.write_document(first, document_writers.IndexedDocument(
            workspace_id='ws-a', source_path='docs/setup/guide.md', corpus_state='live',
            input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
        ))
        first.commit()
        live = _agrees(first, records, moved, selected, True)
    cold = _build(tmp_path / 'cold.db', moved, records, reverse=True)
    with closing(cold):
        assert _agrees(cold, records, moved, selected, True) == live


@pytest.mark.parametrize('fold_case', [False, True])
@pytest.mark.parametrize('hidden', ['nested', 'origin', 'archive'])
def test_hidden_document_sources_do_not_spend_the_incoming_page(tmp_path, fold_case, hidden):
    path = 'vendor/inner/shadow.md' if hidden == 'nested' else 'hidden.md'
    corpus = {('ws-a', 'README.md'): '# Root\n', ('ws-a', path): '[root](/README.md)'}
    with closing(_build(tmp_path / 'index.db', corpus, [])) as conn:
        if hidden == 'origin':
            conn.execute("UPDATE documents SET origin='imported' WHERE source_path=?", (path,))
        elif hidden == 'archive':
            conn.execute("UPDATE documents SET corpus_state='sealed' WHERE source_path=?", (path,))
        view = documents.IndexLinkView(conn, ['ws-a'], roots=ROOTS, fold_case=fold_case)
        target = view.document('ws-a', 'README.md')
        assert view.document('ws-a', path) is None
        assert view.incoming(target, examine=1) == ((), None, 0)
        if hidden == 'archive':
            historical = documents.IndexLinkView(conn, ['ws-a'], roots=ROOTS, history=True, fold_case=fold_case)
            found, _after, examined = historical.incoming(target, examine=1)
            assert len(found) == examined == 1


def test_case_sensitive_workspace_roots_keep_incoming_and_outgoing_links_equal(tmp_path):
    corpus = {('upper', 'source.md'): '[target](../a/target.md)', ('lower', 'target.md'): '# Target\n'}
    with closing(_build(tmp_path / 'index.db', corpus, [])) as conn:
        view = documents.IndexLinkView(conn, ['upper', 'lower'],
                                       roots={'upper': '/work/A', 'lower': '/work/a'}, fold_case=False)
        target = view.document('lower', 'target.md')
        assert _outgoing(conn, view, [], corpus)[target.id]
        found, after, examined = view.incoming(target, examine=8)
        assert {(link.source_id, link.owner, link.link.ordinal) for link in found} == _outgoing(conn, view, [], corpus)[target.id]
        assert after is None and examined == 1


def test_an_incoming_page_does_not_sort_every_link_to_a_busy_file(tmp_path):
    corpus = {('ws-a', 'README.md'): '# Root\n'}
    work = []
    for count in (10, 1_000):
        linked = {**corpus, **{('ws-a', f'links/{n}.md'): '[root](/README.md)' for n in range(count)}}
        with closing(_build(tmp_path / f'{count}.db', linked, [])) as conn:
            view = documents.IndexLinkView(conn, ['ws-a'], roots=ROOTS)
            target = view.document('ws-a', 'README.md')
            steps = 0

            def counted():
                nonlocal steps
                steps += 1
                return 0

            conn.set_progress_handler(counted, 1)
            try:
                found, after, examined = view.incoming(target, examine=8)
            finally:
                conn.set_progress_handler(None, 0)
            assert len(found) == examined == 8 and after is not None
            work.append(steps)
    # Tree seeks can grow slightly; sorting the whole fan-in grows 100-fold.
    assert work[1] < 2 * work[0], work
