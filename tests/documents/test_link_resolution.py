"""Link resolution: one fixture per rule, judged only among what the reader may see."""

from __future__ import annotations

import builtins
import hashlib
import os
import pathlib

import pytest

from daecore.documents.links import written_links
from daecore.documents.markup_reader import read_markup
from daecore.documents.outline import explicit_text_outline, outline_document
from daecore.documents.resolution import LinkSource, resolve_link
from daecore.storage.index import chunk_projection, connections, document_writers, link_view
from daecore.storage.index import document_reads as documents

ROOTS = {
    'ws-a': 'C:/work/a',
    'ws-b': 'C:/work/b',
    'ws-c': 'C:/work/c',
    'ws-inner': 'C:/work/a/vendor/inner',
}

A_README = (
    '# A\n\n## Setup\n\nFirst.\n\n## Setup\n\nSecond.\n\n## 7. Résumé Tips\n\nTips.\n\n'
    '<a id="html-anchor"></a>\n\nAnchored.\n\n## Attr {#custom}\n\nAttributed.\n'
)
CORPUS = {
    ('ws-a', 'README.md'): A_README,
    ('ws-a', 'x.md'): '# Root x\n\n## 1 Root\n',
    ('ws-a', 'docs/guide.md'): '---\nname: guide-note\n---\n# Guide\n\n## Install Steps\n\nRun it.\n',
    ('ws-a', 'docs/README.md'): '# Docs\n',
    ('ws-a', 'docs/index.md'): '# Docs index\n',
    ('ws-a', 'docs/x.md'): '# Docs x\n\n## 1 Local\n',
    ('ws-a', 'docs/twin.md'): '# Twin\n',
    ('ws-a', 'docs/twin.txt'): 'Twin text.\n',
    ('ws-a', 'docs/data.json'): None,
    ('ws-a', 'notes/index.md'): '# Notes\n',
    ('ws-a', 'specs/storage.md'): (
        '# Storage\n\n## 7. Engine\n\n## 7.2 Resolution\n\n## 8 Other\n\n## 8. Again\n'
        '\n## 7zip\n\n## 7.2alpha\n\n## 9zip\n\n## 9.2alpha\n'
        '\n## 10: Engine\n\n## 11- Resolution\n'
    ),
    ('ws-a', 'archive/old.md'): '# Old\n',
    ('ws-a', 'docs/links.md'): (
        '# Links\n\nSee [storage](../specs/storage.md) §7, [[guide-note#Install Steps]], '
        '`x.md`, [gone](missing.md) and [setup](https://github.com/o/a/blob/main/README.md#setup-1), '
        'but not https://github.com/o/a.\n'
    ),
    ('ws-a', 'vendor/inner/x.md'): '# Shadowed by the inner workspace\n',
    ('ws-a', 'notes/plan.org'): '* Plan\n** Release Policy\nShip it.\n** Release Policy\nAgain.\n',
    ('ws-a', 'notes/guide.rst'): 'Guide\n=====\n\nInstall Steps\n-------------\n\nRun it.\n',
    ('ws-b', 'README.md'): '# B\n',
    ('ws-b', 'shared.md'): '# Shared\n',
    ('ws-c', 'README.md'): '# C\n',
    ('ws-c', 'docs/guide.md'): '# Guide clone\n',
    ('ws-inner', 'x.md'): '# Inner\n',
}


@pytest.fixture(scope='module')
def index(tmp_path_factory):
    conn = connections.open_db(tmp_path_factory.mktemp('links') / 'index.db', encryption_key=b'x' * 32)
    chunk_projection.init_schema(conn)
    conn.execute('BEGIN')
    for (workspace, path), text in CORPUS.items():
        raw = (text if text is not None else '{"record": 1}').encode('utf-8')
        suffix = path.rsplit('.', 1)[-1]
        document_writers.write_document(conn, document_writers.IndexedDocument(
            workspace_id=workspace,
            source_path=path,
            corpus_state='live',
            input_sha256=hashlib.sha256(raw).hexdigest(),
            outline=(
                explicit_text_outline(read_markup(raw, path)) if suffix in ('org', 'rst')
                else outline_document(text, markdown=suffix == 'md') if text is not None else None
            ),
            record_units=(raw.decode('utf-8'),) if text is None else None,
        ))
    conn.commit()
    try:
        yield conn
    finally:
        conn.close()


def _view(index, selected=('ws-a', 'ws-b'), **options):
    options.setdefault('roots', ROOTS)
    options.setdefault('fold_case', True)
    return link_view.IndexLinkView(index, selected, **options)


def _resolve(index, written: str, source: LinkSource, *, view=None, **options):
    [link] = [link for link in written_links(written, markdown_text=True) if link.kind != 'section'] \
        if '§' not in written else [written_links(written, markdown_text=True)[-1]]
    return resolve_link(link, source, view or _view(index), **options)


def _where(resolution):
    if not resolution.resolved:
        return (resolution.counted, resolution.reason)
    heading = resolution.heading.title if resolution.heading is not None else None
    return (resolution.document.workspace_id, resolution.document.path, heading, resolution.match)


GUIDE = LinkSource('ws-a', 'docs/guide.md')
README = LinkSource('ws-a', 'README.md')
MEMORY = LinkSource()


@pytest.mark.parametrize('written', [
    '[guide](DOCS/GUIDE.MD#install-steps)', '[folder](DOCS/)', '`DOCS/GUIDE.MD`',
])
def test_a_unique_case_different_indexed_path_is_labeled(index, written):
    landed = _resolve(index, written, README)
    assert landed.resolved
    assert landed.document.path == ('docs/README.md' if 'folder' in written else 'docs/guide.md')
    assert landed.path_case_fallback is True
    exact = _resolve(index, '[guide](docs/guide.md#install-steps)', README)
    assert exact.resolved and exact.path_case_fallback is False


def test_case_fallback_refuses_visible_collisions_and_exact_paths_win(tmp_path):
    conn = connections.open_db(tmp_path / 'case.db', encryption_key=b'x' * 32)
    chunk_projection.init_schema(conn)
    try:
        for path in ('GUIDE.md', 'Guide.md'):
            raw = b'# Guide\n\nEvidence.\n'
            document_writers.write_document(conn, document_writers.IndexedDocument(
                workspace_id='ws-a', source_path=path, corpus_state='live',
                input_sha256=hashlib.sha256(raw).hexdigest(),
                outline=outline_document(raw.decode(), markdown=True),
            ))
        conn.commit()
        assert _where(_resolve(conn, '[guide](guide.md)', README)) == (True, 'ambiguous')
        exact = _resolve(conn, '[guide](Guide.md)', README)
        assert exact.resolved and exact.document.path == 'Guide.md' and not exact.path_case_fallback
    finally:
        conn.close()


def test_case_fallback_cannot_reveal_a_nested_unselected_workspace(index):
    view = _view(index, ('ws-a',), fold_case=False)
    assert _where(_resolve(index, '[inner](VENDOR/INNER/X.MD)', README, view=view)) == (
        True, 'not available here',
    )


@pytest.mark.parametrize(('written', 'expected'), [
    ('[s](../specs/storage.md)', ('ws-a', 'specs/storage.md', None, 'exact')),
    ('[s](/specs/storage.md)', ('ws-a', 'specs/storage.md', None, 'exact')),
    ('[s](storage.md)', (True, 'not available here')),
    ('[b](../../b/shared.md)', ('ws-b', 'shared.md', None, 'exact')),
    ('[c](../../c/README.md)', (True, 'not available here')),
    ('[i](#install-steps)', ('ws-a', 'docs/guide.md', 'Install Steps', 'exact')),
    ('[x](../x.md)', ('ws-a', 'x.md', None, 'exact')),
])
def test_paths_in_a_document_are_relative_to_its_folder_or_workspace_root(index, written, expected):
    assert _where(_resolve(index, written, GUIDE)) == expected


@pytest.mark.parametrize(('written', 'fold_case', 'expected'), [
    ('[s](C:\\work\\a\\specs\\storage.md)', True, ('ws-a', 'specs/storage.md', None, 'exact')),
    ('[s](c:/WORK/A/specs/storage.md)', True, ('ws-a', 'specs/storage.md', None, 'exact')),
    ('[s](c:/WORK/A/specs/storage.md)', False, (True, 'not available here')),
    ('[s](file:///C:/work/b/shared.md)', True, ('ws-b', 'shared.md', None, 'exact')),
    # Inside the selected workspace's folder, but the nested registered workspace holds it.
    ('[s](C:/work/a/vendor/inner/x.md)', True, (True, 'not available here')),
    ('[s](C:/work/c/README.md)', True, (True, 'not available here')),
])
def test_absolute_paths_land_in_the_registered_workspace_that_holds_them(index, written, fold_case, expected):
    view = _view(index, fold_case=fold_case)
    assert _where(_resolve(index, written, README, view=view)) == expected


def test_a_character_whose_lower_case_is_longer_never_changes_how_a_path_is_owned(index):
    # "İ" lowercases to two characters; it stays as written while the rest folds.
    view = _view(index, ('ws-t',), roots={**ROOTS, 'ws-t': 'C:/work/İstanbul'})
    assert view.locate(None, 'c:/WORK/İstanbul/notes/a.md') == ('ws-t', 'notes/a.md')
    assert _view(index, ('ws-a',)).locate(None, 'C:/Work/A/docs/İstanbul.md') == (
        'ws-a', 'docs/İstanbul.md',
    )
    # A nested workspace that is not selected still owns its folder, however cased.
    nested = _view(index, ('ws-a',), roots={**ROOTS, 'ws-nested': 'C:/work/a/İnner'})
    assert nested.locate('ws-a', 'İNNER/x.md') is None


def test_an_arbitrary_absolute_path_is_not_available_here_without_touching_the_disk(index, monkeypatch):
    view = _view(index)
    links = written_links(
        '[a](C:\\Windows\\win.md) [b](/etc/passwd.md) `D:\\secret\\notes.md` [c](~/private.md) '
        '[d](//server/share/x.md) [e](../../../../outside.md)',
        markdown_text=True,
    )

    def refuse(*args, **kwargs):
        raise AssertionError('link resolution touched the filesystem')

    for owner, name in (
        (os, 'stat'), (os, 'lstat'), (os, 'listdir'), (os, 'scandir'), (os.path, 'exists'),
        (os.path, 'isfile'), (os.path, 'isdir'), (pathlib.Path, 'exists'), (pathlib.Path, 'stat'),
        (pathlib.Path, 'is_file'), (pathlib.Path, 'is_dir'), (builtins, 'open'),
    ):
        monkeypatch.setattr(owner, name, refuse)
    outcomes = [resolve_link(link, README, view) for link in links]
    monkeypatch.undo()
    by_form = [
        (link.form, outcome.counted, outcome.reason)
        for link, outcome in zip(links, outcomes, strict=True)
    ]
    assert by_form == [
        ('explicit', True, 'not available here'),
        ('explicit', True, 'not available here'),
        ('mention', False, None),
        ('explicit', True, 'not available here'),
        ('explicit', True, 'web address'),
        ('explicit', True, 'not available here'),
    ]


@pytest.mark.parametrize(('written', 'expected'), [
    ('[d](docs/)', ('ws-a', 'docs/README.md', None, 'exact')),
    ('[d](docs)', ('ws-a', 'docs/README.md', None, 'exact')),
    ('[n](notes/)', ('ws-a', 'notes/index.md', None, 'exact')),
    ('[e](empty/)', (True, 'not available here')),
    ('[r](/)', ('ws-a', 'README.md', None, 'exact')),
])
def test_a_folder_resolves_to_its_readme_then_its_index(index, written, expected):
    assert _where(_resolve(index, written, README)) == expected


@pytest.mark.parametrize(('fragment', 'expected'), [
    ('setup', ('Setup', 'exact')),
    ('setup-1', ('Setup', 'exact')),
    ('user-content-setup', ('Setup', 'exact')),
    ('7-résumé-tips', ('7. Résumé Tips', 'exact')),
    ('html-anchor', ('7. Résumé Tips', 'exact')),
    ('custom', ('Attr', 'exact')),
    ('7-resume-tips', ('7. Résumé Tips', 'fallback')),
    ('Resume_Tips', ('7. Résumé Tips', 'fallback')),
    ('résumé tips', ('7. Résumé Tips', 'fallback')),
])
def test_a_heading_matches_github_anchors_then_explicit_anchors_then_its_text(index, fragment, expected):
    resolution = _resolve(index, f'[h](README.md#{fragment.replace(" ", "%20")})', README)
    assert (resolution.heading.title, resolution.match) == expected
    assert resolution.target.startswith('doc_') and resolution.target != resolution.document.id


@pytest.mark.parametrize(('written', 'expected'), [
    ('[h](notes/plan.org#release-policy)', ('ws-a', 'notes/plan.org', 'Release Policy', 'exact')),
    ('[h](notes/plan.org#plan)', ('ws-a', 'notes/plan.org', 'Plan', 'exact')),
    ('[h](notes/plan.org#Release%20Policy)', (True, 'ambiguous')),
    ('[h](notes/guide.rst#install-steps)', ('ws-a', 'notes/guide.rst', 'Install Steps', 'exact')),
    ('[h](notes/guide.rst#Install_Steps)', ('ws-a', 'notes/guide.rst', 'Install Steps', 'fallback')),
    ('[h](notes/guide.rst#top)', ('ws-a', 'notes/guide.rst', None, 'exact')),
    ('[h](notes/guide.rst#missing)', (True, 'not available here')),
    ('[h](docs/twin.txt#anything)', (True, 'not available here')),
])
def test_a_fragment_into_a_markup_outline_names_its_heading_as_in_markdown(index, written, expected):
    # A reader's own headings take GitHub anchors, numbered over the outline, and the same fallbacks.
    assert _where(_resolve(index, written, README)) == expected


def test_a_markup_outlines_repeated_heading_is_told_apart_by_its_numbered_anchor(index):
    first = _resolve(index, '[h](notes/plan.org#release-policy)', README)
    second = _resolve(index, '[h](notes/plan.org#release-policy-1)', README)
    assert (first.heading.duplicate, second.heading.duplicate) == (0, 1)
    assert first.target != second.target


def test_duplicate_headings_are_told_apart_by_their_numbered_anchor(index):
    first = _resolve(index, '[h](README.md#setup)', README)
    second = _resolve(index, '[h](README.md#setup-1)', README)
    assert first.heading.duplicate == 0 and second.heading.duplicate == 1
    assert first.target != second.target


@pytest.mark.parametrize(('written', 'expected'), [
    ('[h](README.md#SETUP)', (True, 'ambiguous')),
    ('[h](README.md#missing)', (True, 'not available here')),
    ('[h](README.md#top)', ('ws-a', 'README.md', None, 'exact')),
    ('[h](README.md#)', ('ws-a', 'README.md', None, 'exact')),
    ('[h](docs/data.json#anything)', ('ws-a', 'docs/data.json', None, 'exact')),
])
def test_a_fragment_is_matched_or_refused_never_guessed(index, written, expected):
    assert _where(_resolve(index, written, README)) == expected


@pytest.mark.parametrize(('written', 'expected'), [
    ('[[guide-note]]', ('ws-a', 'docs/guide.md', None, 'exact')),
    ('[[Guide-Note]]', ('ws-a', 'docs/guide.md', None, 'exact')),
    ('[[index]]', ('ws-a', 'docs/index.md', None, 'exact')),
    ('[[twin.txt]]', ('ws-a', 'docs/twin.txt', None, 'exact')),
    ('[[twin]]', (True, 'ambiguous')),
    ('[[storage]]', (True, 'not available here')),
    ('[[guide-note#Install Steps]]', ('ws-a', 'docs/guide.md', 'Install Steps', 'exact')),
    ('[[guide-note#install steps]]', ('ws-a', 'docs/guide.md', 'Install Steps', 'fallback')),
])
def test_a_wiki_name_matches_a_declared_name_then_a_file_name_in_its_own_folder(index, written, expected):
    assert _where(_resolve(index, written, GUIDE)) == expected


@pytest.mark.parametrize(('written', 'expected'), [
    ('`specs/storage.md`', ('ws-a', 'specs/storage.md', None, 'exact')),
    ('`x.md`', ('ws-a', 'docs/x.md', None, 'exact')),
    ('`twin.txt`', ('ws-a', 'docs/twin.txt', None, 'exact')),
    ('`nothing/here.md`', (True, 'not available here')),
    ('`src/daecore/module.py`', (True, 'not available here')),
])
def test_a_path_mention_distinguishes_held_targets_from_unresolved_references(index, written, expected):
    assert _where(_resolve(index, written, GUIDE)) == expected


@pytest.mark.parametrize(('source', 'written', 'expected'), [
    (LinkSource('ws-a', '.claude/README.md'), '`README.md`', (True, 'not available here')),
    (GUIDE, '`README.MD`', ('ws-a', 'docs/README.md', None, 'exact')),
    (MEMORY, '`README.md`', (False, None)),
    (MEMORY, '`README.md#foo/bar.md`', (False, None)),
    (MEMORY, '`README.md#foo%2Fbar.md`', (False, None)),
    (MEMORY, r'`README.md#foo\bar.md`', (False, None)),
    (GUIDE, '`x.md#foo/bar.md`', ('ws-a', 'docs/x.md', None, 'exact')),
    (MEMORY, '`./README.md`', ('ws-a', 'README.md', None, 'exact')),
    (MEMORY, '`folder/../README.md`', ('ws-a', 'README.md', None, 'exact')),
    (MEMORY, r'`.\README.md:12`', ('ws-a', 'README.md', None, 'exact')),
    (MEMORY, '`.%2FREADME.md#L12`', ('ws-a', 'README.md', None, 'exact')),
    (MEMORY, '`/README.md`', ('ws-a', 'README.md', None, 'exact')),
    (MEMORY, '[readme](README.md)', ('ws-a', 'README.md', None, 'exact')),
])
def test_bare_code_filenames_need_a_source_folder(index, source, written, expected):
    from daecore.documents.resolution import link_keys

    link, = written_links(written, markdown_text=True)
    assert _where(resolve_link(link, source, _view(index, ('ws-a',)))) == expected
    if source == MEMORY and expected == (False, None):
        assert link_keys(link, source) == ()
    elif source == MEMORY:
        assert link_keys(link, source) == ('any\treadme.md',)
    if source.path == '.claude/README.md':
        assert link_keys(link, source) == ('rel\tws-a\t.claude/readme.md',)


def test_section_after_explicit_link_keeps_that_links_folder(index):
    from daecore.documents.resolution import link_keys

    file_link, section = written_links('[local](x.md) §1', markdown_text=True)
    assert _where(resolve_link(file_link, GUIDE, _view(index))) == ('ws-a', 'docs/x.md', None, 'exact')
    assert _where(resolve_link(section, GUIDE, _view(index))) == ('ws-a', 'docs/x.md', '1 Local', 'exact')
    assert link_keys(section, GUIDE) == link_keys(file_link, GUIDE) == ('rel\tws-a\tdocs/x.md',)


def test_prose_paths_wait_for_their_audit(index):
    assert _where(_resolve(index, 'Read specs/storage.md first.', GUIDE)) == (False, None)
    assert _where(_resolve(index, 'Read specs/storage.md first.', GUIDE, prose_paths=True)) == (
        'ws-a', 'specs/storage.md', None, 'exact',
    )


@pytest.mark.parametrize(('written', 'expected'), [
    ('[s](../specs/storage.md) §7', ('ws-a', 'specs/storage.md', '7. Engine', 'exact')),
    ('[s](../specs/storage.md) §7.2', ('ws-a', 'specs/storage.md', '7.2 Resolution', 'exact')),
    ('[s](../specs/storage.md#8-other) §7', ('ws-a', 'specs/storage.md', '7. Engine', 'exact')),
    ('[s](../specs/storage.md) §8', (True, 'ambiguous')),
    ('[s](../specs/storage.md) §9', (False, None)),
    ('[s](../specs/storage.md) §9.2', (False, None)),
    ('[s](../specs/storage.md) §10.', ('ws-a', 'specs/storage.md', '10: Engine', 'exact')),
    ('[s](../specs/storage.md) §11', ('ws-a', 'specs/storage.md', '11- Resolution', 'exact')),
])
def test_a_section_number_after_a_link_names_a_heading_in_the_linked_document(index, written, expected):
    assert _where(_resolve(index, written, GUIDE)) == expected


@pytest.mark.parametrize('written', [
    # An address into a registered workspace's repository is a web address like any other.
    '[s](https://github.com/o/a/blob/main/specs/storage.md#7-engine)',
    '<https://github.com/o/a/tree/main/docs>',
    '[w](https://example.com/page)',
])
def test_web_addresses_stay_external(index, written):
    assert _where(_resolve(index, written, MEMORY)) == (True, 'web address')


@pytest.mark.parametrize(('written', 'selected', 'expected'), [
    ('[g](docs/guide.md)', ('ws-a', 'ws-c'), (True, 'ambiguous')),
    ('[g](docs/guide.md)', ('ws-a', 'ws-b'), ('ws-a', 'docs/guide.md', None, 'exact')),
    ('[r](README.md)', ('ws-a', 'ws-b'), (True, 'ambiguous')),
    ('[r](README.md)', ('ws-b',), ('ws-b', 'README.md', None, 'exact')),
    ('[f](#frag)', ('ws-a',), (True, 'not available here')),
    ('`docs/guide.md`', ('ws-b',), (True, 'not available here')),
])
def test_memory_text_paths_resolve_only_when_unique_among_visible_workspaces(index, written, selected, expected):
    assert _where(_resolve(index, written, MEMORY, view=_view(index, selected))) == expected


def test_a_document_in_an_archive_folder_resolves_like_any_other(index):
    assert _where(_resolve(index, '[o](archive/old.md)', README)) == ('ws-a', 'archive/old.md', None, 'exact')


def test_stored_links_resolve_like_freshly_extracted_ones(index):
    stored = documents.read_document(index, 'ws-a', 'docs/links.md')
    fresh = outline_document(CORPUS[('ws-a', 'docs/links.md')], markdown=True).links
    assert stored.links == fresh
    source = LinkSource('ws-a', 'docs/links.md')
    view = _view(index)
    outcomes = [_where(resolve_link(link, source, view)) for link in stored.links]
    assert outcomes == [
        ('ws-a', 'specs/storage.md', None, 'exact'),
        ('ws-a', 'specs/storage.md', '7. Engine', 'exact'),
        ('ws-a', 'docs/guide.md', 'Install Steps', 'exact'),
        ('ws-a', 'docs/x.md', None, 'exact'),
        (True, 'not available here'),
        (True, 'web address'),
    ]
    assert documents.read_document(index, 'ws-a', 'docs/guide.md').declared_name == 'guide-note'


@pytest.mark.parametrize('written', [
    '[s](README.md#setup-1)', '[s](README.md#html-anchor)',
    '[[README#7. Résumé Tips]]', '[s](README.md#resume_tips)', '[s](specs/storage.md) §7.2',
])
def test_heading_matches_use_bounded_indexed_reads(index, written):
    statements = []
    index.set_trace_callback(statements.append)
    try:
        found = _resolve(index, written, README)
    finally:
        index.set_trace_callback(None)
    assert found.resolved
    lookups = [sql for sql in statements if 'FROM document_outline' in sql or 'FROM document_anchors' in sql]
    assert lookups and all('LIMIT 1' in sql or 'LIMIT 2' in sql for sql in lookups), lookups


@pytest.mark.parametrize(('written', 'queries'), [
    ('[[guide-note]]', 1), ('[[guide]]', 2), ('[folder](../docs/)', 1), ('[folder](../notes/)', 1),
])
def test_document_names_do_not_load_every_file_in_the_folder(index, written, queries):
    statements = []
    index.set_trace_callback(statements.append)
    try:
        found = _resolve(index, written, GUIDE, view=_view(index, ('ws-a',)))
    finally:
        index.set_trace_callback(None)
    assert found.resolved
    lookups = [sql for sql in statements if 'JOIN documents' in sql or 'FROM documents' in sql]
    assert len(lookups) == queries and all('LIMIT 2' in sql for sql in lookups), lookups


@pytest.mark.parametrize('kind', ['file', 'stem', 'declared', 'path', 'written'])
def test_name_lookup_work_excludes_unrelated_folders_and_stops_at_ambiguity(tmp_path, kind):
    conn = connections.open_db(tmp_path / 'bounded.db', encryption_key=b'x' * 32)
    chunk_projection.init_schema(conn)
    text = '---\nname: topic\n---\n# Guide\n'
    outline = outline_document(text, markdown=True)
    digest = hashlib.sha256(text.encode()).hexdigest()

    def write(path):
        document_writers.write_document(conn, document_writers.IndexedDocument('ws-a', path, 'live', digest, outline))

    def lookup():
        steps = 0

        def tick():
            nonlocal steps
            steps += 1

        conn.set_progress_handler(tick, 1)
        try:
            view = _view(conn)
            if kind == 'written':
                matches = view.case_matches('ws-a', 'DOCS/guide.md')
            elif kind == 'path':
                matches = view.find_documents('ws-a', '', 'path', ('docs/guide.md',), case_insensitive=True)
            else:
                matches = view.find_documents(
                    'ws-a', 'DOCS', kind, ({'file': 'guide.md', 'stem': 'guide', 'declared': 'topic'}[kind],),
                    case_insensitive=True,
                )
        finally:
            conn.set_progress_handler(None, 0)
        return [match.path for match in matches], steps

    try:
        write('docs/Guide.md')
        conn.commit()
        paths, before = lookup()
        assert paths == ['docs/Guide.md']
        for i in range(1000):
            write(f'elsewhere/{i}/Guide.md')
        conn.commit()
        paths, after = lookup()
        assert paths == ['docs/Guide.md']
        # Allow index-depth overhead, not a scan through unrelated files.
        assert after <= before + 100
        if kind == 'declared':
            for i in range(1000):
                write(f'docs/peer-{i:04}.md')
            conn.commit()
            paths, ambiguous = lookup()
            assert paths == ['docs/Guide.md', 'docs/peer-0000.md']
            assert ambiguous <= after + 100
    finally:
        conn.close()


def test_name_limits_follow_visibility_and_preserve_unicode_casefolding(tmp_path):
    conn = connections.open_db(tmp_path / 'names.db', encryption_key=b'x' * 32)
    chunk_projection.init_schema(conn)
    try:
        for filename in ('a.md', 'b.md', 'c.md', 'İdea.md'):
            text = '---\nname: Résumé\n---\n# Named\n' if filename != 'İdea.md' else '# Unicode\n'
            document_writers.write_document(conn, document_writers.IndexedDocument(
                workspace_id='ws-a', source_path='docs/' + filename, corpus_state='live',
                input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True),
            ))
        conn.commit()
        # Two nested workspaces' shadow rows sort first. Neither may consume
        # one of the two candidates used to establish ambiguity.
        roots = {**ROOTS, 'nested': 'C:/work/a/docs/b.md', 'nested-a': 'C:/work/a/docs/a.md'}
        view = _view(conn, ('ws-a',), roots=roots)
        found = _resolve(conn, '[[RÉSUMÉ]]', GUIDE, view=view)
        assert found.resolved and found.document.path == 'docs/c.md'
        unshadowed = _resolve(conn, '[[RÉSUMÉ]]', GUIDE, view=_view(conn, ('ws-a',)))
        assert unshadowed.reason == 'ambiguous'
        for written in ('[[i̇dea]]', '[[i̇dea.md]]'):
            found = _resolve(conn, written, GUIDE, view=view)
            assert found.resolved and found.document.path == 'docs/İdea.md'
    finally:
        conn.close()


@pytest.mark.parametrize('name', ['Straße.md', 'Λόγος.md', 'İdea.md'])
def test_part_of_a_path_finds_a_name_whose_letters_fold_in_more_than_one_way(tmp_path, name):
    from daecore.documents.resolution import document_at_path

    conn = connections.open_db(tmp_path / 'names.db', encryption_key=b'x' * 32)
    chunk_projection.init_schema(conn)
    try:
        text = '# Named\n'
        document = document_writers.IndexedDocument(
            workspace_id='ws-a', source_path=f'docs/notes/{name}', corpus_state='live',
            input_sha256=hashlib.sha256(text.encode()).hexdigest(), outline=outline_document(text, markdown=True))
        document_writers.write_document(conn, document)
        for spec in (f'notes/{name}', name, f'elsewhere/{name}'):
            assert document_at_path(_view(conn), spec, ('ws-a',)) == document.id, spec
    finally:
        conn.close()


@pytest.mark.parametrize(('written', 'selected', 'expected'), [
    ('[i](/vendor/inner/x.md)', ('ws-a',), (True, 'not available here')),
    ('[i](vendor/inner/x.md)', ('ws-a',), (True, 'not available here')),
    ('[i](vendor/inner/)', ('ws-a',), (True, 'not available here')),
    ('[i](/vendor/inner/x.md)', ('ws-a', 'ws-inner'), ('ws-inner', 'x.md', None, 'exact')),
    ('`vendor/inner/x.md`', ('ws-a', 'ws-inner'), ('ws-inner', 'x.md', None, 'exact')),
])
def test_a_nested_registered_workspace_owns_its_paths_however_they_are_written(
    index, written, selected, expected,
):
    assert _where(_resolve(index, written, README, view=_view(index, selected))) == expected


def test_fold_path_lowers_each_character_alone_and_keeps_every_offset():
    from daecore.documents.resolution import fold_path

    def one_by_one(path):
        return ''.join(lower if len(lower := character.lower()) == 1 else character for character in path)

    kelvin, dotted_capital_i, sharp_s = chr(0x212A), chr(0x0130), chr(0x1E9E)
    samples = (''.join(map(chr, range(128))), 'Docs/Guide/README.md', f'{dotted_capital_i}stanbul/Notes.md',
               f'Units/{kelvin}.md', f'Stra{sharp_s}e/ΟΔΟΣ.TXT')
    for sample in samples:
        assert fold_path(sample) == one_by_one(sample)
        assert len(fold_path(sample)) == len(sample)
    assert fold_path('Docs/Guide/README.md') == 'docs/guide/readme.md'
    # No word-final form: a whole-string lower case would end this name differently.
    assert fold_path('ΟΔΟΣ') == 'οδοσ' != 'ΟΔΟΣ'.lower()
    # Its lower case is two characters, so it stays as written.
    assert fold_path(dotted_capital_i) == dotted_capital_i
    assert fold_path(kelvin) == 'k'
