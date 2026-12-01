"""Input fingerprints and document dates are ordinary row preparation."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from daecore.classifier.inputs import input_digest, section_input
from daecore.retrieval.build import source as build_source
from daecore.retrieval.build.source import group_logical_sections
from daecore.retrieval.corpus_date import DATED_IN_DOCUMENT, parse_frontmatter


def test_frontmatter_reads_only_dates_and_does_not_change_type_text(tmp_path):
    text = '---\ntype: decision\ndate: "2026-01-02"\nupdated: 2026-01-03T10:00:00Z\n---\nbody'
    path = tmp_path / 'note.md'
    path.write_text(text, encoding='utf-8')
    config = SimpleNamespace(repo_root=tmp_path)
    frontmatter, head = build_source.doc_frontmatter(config, 'note.md', {})
    assert frontmatter == {'date': '2026-01-02', 'updated': '2026-01-03t10:00:00z'}
    assert head == text
    assert parse_frontmatter('---\ntype: decision\n---\nbody') == {}


def test_an_empty_front_matter_block_reads_no_date_from_the_body():
    """An empty block closes on the line after it opens: a date line in the body, above a later rule line, is not
    the document's date."""
    assert parse_frontmatter('---\n---\n\nShipped notes.\ndate: 2026-01-02\n\n---\n\nTail.\n') == {}
    assert parse_frontmatter('---\ndate: 2026-01-02\n---') == {'date': '2026-01-02'}


def test_a_toml_block_gives_no_date_even_from_a_date_line_in_its_strings():
    """Only a YAML block's date and updated lines are read: inside a TOML block such a line can be text."""
    assert parse_frontmatter('+++\ndescription = """\ndate: 1999-02-03\n"""\n+++\nbody') == {}


def test_frontmatter_reads_a_bounded_head_of_a_large_file(tmp_path):
    path = tmp_path / 'large.md'
    path.write_text('---\ndate: 2026-01-02\n---\n' + 'body ' * 100_000, encoding='utf-8')
    frontmatter, head = build_source.doc_frontmatter(SimpleNamespace(repo_root=tmp_path), 'large.md', {})
    assert frontmatter == {'date': '2026-01-02'}
    assert len(head) == 4096


def test_frontmatter_head_is_full_length_in_marked_utf32_with_crlf_line_ends(tmp_path):
    # Four bytes to a character, and two characters to each line end that the head joins into one.
    (tmp_path / 'wide.md').write_bytes(('x\r\n' * 3000).encode('utf-32'))
    _frontmatter, head = build_source.doc_frontmatter(SimpleNamespace(repo_root=tmp_path), 'wide.md', {})
    assert head == 'x\n' * 2048


def test_preparation_resolves_each_document_once_and_shares_the_build_git_state(tmp_path, monkeypatch):
    from daecore.retrieval.corpus_date import GitState

    (tmp_path / 'a.md').write_text('---\ndate: 2026-01-02\n---\n', encoding='utf-8')
    (tmp_path / 'b.md').write_text('---\nupdated: 2026-02-03\n---\n', encoding='utf-8')
    config = SimpleNamespace(repo_root=tmp_path)
    chunks = [
        {'source_path': 'a.md', 'section_path': 'A (part 2/2)', 'content': 'last',
         'metadata': {'classification_group': 'group'}},
        {'source_path': 'a.md', 'section_path': 'A (part 1/2)', 'content': '\ufefffirst\r\nline',
         'metadata': {'classification_group': 'group'}},
        {'source_path': 'a.md', 'section_path': 'B', 'content': 'independent'},
        {'source_path': 'b.md', 'section_path': 'B', 'content': 'another document'},
    ]
    calls = []
    resolve = build_source.resolve_corpus_date

    def observed(*args, **kwargs):
        calls.append((args[0], kwargs['git_state']))
        return resolve(*args, **kwargs)

    monkeypatch.setattr(build_source, 'resolve_corpus_date', observed)
    state, dates = GitState(), {}
    try:
        build_source.prepare_corpus_chunks(config, chunks, git_state=state, date_cache=dates)
        # Another window/source occurrence reuses the document's date.
        build_source.prepare_corpus_chunks(config, chunks[2:], git_state=state, date_cache=dates)
        assert calls == [('a.md', state), ('b.md', state)]
    finally:
        state.close()
    for group in group_logical_sections(chunks):
        assert {chunk['classifier_input_digest'] for chunk in group} == {input_digest(section_input(group))}
    assert chunks[0]['classifier_input_digest'] == input_digest('\ufefffirst\r\nline\n\nlast')
    assert [(chunk['corpus_date'], chunk['corpus_date_basis']) for chunk in chunks] == [
        ('2026-01-02', DATED_IN_DOCUMENT), ('2026-01-02', DATED_IN_DOCUMENT),
        ('2026-01-02', DATED_IN_DOCUMENT), ('2026-02-03', DATED_IN_DOCUMENT),
    ]


@pytest.mark.parametrize('heading', [None, 'Repeated'])
def test_same_heading_does_not_join_independent_records(tmp_path, heading):
    chunks = [{'source_path': None, 'section_path': heading, 'content': text} for text in ('first', 'second')]
    build_source.prepare_corpus_chunks(SimpleNamespace(repo_root=tmp_path), chunks)
    assert [chunk['classifier_input_digest'] for chunk in chunks] == [input_digest('first'), input_digest('second')]
    assert all(chunk['corpus_date'] is None and chunk['corpus_date_basis'] is None for chunk in chunks)
