"""Written links: each counted form, what never counts, and exact written spans."""

from __future__ import annotations

import pytest

from daecore.documents.link_targets import link_target
from daecore.documents.links import code_path, heading_key, written_links
from daecore.documents.outline import outline_document


def _links(text: str):
    return written_links(text, markdown_text=True)


def _summary(text: str):
    return [
        (link.form, link.kind, link.target_kind, link.target, link.fragment, link.section)
        for link in _links(text)
    ]


def test_every_span_is_the_exact_written_text() -> None:
    text = (
        '# Héading with [a](a.md)\n\n'
        '> quoted [q](q.md) and `c/code.md`\n'
        '> - listed [l](l.md)\n\n'
        '- item [i](i.md)\n'
        '    continued [c](c.md)\n\n'
        '| cell | cell |\n| --- | --- |\n| [t](t.md) | [t](t.md) |\n'
    )
    links = _links(text)
    encoded = text.encode('utf-8')
    assert [link.written for link in links] == [
        '[a](a.md)', '[q](q.md)', '`c/code.md`', '[l](l.md)', '[i](i.md)', '[c](c.md)',
        '[t](t.md)', '[t](t.md)',
    ]
    for link in links:
        assert encoded[link.start:link.end].decode('utf-8') == link.written
    # The two identical table cells keep their own positions.
    assert links[-2].start < links[-1].start


def test_a_cell_is_placed_after_the_cells_before_it_even_when_they_hold_no_link() -> None:
    text = '| code | link |\n| --- | --- |\n| `[t](t.md)` | [t](t.md) |\n'
    [link] = _links(text)
    assert link.start == text.encode('utf-8').rindex(b'[t](t.md)')


@pytest.mark.parametrize('row', ['`x/y.md` | `x/y.md`', '| `x/y.md` | `x/y.md`', '`x/y.md` | `x/y.md` |'])
def test_identical_cells_keep_their_own_spans_whatever_pipes_edge_the_row(row: str) -> None:
    text = f'a | b\n--|--\n{row}\n'
    links = _links(text)
    encoded = text.encode('utf-8')
    assert [encoded[link.start:link.end] for link in links] == [b'`x/y.md`', b'`x/y.md`']
    assert links[0].end <= links[1].start


def test_markdown_links_of_every_style_are_explicit() -> None:
    text = (
        'Inline [a](docs/a.md#part "title"), reference [b][ref], collapsed [ref][], '
        'shortcut [ref], autolink <https://example.com/x>, spaced [s](my%20file.md).\n\n'
        '[ref]: specs/ref.md\n[unused]: unused.md\n'
    )
    assert _summary(text) == [
        ('explicit', 'markdown', 'path', 'docs/a.md', 'part', None),
        ('explicit', 'markdown', 'path', 'specs/ref.md', None, None),
        ('explicit', 'markdown', 'path', 'specs/ref.md', None, None),
        ('explicit', 'markdown', 'path', 'specs/ref.md', None, None),
        ('explicit', 'markdown', 'address', 'https://example.com/x', None, None),
        ('explicit', 'markdown', 'path', 'my file.md', None, None),
    ]


def test_html_links_and_wiki_links_are_explicit() -> None:
    text = (
        'See <a href="docs/h.md#h">h</a> and [[Other Note]], [[note#Some Heading|label]], '
        '[[#Local]].\n\n<div>\n<a href="block.md">block</a>\n</div>\n'
    )
    assert _summary(text) == [
        ('explicit', 'html', 'path', 'docs/h.md', 'h', None),
        ('explicit', 'wiki', 'name', 'Other Note', None, None),
        ('explicit', 'wiki', 'name', 'note', 'Some Heading', None),
        ('explicit', 'wiki', 'self', '', 'Local', None),
        ('explicit', 'html', 'path', 'block.md', None, None),
    ]


@pytest.mark.parametrize('repeats', [1, 1_000])
@pytest.mark.parametrize('tail', ['', '\n<a href="hidden.md" id="hidden">hidden</a>'])
def test_unfinished_html_comments_never_expose_links_or_anchors(repeats, tail, monkeypatch):
    from html.parser import HTMLParser

    data_calls = []
    handle_data = HTMLParser.handle_data

    def measured_data(self, value):
        data_calls.append(len(value))
        assert len(data_calls) <= 5, 'incomplete comments must not recover one suffix at a time'
        return handle_data(self, value)

    monkeypatch.setattr(HTMLParser, 'handle_data', measured_data)
    text = ('<div>\n<a href="before.md" id="before">visible</a>\n'
            + '<!--' * repeats + tail)
    outline = outline_document(text, markdown=True)
    assert [link.target for link in outline.links] == ['before.md']
    assert [anchor.name for anchor in outline.anchors] == ['before']


def test_html_comments_preserve_complete_tags_and_quoted_comment_markers():
    text = ('<div>\n<a href="before.md" title="literal <!-- marker" id="before">visible</a>\n'
            '<!-- <a href="hidden.md" id="hidden">hidden</a> -->\n'
            '<script>"<a href=\'example.md\' id=\'example\'>"</script>\n'
            '<a href="after.md" id="after"/>\n</div>')
    outline = outline_document(text, markdown=True)
    assert [link.target for link in outline.links] == ['before.md', 'after.md']
    # Anchors in one HTML block share its position and sort by name.
    assert [anchor.name for anchor in outline.anchors] == ['after', 'before']
    raw = text.encode('utf-8')
    assert all(raw[link.start:link.end].decode('utf-8') == link.written for link in outline.links)


def test_code_paths_are_mentions_and_code_that_is_not_a_path_is_not() -> None:
    text = (
        'Files `docs/a.md`, `README.md`, `src/x.py:12`, `C:\\repo\\b.md`, '
        'but not `os.path`, `a b.md`, `--out=c.md` or `.gitignore`.'
    )
    assert _summary(text) == [
        ('mention', 'code', 'path', 'docs/a.md', None, None),
        ('mention', 'code', 'path', 'README.md', None, None),
        ('mention', 'code', 'path', 'src/x.py', None, None),
        ('mention', 'code', 'absolute', 'C:/repo/b.md', None, None),
    ]


def test_prose_paths_are_extracted_as_mentions() -> None:
    assert _summary('Read docs/specs/storage.md, then ../notes/b.txt.') == [
        ('mention', 'prose', 'path', 'docs/specs/storage.md', None, None),
        ('mention', 'prose', 'path', '../notes/b.txt', None, None),
    ]


def test_a_section_number_counts_only_right_after_an_explicit_document_link() -> None:
    text = (
        'See [storage](specs/storage.md) §7.2, [[note]] § 3 and [web](https://example.com) §4. '
        'A bare §5 is not a link.'
    )
    assert _summary(text) == [
        ('explicit', 'markdown', 'path', 'specs/storage.md', None, None),
        ('mention', 'section', 'path', 'specs/storage.md', None, '7.2'),
        ('explicit', 'wiki', 'name', 'note', None, None),
        ('mention', 'section', 'name', 'note', None, '3'),
        ('explicit', 'markdown', 'address', 'https://example.com', None, None),
    ]
    assert [link.written for link in _links(text) if link.kind == 'section'] == ['§7.2', '§ 3']


@pytest.mark.parametrize('text', [
    '<a href="x.md">label</a> §7',
    'See <a href="x.md">label</a> §7.',
    '<div>\n<a href="x.md">label</a> §7\n</div>',
    '<a href="x.md">\nlabel\n</a> §7',
    '<a href="x.md"/> §7',
])
def test_html_section_mentions_follow_the_complete_link(text):
    links = _links(text)
    assert [(link.kind, link.target, link.section) for link in links] == [
        ('html', 'x.md', None), ('section', 'x.md', '7'),
    ]
    assert links[-1].written == '§7'
    assert links[-1].start == text.encode().index('§7'.encode())


@pytest.mark.parametrize('suffix', ['7zip', '7.2alpha', '7_guide', '7.2.3beta'])
def test_a_numeric_prefix_of_a_word_is_not_a_section_reference(suffix):
    [link] = _links(f'[guide](guide.md) §{suffix}')
    assert link.kind == 'markdown' and link.target == 'guide.md'


@pytest.mark.parametrize('text', [
    'See <a href="x.md"> §7 inside</a>.',
    '<div><a href="x.md"> §7 inside</a></div>',
    'See <a href="x.md"> §7 without a closing tag.',
    'See <a href="https://example.com">external</a> §7.',
])
def test_html_labels_and_unfinished_or_external_links_have_no_section_mention(text):
    [link] = _links(text)
    assert link.kind == 'html' and link.section is None


@pytest.mark.parametrize('tag', ['script', 'style'])
@pytest.mark.parametrize('closed', [False, True])
def test_inline_raw_text_does_not_supply_links(tag, closed):
    text = (f'Before [before](before.md) <{tag}>'
            '<a href="fake.md"> [fake](fake.md) [[fake]] `fake/x.md` fake/y.md')
    if closed:
        text += f'</{tag}> [after](after.md)'
    assert [link.target for link in _links(text)] == ['before.md', *(['after.md'] if closed else [])]


def test_a_repository_address_is_an_ordinary_web_address() -> None:
    # Written as a link it stays an external link; written bare it is no link,
    # and the path inside it is not a prose path either.
    text = (
        'Bare https://github.com/o/r/blob/main/docs/a.md#setup, linked '
        '[b](https://github.com/o/r/tree/main/docs), and plain https://example.com/a/b.md.'
    )
    assert _summary(text) == [
        ('explicit', 'markdown', 'address', 'https://github.com/o/r/tree/main/docs', None, None),
    ]


@pytest.mark.parametrize(('text', 'expected'), [
    ('```\n[fenced](a.md) `b/c.md` [[d]]\n```\n', []),
    ('    [indented](a.md)\n', []),
    ('<!-- [commented](a.md) <a href="b.md">b</a> -->\n', []),
    ('![image](a.md) <img src="b.md">\n', []),
    ('\\[escaped](a.md) and \\[\\[not wiki\\]\\]\n', []),
    ('---\nname: x\nsee: [[front-matter]]\n---\n', []),
    ('[![badge](badge.svg)](https://example.com/ci)\n', [('markdown', 'address', 'https://example.com/ci')]),
    ('[script](javascript:alert(1)) [inline](data:text/plain,hi)\n', []),
])
def test_excluded_syntax_does_not_hide_an_enclosing_link(text: str, expected) -> None:
    links = _links(text)
    assert [(link.kind, link.target_kind, link.target) for link in links] == expected


def test_links_carry_the_outline_entry_holding_them() -> None:
    outline = outline_document(
        'Lead [a](a.md).\n\n# One\n\n[b](b.md)\n\n## Two [c](c.md)\n\nText [d](d.md).\n',
        markdown=True,
    )
    assert [(link.target, link.entry) for link in outline.links] == [
        ('a.md', 0), ('b.md', 1), ('c.md', 2), ('d.md', 2),
    ]


def test_plain_text_counts_only_prose_paths() -> None:
    # Plain text has no link or code syntax: brackets and backticks are characters.
    outline = outline_document(
        'See [x](x.md), `y/z.md`, https://gitlab.com/g/r/-/blob/dev/a.md and notes/b.txt.\n',
        markdown=False,
    )
    assert [(link.kind, link.target) for link in outline.links] == [
        ('prose', 'y/z.md'),
        ('prose', 'notes/b.txt'),
    ]


def test_a_front_matter_name_is_declared() -> None:
    assert outline_document('---\nname: my-note\ntype: x\n---\nBody.\n', markdown=True).declared_name == 'my-note'
    assert outline_document('+++\nname = "toml-note"\n+++\nBody.\n', markdown=True).declared_name == 'toml-note'
    assert outline_document('No front matter.\n', markdown=True).declared_name is None


@pytest.mark.parametrize(('href', 'expected'), [
    ('docs/a.md', ('path', 'docs/a.md', None)),
    ('./docs/../a.md?plain=1#Part%20Two', ('path', 'a.md', 'Part Two')),
    ('../../up.md', ('path', '../../up.md', None)),
    ('/README.md', ('rooted', 'README.md', None)),
    ('/', ('rooted', './', None)),
    ('docs/', ('path', 'docs/', None)),
    ('#only', ('self', '', 'only')),
    ('C:\\Users\\x\\a.md', ('absolute', 'C:/Users/x/a.md', None)),
    ('/../escape.md', ('rooted', 'escape.md', None)),
    ('file:///C:/repo/a.md', ('absolute', 'C:/repo/a.md', None)),
    ('https://example.com/a#b', ('address', 'https://example.com/a', 'b')),
    ('mailto:me@example.com', ('address', 'mailto:me@example.com', None)),
])
def test_written_destinations_become_unresolved_targets(href: str, expected) -> None:
    assert link_target(href) == expected


@pytest.mark.parametrize(('code', 'expected'), [
    ('docs/a.md', 'docs/a.md'), ('README.md', 'README.md'), ('config.json', 'config.json'),
    ('src/x.py:12:4', 'src/x.py'), ('docs/x.md#L1-L2', 'docs/x.md'),
    ('os.path', None), ('v1.2', None), ('a b.md', None), ('.gitignore', None),
    ('$HOME/a.md', None), ('https://x.com/a.md', None), ('*.md', None),
])
def test_code_is_a_path_only_when_it_looks_like_one(code: str, expected) -> None:
    assert code_path(code) == expected


@pytest.mark.parametrize(('text', 'key'), [
    ('7. Résumé', 'resume'),
    ('7-resume', 'resume'),
    ('§7 Engine', 'engine'),
    ('72-engine', 'engine'),
    ('Heading_with-mixed  SPACES', 'heading with mixed spaces'),
    ("What's New?", 'whats new'),
    ('2026', ''),
])
def test_the_heading_text_fallback_ignores_accents_case_separators_and_section_numbers(text, key) -> None:
    assert heading_key(text) == key


@pytest.mark.parametrize('suffix', [
    '.adoc', '.csv', '.json', '.jsonl', '.log', '.markdown', '.md', '.mdx', '.ndjson',
    '.org', '.rst', '.txt',
])
def test_supported_filenames_are_link_mentions(suffix: str) -> None:
    [link] = _links(f'See `guide{suffix}`.')
    assert (link.form, link.kind, link.target) == ('mention', 'code', f'guide{suffix}')


def test_a_malformed_file_address_stays_an_unresolved_link_without_failing() -> None:
    [link] = _links('A broken [bad](file://[) link.\n')
    assert (link.form, link.target_kind) == ('explicit', 'absolute')
    assert outline_document('# T\n\n[bad](file://[)\n', markdown=True).links


def test_escaped_wiki_brackets_are_text() -> None:
    assert _links(r'Literal \[[guide]] stays text.') == ()
    assert [link.target for link in _links(r'Escaped slash \\[[guide]] still links.')] == ['guide']


@pytest.mark.parametrize(('text', 'written'), [
    ('- item\n\t- nested [a](a.md) and `b/c.md`\n', ['[a](a.md)', '`b/c.md`']),
    ('| a | b |\n| - | - |\n| `x\\|y.md` [l](l.md) | [m](m.md) |\n', ['[l](l.md)', '[m](m.md)']),
    ('> quote [q](q.md)\n>\tcontinued [r](r.md)\n', ['[q](q.md)', '[r](r.md)']),
    ('1. first\n   [s](s.md)\n\n   ```\n   [t](t.md)\n   ```\n', ['[s](s.md)']),
])
def test_every_written_text_is_exactly_its_source_span(text: str, written: list[str]) -> None:
    encoded = text.encode('utf-8')
    links = _links(text)
    assert [(link.written, link.start, link.end) for link in links] == [
        (piece, encoded.index(piece.encode()), encoded.index(piece.encode()) + len(piece.encode()))
        for piece in written
    ]


@pytest.mark.parametrize(('line', 'per_line'), [
    ('[x](x.md)\n', 1),
    # Wiki links found after the Markdown links sit between them.
    ('[[g]] [x](x.md)\n', 2),
])
def test_a_long_paragraph_of_links_extracts_in_linear_time(line: str, per_line: int) -> None:
    import time

    text = line * 20000
    started = time.perf_counter()
    links = _links(text)
    assert len(links) == 20000 * per_line
    assert time.perf_counter() - started < 10


def test_a_cell_the_parser_rewrote_keeps_later_cells_inside_their_own_boundaries() -> None:
    text = '| a | b |\n| - | - |\n| x\\|y `[t](t.md)` | [t](t.md) |\n'
    [link] = _links(text)
    assert link.start == text.encode('utf-8').rindex(b'[t](t.md)')


def _starts(text: str, needle: bytes) -> list[int]:
    encoded, found, position = text.encode('utf-8'), [], 0
    while (position := encoded.find(needle, position)) >= 0:
        found.append(position)
        position += 1
    return found


@pytest.mark.parametrize('text', [
    '| a | b |\n| - | - |\n| x\\|y `[t](t.md)` [t](t.md) [t](t.md) | [z](z.md) |\n',
    '- prefix\n\t`[t](t.md)` [t](t.md)\n',
    'a\x00 `[t](t.md)` [t](t.md)\n',
    '| a | b |\n| - | - |\n| x\x00 `[t](t.md)` [t](t.md) | [z](z.md) |\n',
])
def test_repeated_links_in_rewritten_text_keep_their_own_occurrences(text: str) -> None:
    t_links = [link.start for link in _links(text) if link.target == 't.md']
    # The first occurrence of the text is inside the code span; the links are the other two.
    assert t_links == _starts(text, b'[t](t.md)')[1:]


@pytest.mark.parametrize('text', [
    '> | a | b |\n> | - | - |\n> | [a](a.md) | [b](b.md) |\n',
    '- item\n\n  | a | b |\n  | - | - |\n  | [a](a.md) | [b](b.md) |\n',
    # The parser escapes a pipe that directly follows a backslash, whatever came before it.
    '| a | b |\n| - | - |\n| x\\\\|y [a](a.md) | [b](b.md) |\n',
])
def test_cells_in_containers_and_after_backslashes_keep_their_own_text(text: str) -> None:
    links = {link.target: link for link in _links(text)}
    for target in ('a.md', 'b.md'):
        needle = f'[{target[0]}]({target})'.encode()
        assert links[target].start == _starts(text, needle)[0]
        assert links[target].written == needle.decode()


def test_a_wide_table_does_not_rescan_its_source_for_every_cell() -> None:
    columns = 4000
    text = ('|' + 'a|' * columns + '\n') + ('|' + '-|' * columns + '\n') + (
        '|' + 'b|' * (columns - 1) + '[last](last.md)|\n'
    )
    source_reads = [0]

    class CountedSource(str):
        def __getitem__(self, key):
            value = super().__getitem__(key)
            source_reads[0] += len(value)
            assert source_reads[0] <= 8 * len(text), 'row placement must not rescan each row per cell'
            return CountedSource(value)

    [link] = _links(CountedSource(text))
    assert (link.target, link.written, link.start) == ('last.md', '[last](last.md)', text.index('[last]'))


@pytest.mark.parametrize('text', [
    '---\nname: "\\u0000note"\n---\nBody.\n',
    '---\nname: "\\0note"\n---\nBody.\n',
    '---\nname: "line\\nbreak"\n---\nBody.\n',
    '---\nname: "\\nname"\n---\nBody.\n',
    '---\nname: "\\uD800"\n---\nBody.\n',
    '---\nname: "\\U00110000"\n---\nBody.\n',
    '---\nname: "\\UFFFFFFFF"\n---\nBody.\n',
])
def test_a_declared_name_with_invalid_characters_is_not_declared(text: str) -> None:
    assert outline_document(text, markdown=True).declared_name is None


def test_the_parser_replaces_a_nul_before_any_anchor_is_named() -> None:
    outline = outline_document('# T\n\n<a id="\x00x"></a> <a id="ok"></a>\n', markdown=True)
    names = {anchor.name for anchor in outline.anchors if anchor.kind == 'html'}
    assert names == {'�x', 'ok'}


@pytest.mark.parametrize(('front', 'name'), [
    ('---\nname: guide # public name\n---\n', 'guide'),
    ('---\nname: "a # b"  # comment\n---\n', 'a # b'),
    ("---\nname: 'it''s'\n---\n", "it's"),
    ('---\nname: "say \\"hi\\""\n---\n', 'say "hi"'),
    ('+++\nname = "toml-note" # c\n+++\n', 'toml-note'),
    ("+++\nname = 'C:\\notes'\n+++\n", 'C:\\notes'),
    ('---\nname: tag#inside\n---\n', 'tag#inside'),
    ('---\nname:   \n---\n', None),
    ('---\nname: "caf\\u00e9"\n---\n', 'café'),
    ('+++\nname = "caf\\u00e9 \\U0001F600"\n+++\n', 'café \U0001F600'),
    ('---\nname: "tab\\there"\n---\n', None),
    # An escape the decoder does not know leaves the document without a declared name.
    ('---\nname: "odd\\qescape"\n---\n', None),
])
def test_a_declared_name_follows_yaml_and_toml_scalar_rules(front: str, name) -> None:
    assert outline_document(front + 'Body.\n', markdown=True).declared_name == name


@pytest.mark.parametrize('front', [
    '---\nname: "alpha" garbage\n---\n',
    '---\nname: alpha\nname: beta\n---\n',
    '---\nname: [alpha, beta]\n---\n',
    '---\nname: |\n  alpha\n---\n',
    '+++\n[other]\nname = "alpha"\n+++\n',
    "+++\nname = 'it''s'\n+++\n",
    '+++\nname = "alpha"\nname = "beta"\n+++\n',
])
def test_invalid_or_nested_metadata_does_not_invent_a_file_name(front):
    assert outline_document(front + 'Body.\n', markdown=True).declared_name is None
