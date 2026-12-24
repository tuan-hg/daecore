"""What the web page reader keeps of a page: every word the page shows, apart from its neighbors, and its structure."""
from __future__ import annotations

import re

import pytest
from hypothesis import given
from hypothesis import strategies as st

from daecore.document_extraction.readers import web_page
from daecore.documents.native.check import read_native


def _read(page: str):
    return read_native(web_page.read(page.encode()).finish(), format='html', input_digest=bytes(32), stem='page')


def _units(result) -> list[tuple[str, str]]:
    return [(unit.kind, result.document.text[unit.span.start:unit.span.end]) for unit in result.units]


def _outside(result) -> int | None:
    """The characters noted as left out around the main region; None for no such note."""
    return next((note.extent for note in result.notes if note.reason == 'HTML_outside_main_region'), None)


@pytest.mark.parametrize('opening', ['main', 'article', 'section', 'header', 'nav', 'aside', 'figure', 'footer', 'details',
                                     'hgroup', 'search', 'dialog', 'quarter-card', 'div', 'p'])
def test_a_page_reads_the_same_without_its_optional_tags(opening):
    """The parser keeps an element HTML 4 does not know in a head the page leaves open, and a head is not read."""
    shown = f'<{opening}><h1>Costs</h1><p>Total 1200</p></{opening}><p>Last words</p>'
    written = _read(f'<!doctype html><html><head><title>Q3</title></head><body>{shown}</body></html>')
    left_out = _read(f'<!doctype html><title>Q3</title>{shown}')
    assert _units(left_out) == _units(written)
    assert ('heading', 'Costs') in _units(left_out) and ('paragraph', 'Total 1200') in _units(left_out)
    assert (left_out.outline, left_out.notes) == (written.outline, written.notes)


def test_a_page_of_new_elements_alone_is_read_in_the_order_it_is_written():
    text = _read('<!doctype html><title>Q3</title><x-one>One</x-one>, then <x-two>Two</x-two><script>NEVER</script>'
                 '<div>Three</div>').document.text
    assert re.findall(r'\w+', text) == ['Q3', 'One', 'then', 'Two', 'Three']


@pytest.mark.parametrize('between', ['Paris 300<hr>Rome 900', 'Paris 300<center>Rome 900</center>',
                                     '<button>Paris 300</button><button>Rome 900</button>',
                                     '<select><option>Paris 300<option>Rome 900</select>',
                                     '<menu><li>Paris 300<li>Rome 900</menu>', '<textarea>Paris 300</textarea>Rome 900'])
def test_words_a_browser_shows_apart_are_never_joined(between):
    text = _read(f'<!doctype html><html><head><title>Prices</title></head><body>{between}</body></html>').document.text
    assert re.findall(r'\w+', text) == ['Prices', 'Paris', '300', 'Rome', '900']


def test_only_a_pages_single_article_is_its_main_region():
    nav, one, two = '<nav>Menu</nav>', '<article><h2>0.3.2</h2><p>Second</p></article>', '<article><p>First</p></article>'
    # Each release of a changelog is an article of its own: none of them is the page.
    several = _read(f'<html><body>{nav}{one}{two}</body></html>')
    assert several.document.text == 'Menu\n\n0.3.2\n\nSecond\n\nFirst' and _outside(several) is None
    # A comment inside an article, or a draft the page hides, makes no second one.
    comment = _read(f'<html><body>{nav}<article><p>Post</p>{two}</article></body></html>')
    assert comment.document.text == 'Post\n\nFirst' and _outside(comment) == len('Menu')
    draft = _read(f'<html><body>{nav}{one}<div hidden>{two}</div></body></html>')
    assert draft.document.text == '0.3.2\n\nSecond' and _outside(draft) == len('Menu')
    # A main region holds all of its articles.
    assert _read(f'<html><body>{nav}<main>{one}{two}</main></body></html>').document.text == '0.3.2\n\nSecond\n\nFirst'


def test_a_main_region_is_noted_only_when_the_page_shows_words_outside_it():
    region = '<main><p>All of it.</p></main>'
    assert _outside(_read(f'<html><body><script>let x = 1</script>{region}<p hidden>Draft</p></body></html>')) is None
    assert _outside(_read(f'<html><body>{region}<footer>Imprint</footer></body></html>')) == len('Imprint')


def test_words_a_table_holds_outside_its_cells_are_read_before_it():
    result = _read('<table id="t">Loose <b>words</b><tr hidden>HIDDEN<td>HIDDEN</td></tr><tbody><tr>more<td>Cell</td></tr>'
                   '</tbody><caption>Caption</caption></table>')
    assert _units(result) == [('paragraph', 'Loose wordsmore'), ('paragraph', 'Caption'), ('table', 'Cell')]
    assert [anchor.name for anchor in result.anchors] == ['t']


def test_a_name_on_an_element_with_no_words_is_kept_once():
    result = _read('<h2 id="heading"></h2><table><tr id="row"><td id="cell"></td></tr></table><p>Words</p>')
    assert [(anchor.name, anchor.offset) for anchor in result.anchors] == [('heading', 0), ('row', 0), ('cell', 0)]


_INLINE = ('b', 'span', 'a href="x.html"', 'code')
_BLOCK = ('p', 'div', 'section', 'li', 'ul', 'h2', 'blockquote', 'figure', 'figcaption', 'details', 'summary', 'form', 'center',
          'button', 'address', 'article', 'main', 'nav', 'pre', 'dialog', 'fieldset', 'legend')


def _nodes():
    """A page's content: ``None`` for a word, and an element's tag with its children."""
    return st.recursive(st.none(), lambda children: st.tuples(
        st.sampled_from([*_INLINE, *_BLOCK, 'table', 'template']), st.lists(children, max_size=4)), max_leaves=25)


def _written(node, words: list[str], shown: bool = True) -> str:
    """The node's HTML, adding the words a browser shows. Only inline elements take a space around them."""
    if node is None:
        word = f'w{len(words)}x'
        words.append(word if shown else '')
        return word
    tag, children = node
    inside = [_written(child, words, shown and tag != 'template') for child in children]
    inside = ''.join(f'<tr><td>{cell}</td></tr>' for cell in inside) if tag == 'table' else '<br>'.join(inside)
    written = f'<{tag}>{inside}</{tag.split()[0]}>'
    return f' {written} ' if tag in _INLINE else written


@given(st.lists(_nodes(), min_size=1, max_size=4), st.booleans())
def test_every_word_a_page_shows_is_read_whole_or_counted_as_left_out(content, tags_written):
    words: list[str] = []
    body = '<br>'.join(_written(node, words) for node in content)
    page = f'<html><head><title>Title</title></head><body>{body}</body></html>' if tags_written else \
        f'<title>Title</title>{body}'
    result = _read('<!doctype html>' + page)
    read = set(re.findall(r'\w+', result.document.text))
    shown = {'Title', *(word for word in words if word)}
    assert read <= shown
    # Words outside a main region are left out, and their note counts every character of them.
    assert sum(len(word) for word in shown - read) == (_outside(result) or 0)
