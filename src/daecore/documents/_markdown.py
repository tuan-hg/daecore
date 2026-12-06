"""The one Markdown parse every document rule reads.

A CommonMark parser with GitHub's table extension and raw HTML recognised. Link
destinations are kept as written (only escapes and entities decoded), and the
inline rules that consume a link, image, autolink, code span or inline HTML
record where their construct lies in the inline source, so outlines and written
links come from a single parse with exact positions.

Document readers import the parser and its token type here so concurrent first
use initializes the package in the same order.
"""

from __future__ import annotations

import re
import tomllib
from datetime import date, time
from functools import cache

import yaml
from markdown_it import MarkdownIt
from markdown_it.rules_block import table
from markdown_it.rules_inline import autolink, backtick, emphasis, html_inline, image, link
from markdown_it.token import Token as Token
from yaml.nodes import MappingNode, ScalarNode

# The body, with its final line break, may be empty: the closing line can follow the opening one at once.
_FRONT_MATTER = re.compile(r'\A(---|\+\+\+)[ \t]*\n((?:.*?\n)??)\1[ \t]*(?:\n|\Z)', re.DOTALL)
# Nothing is rendered, so only destinations that can never name a document --
# scripts and inline data -- stay plain text; a ``file:`` link names a path.
_NOT_A_DESTINATION = re.compile(r'(?:vbscript|javascript|data):', re.IGNORECASE)

# The token each tracked rule opens its construct with.
_TRACKED = (
    ('link', link, 'link_open'),
    ('image', image, 'image'),
    ('autolink', autolink, 'link_open'),
    ('backticks', backtick, 'code_inline'),
    ('html_inline', html_inline, 'html_inline'),
)


def _tracked(rule, primary: str):
    def run(state, silent: bool) -> bool:
        start = state.pos
        before = len(state.tokens)
        found = rule(state, silent)
        if found and not silent:
            for token in state.tokens[before:]:
                if token.type == primary:
                    token.meta['span'] = (start, state.pos)
                    break
        return found

    return run


def _tracked_emphasis(state, silent: bool) -> bool:
    """Keep delimiter positions until CommonMark decides which are emphasis."""
    start = state.pos
    found = emphasis.tokenize(state, silent)
    if found and not silent:
        # push() also flushes preceding pending text. Only the trailing
        # marker tokens belong to this delimiter run.
        for offset, token in enumerate(state.tokens[-(state.pos - start):]):
            token.meta['emphasis_offset'] = start + offset
    return found


def _located_table(state, start_line, end_line, silent):
    """Capture row starts while the block parser still knows the quote and list indentation."""
    first = len(state.tokens)
    found = table(state, start_line, end_line, silent)
    if found and not silent:
        for token in state.tokens[first:]:
            if token.type == 'tr_open':
                line = token.map[0]
                token.meta['row_start'] = state.bMarks[line] + state.tShift[line]
    return found


def _keep_nested_source(tokenize):
    """Keep the nonblank source the block parser skips at its recursion ceiling."""
    def run(state, start, end):
        if state.level < state.md.options.maxNesting:
            return tokenize(state, start, end)
        first = state.skipEmptyLines(start)
        before = len(state.tokens)
        tokenize(state, start, end)
        if first < state.line and len(state.tokens) == before:
            token = state.push('unparsed_block', '', 0)
            token.map = [first, state.line]

    return run


def table_cell_ranges(row: str, start: int) -> list[tuple[int, int]]:
    """Document ranges between unescaped pipes in a source row without its container prefix."""
    cells, cursor = [], 0
    for match in re.finditer(r'(?<!\\)\|', row):
        cells.append((cursor, match.start()))
        cursor = match.end()
    cells.append((cursor, len(row)))
    if len(cells) > 1 and row.lstrip().startswith('|') and not row[:cells[0][1]].strip():
        cells = cells[1:]
    if len(cells) > 1 and row.rstrip().endswith('|') and not row[cells[-1][0]:].strip():
        cells = cells[:-1]
    return [(start + lo, start + hi) for lo, hi in cells]


@cache
def markdown(*, locate_blocks: bool = False) -> MarkdownIt:
    """The shared parser; construct spans land in ``token.meta['span']``."""
    parser = MarkdownIt('commonmark', {'html': True, 'inline_definitions': locate_blocks}).enable('table')
    if locate_blocks:
        parser.block.ruler.at('table', _located_table, {'alt': ['paragraph', 'reference']})
        parser.block.tokenize = _keep_nested_source(parser.block.tokenize)
    parser.normalizeLink = lambda url: url
    parser.validateLink = lambda url: _NOT_A_DESTINATION.match(url.strip()) is None
    for name, rule, primary in _TRACKED:
        parser.inline.ruler.at(name, _tracked(rule, primary))
    parser.inline.ruler.at('emphasis', _tracked_emphasis)
    return parser


def front_matter(text: str) -> re.Match[str] | None:
    """A leading YAML (``---``) or TOML (``+++``) front-matter block."""
    return _FRONT_MATTER.match(text)


def mask_front_matter(text: str) -> str:
    """Blank a leading front-matter block while keeping every offset in place."""
    match = front_matter(text)
    if match is None:
        return text
    return re.sub(r'[^\n]', ' ', match.group(0)) + text[match.end():]


def front_matter_scalars(block: str, delimiter: str, *, text_only: bool = True) -> list[tuple[str, str | None]] | None:
    """Top-level text fields, retaining YAML duplicates for the caller to reject.

    None means invalid metadata; a field's None value means non-text or block
    content, never a guessed identifier. A reader can also request scalar
    numbers, booleans and dates for declared metadata. Compose YAML nodes without constructing
    objects or expanding aliases. Each format keeps its own quoting rules.
    """
    try:
        if delimiter == '+++':
            fields = tomllib.loads(block)
            result = []
            for key, value in fields.items():
                if not text_only:
                    if isinstance(value, (date, time)):
                        value = value.isoformat()
                    elif isinstance(value, (int, float)):
                        value = str(value).lower()
                single_line = isinstance(value, str) and '\n' not in value and '\r' not in value
                result.append((key, value if single_line else None))
            return result
        node = yaml.compose(block, Loader=yaml.SafeLoader)
        if node is None:
            return []
        if not isinstance(node, MappingNode):
            return None
        tags = {'tag:yaml.org,2002:str'}
        if not text_only:
            tags.update('tag:yaml.org,2002:' + kind for kind in ('int', 'float', 'bool', 'timestamp'))
        return [(key.value, _joined_surrogates(value.value) if isinstance(value, ScalarNode)
                 and value.tag in tags and value.style not in ('|', '>') else None)
                for key, value in node.value if isinstance(key, ScalarNode)]
    except (yaml.YAMLError, ValueError, OverflowError, RecursionError):
        return None


def _joined_surrogates(value: str) -> str | None:
    """A YAML scalar with each escaped surrogate pair, such as ``"\\ud83d\\ude00"``, joined into its character.

    YAML decodes each ``\\u`` escape alone. Half a pair is no character, so such a value is not text.
    """
    try:
        return value.encode('utf-16', 'surrogatepass').decode('utf-16')
    except UnicodeDecodeError:
        return None


def declared_name(text: str) -> str | None:
    """The ``name`` a document declares in its front matter, if any.

    The value must be one unambiguous top-level text field in valid metadata.
    """
    match = front_matter(text)
    if match is None:
        return None
    fields = front_matter_scalars(match.group(2), match.group(1))
    if fields is None:
        return None
    names = [value for key, value in fields if key == 'name']
    if len(names) != 1 or names[0] is None:
        return None
    value = names[0]
    # A name is an identifier: one with control characters names nothing.
    if any(ord(character) < 0x20 or ord(character) == 0x7F or 0xD800 <= ord(character) <= 0xDFFF
           for character in value):
        return None
    return value.strip() or None


__all__ = ['declared_name', 'front_matter', 'front_matter_scalars', 'markdown', 'mask_front_matter', 'table_cell_ranges']
