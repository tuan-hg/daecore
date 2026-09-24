"""The one Markdown parse every document rule reads.

A CommonMark parser with GitHub's table extension and raw HTML recognised. Link
destinations are kept as written (only escapes and entities decoded), and the
inline rules that consume a link, image, autolink, code span or inline HTML
record where their construct lies in the inline source, so outlines and written
links come from a single parse with exact positions.
"""

from __future__ import annotations

import re
from functools import cache

from markdown_it import MarkdownIt
from markdown_it.rules_inline import autolink, backtick, html_inline, image, link

_FRONT_MATTER = re.compile(r'\A(---|\+\+\+)[ \t]*\n(.*?)\n\1[ \t]*(?:\n|\Z)', re.DOTALL)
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


@cache
def markdown() -> MarkdownIt:
    """The shared parser; construct spans land in ``token.meta['span']``."""
    parser = MarkdownIt('commonmark', {'html': True}).enable('table')
    parser.normalizeLink = lambda url: url
    parser.validateLink = lambda url: _NOT_A_DESTINATION.match(url.strip()) is None
    for name, rule, primary in _TRACKED:
        parser.inline.ruler.at(name, _tracked(rule, primary))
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


__all__ = ['front_matter', 'markdown', 'mask_front_matter']
