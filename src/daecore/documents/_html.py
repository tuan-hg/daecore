"""Complete HTML tags and raw-text boundaries within one Markdown fragment.

Inline code and other Markdown constructs are masked before parsing. One feed
retains script/style context across inline tags without repeatedly rescanning
an unfinished fragment. Only complete markup supplies tags; no EOF recovery is
forced. Outlines and links reuse the result on their shared Markdown token.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from html.parser import HTMLParser


@dataclass(frozen=True, slots=True)
class HtmlTag:
    name: str
    attributes: tuple[tuple[str, str | None], ...]
    start: int
    end: int
    after: int | None = None


@dataclass(frozen=True, slots=True)
class HtmlFragment:
    tags: tuple[HtmlTag, ...]
    raw_text: tuple[tuple[int, int], ...]


class _Collector(HTMLParser):
    def __init__(self, text: str) -> None:
        super().__init__(convert_charrefs=True)
        self.text = text
        self.starts = [0, *(index + 1 for index, char in enumerate(text) if char == '\n')]
        self.tags: list[HtmlTag] = []
        self.raw_text: list[tuple[int, int]] = []
        self._anchor: int | None = None
        self._raw_start: int | None = None

    def _offset(self) -> int:
        line, column = self.getpos()
        return self.starts[line - 1] + column

    def handle_starttag(self, tag, attrs) -> None:
        start = self._offset()
        end = start + len(self.get_starttag_text())
        if tag == 'a':
            self._anchor = len(self.tags)
        if tag in ('script', 'style'):
            self._raw_start = end
        self.tags.append(HtmlTag(tag, tuple(attrs), start, end))

    def handle_startendtag(self, tag, attrs) -> None:
        self.handle_starttag(tag, attrs)
        self.tags[-1] = replace(self.tags[-1], after=self.tags[-1].end)
        if tag == 'a':
            self._anchor = None
        if tag in ('script', 'style'):
            self._raw_start = None

    def handle_endtag(self, tag) -> None:
        offset = self._offset()
        if tag == 'a' and self._anchor is not None:
            self.tags[self._anchor] = replace(
                self.tags[self._anchor], after=self.text.index('>', offset) + 1,
            )
            self._anchor = None
        if tag in ('script', 'style') and self._raw_start is not None:
            self.raw_text.append((self._raw_start, offset))
            self._raw_start = None

    def parse(self) -> HtmlFragment:
        self.feed(self.text)
        if self._raw_start is not None:
            self.raw_text.append((self._raw_start, len(self.text)))
        return HtmlFragment(tuple(self.tags), tuple(self.raw_text))


def html_fragment(token) -> HtmlFragment:
    """Read only the HTML syntax the Markdown parser identified in this token."""
    if 'html_fragment' in token.meta:
        return token.meta['html_fragment']
    content = token.content
    if token.type == 'inline':
        spans = [child.meta['span'] for child in token.children or ()
                 if child.type == 'html_inline' and 'span' in child.meta]
        if spans:
            pieces, cursor = [], 0
            for start, end in spans:
                pieces.extend((re.sub(r'[^\n]', ' ', content[cursor:start]), content[start:end]))
                cursor = end
            pieces.append(re.sub(r'[^\n]', ' ', content[cursor:]))
            content = ''.join(pieces)
        else:
            content = ''
    fragment = _Collector(content).parse() if content else HtmlFragment((), ())
    token.meta['html_fragment'] = fragment
    return fragment
