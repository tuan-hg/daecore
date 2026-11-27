"""JSON syntax with source spans, including repeated names and escape spellings."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from daecore.documents.model import SourceLocation, ValueSubstitution
from daecore.documents.ranges import DocumentText, TextRange
from daecore.input_budget import charge

_SPACE = re.compile(r'[ \t\n\r]*')
_NUMBER = re.compile(r'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?')
_ESCAPE = re.compile(r'\\u[dD][89aAbB][0-9a-fA-F]{2}\\u[dD][c-fC-F][0-9a-fA-F]{2}|\\u[0-9a-fA-F]{4}|\\.')
_SURROGATE = re.compile('[\ud800-\udfff]')
_DECODER = json.JSONDecoder()


@dataclass(frozen=True, slots=True)
class Address:
    pointer: str = ''
    occurrences: tuple[int, ...] = ()
    array_steps: tuple[int, ...] = ()

    def child(self, token: str | int, occurrence: int, account: bool) -> Address:
        depth = len(self.occurrences) + len(self.array_steps)
        if account:
            # A long ancestor name can be repeated by every child of a wide object.
            charge(allocation=256 + 4 * (len(self.pointer) + 2 * len(str(token))) + 8 * depth)
        if isinstance(token, int):
            return Address(f'{self.pointer}/{token}', self.occurrences, (*self.array_steps, depth))
        escaped = token.replace('~', '~0').replace('/', '~1')
        return Address(f'{self.pointer}/{escaped}', (*self.occurrences, occurrence), self.array_steps)

    def locate(self, document, span, ordinal):
        line = document.positions.char_line
        return SourceLocation((line(span.start), line(span.end - 1) + 1), record_ordinal=ordinal,
                              pointer=self.pointer, occurrences=self.occurrences, array_steps=self.array_steps)


@dataclass(slots=True)
class Node:
    kind: str
    span: TextRange
    address: Address
    token: str | int | None
    key: TextRange | None
    children: tuple[Node, ...] = ()
    substitutions: tuple[ValueSubstitution, ...] = ()
    decoded: str | None = None


class _Syntax:
    def __init__(self, text, offset, account):
        self.text = text
        self.offset = offset
        self.account = account
        self.pos = 0

    def span(self, start, end):
        return TextRange('document', self.offset + start, self.offset + end)

    def whitespace(self):
        self.pos = _SPACE.match(self.text, self.pos).end()

    def take(self, char):
        if self.text.startswith(char, self.pos):
            self.pos += len(char)
            return True
        return False

    def string(self):
        start = self.pos
        value, self.pos = _DECODER.raw_decode(self.text, start)
        if _SURROGATE.search(value):
            raise ValueError('unpaired surrogate in JSON string')
        return value

    def children(self, address, object_members):
        closing = '}' if object_members else ']'
        self.whitespace()
        if self.take(closing):
            return
        counts = {}
        index = 0
        while True:
            self.whitespace()
            occurrence, key, token = 0, None, index
            if object_members:
                start = self.pos
                if not self.text.startswith('"', start):
                    raise ValueError('expected object key')
                token = self.string()
                key = self.span(start, self.pos)
                occurrence = counts[token] = counts.get(token, 0) + 1
                self.whitespace()
                if not self.take(':'):
                    raise ValueError('expected colon')
            yield self.node(address.child(token, occurrence, self.account), token, key)
            self.whitespace()
            if self.take(closing):
                return
            if not self.take(','):
                raise ValueError('expected comma')
            index += 1

    def node(self, address, token=None, key=None):
        self.whitespace()
        start = self.pos
        children = changes = ()
        decoded = None
        if self.take('{'):
            kind, children = 'object', tuple(self.children(address, True))
        elif self.take('['):
            kind, children = 'array', tuple(self.children(address, False))
        elif self.text.startswith('"', start):
            kind = 'string'
            decoded = self.string()
            if self.account:
                escapes = self.text.count('\\', start + 1, self.pos - 1)
                if escapes:
                    charge(allocation=escapes * 256, objects=escapes)
            changes = tuple(ValueSubstitution(self.span(m.start(), m.end()), json.loads('"' + m[0] + '"'))
                            for m in _ESCAPE.finditer(self.text, start + 1, self.pos - 1))
        elif self.take('true') or self.take('false'):
            kind = 'boolean'
        elif self.take('null'):
            kind = 'null'
        elif number := _NUMBER.match(self.text, start):
            kind, self.pos = 'number', number.end()
        else:
            raise ValueError('expected JSON value')
        return Node(kind, self.span(start, self.pos), address, token, key, children, changes, decoded)


def parse_syntax(document: DocumentText, start: int, end: int, *, account: bool) -> Node:
    """Read one already depth-admitted value. All returned spans address the complete capture."""
    syntax = _Syntax(document.text[start:end], start, account)
    root = syntax.node(Address())
    syntax.whitespace()
    if syntax.pos != end - start:
        raise ValueError('trailing JSON data')
    return root
