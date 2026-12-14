"""Edit JSON with comments without reformatting unrelated user content."""
from __future__ import annotations

import difflib
import json
import math
import re
from dataclasses import dataclass, field


@dataclass
class _Node:
    value: object
    start: int
    end: int
    children: list[tuple[object, int, _Node, int | None]] = field(default_factory=list)


class _Reader:
    def __init__(self, text: str):
        self.text = text
        self.pos = int(text.startswith('\ufeff'))
        self.had_comments = False

    def error(self, message):
        raise json.JSONDecodeError(message, self.text, self.pos)

    def space(self):
        while self.pos < len(self.text):
            if self.text[self.pos].isspace():
                self.pos += 1
            elif self.text.startswith('//', self.pos):
                self.had_comments = True
                end = self.text.find('\n', self.pos)
                self.pos = len(self.text) if end < 0 else end
            elif self.text.startswith('/*', self.pos):
                self.had_comments = True
                end = self.text.find('*/', self.pos + 2)
                if end < 0:
                    self.error('Unterminated comment')
                self.pos = end + 2
            else:
                break

    def read(self):
        self.space()
        start = self.pos
        if self.pos >= len(self.text):
            self.error('Expected a JSON value')
        opening = self.text[self.pos]
        if opening not in '{[':
            value, self.pos = json.JSONDecoder().raw_decode(self.text, self.pos)
            if isinstance(value, float) and not math.isfinite(value):
                self.error('Expected a finite JSON number')
            return _Node(value, start, self.pos)
        is_object = opening == '{'
        closing = '}' if is_object else ']'
        result = {} if is_object else []
        children = []
        self.pos += 1
        self.space()
        while self.pos < len(self.text) and self.text[self.pos] != closing:
            item_start = self.pos
            key = len(children)
            if is_object:
                if self.text[self.pos] != '"':
                    self.error('Expected a quoted object key')
                key, self.pos = json.JSONDecoder().raw_decode(self.text, self.pos)
                if key in result:
                    self.error('Duplicate object key')
                self.space()
                if self.pos >= len(self.text) or self.text[self.pos] != ':':
                    self.error('Expected a colon')
                self.pos += 1
            child = self.read()
            if is_object:
                result[key] = child.value
            else:
                result.append(child.value)
            self.space()
            comma = self.pos if self.pos < len(self.text) and self.text[self.pos] == ',' else None
            children.append((key, item_start, child, comma))
            if comma is None:
                break
            self.pos += 1
            self.space()
        if self.pos >= len(self.text) or self.text[self.pos] != closing:
            self.error(f'Expected {closing}')
        self.pos += 1
        return _Node(result, start, self.pos, children)


def _parse(text: str) -> _Node:
    reader = _Reader(text)
    node = reader.read()
    reader.space()
    if reader.pos != len(text):
        reader.error('Unexpected text after JSON')
    return node


def loads(text: str):
    return _parse(text).value


def has_comments(text: str) -> bool:
    reader = _Reader(text)
    reader.read()
    reader.space()
    return reader.had_comments


def _same_value(left: object, right: object) -> bool:
    # Python container equality merges booleans and numbers (True == 1).
    # Compare JSON values so schema-sensitive edits retain their actual types.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def rewrite(text: str, value: object) -> str:
    """Replace changed values only; retain comments and untouched spelling."""
    root = _parse(text)
    edits: list[tuple[int, int, str]] = []

    def encode(item):
        return json.dumps(item, ensure_ascii=False, indent=2, allow_nan=False)

    def line_indent(start):
        line_start = text.rfind('\n', 0, start) + 1
        return re.match(r'[ \t]*', text[line_start:start]).group()

    def own_lines_start(start, end):
        """The line break before an item alone on its lines, else ``start``.

        Text sharing those lines keeps the break, so removal cannot join a
        comment to whatever follows it.
        """
        before = text[:start].rstrip(' \t')
        if before.endswith('\n') and text[end:].lstrip(' \t').startswith(('\n', '\r\n')):
            return len(before) - (2 if before.endswith('\r\n') else 1)
        return start

    def splice(node, removed, items):
        """Drop children and append items; each undoes the other in a multi-line document."""
        children = node.children
        kept = [i for i in range(len(children)) if i not in removed]
        for i in removed:
            _key, start, child, comma = children[i]
            end = child.end if comma is None else comma + 1
            edits.append((own_lines_start(start, end), end, ''))
        last = children[kept[-1]] if kept else None
        if not items:
            # The final item needed no comma after it, so the one before the
            # removed tail is left separating nothing.
            if last is not None and kept[-1] != len(children) - 1 and children[-1][3] is None:
                edits.append((last[3], last[3] + 1, ''))
            return
        # Insert after the last content: user comments stay above the new
        # items, and an existing line break still leads to the delimiter.
        at = len(text[:node.end - 1].rstrip())
        indent = line_indent(node.start) + '  '
        if last is not None and last[3] is None:
            end = last[2].end
            edits.append((end, end, ','))
        added = ',\n'.join(indent + item.replace('\n', '\n' + indent) for item in items)
        closing = '' if '\n' in text[at:node.end - 1] else '\n' + indent[:-2]
        edits.append((at, at, '\n' + added + closing))

    def visit(node, new):
        if _same_value(node.value, new):
            return
        if isinstance(node.value, dict) and isinstance(new, dict):
            indexes = set()
            old_keys = set(node.value)
            for i, (key, _start, child, _comma) in enumerate(node.children):
                if key not in new:
                    indexes.add(i)
                else:
                    visit(child, new[key])
            splice(node, indexes, [json.dumps(key) + ': ' + encode(item) for key, item in new.items() if key not in old_keys])
        elif isinstance(node.value, list) and isinstance(new, list):
            # Instruction lists are appended or pruned; retain the original
            # spelling and comments of every surviving value in order.
            old_tokens = [json.dumps(item, sort_keys=True) for item in node.value]
            new_tokens = [json.dumps(item, sort_keys=True) for item in new]
            matcher = difflib.SequenceMatcher(a=old_tokens, b=new_tokens, autojunk=False)
            deleted, added = set(), []
            for op, a, b, c, d in matcher.get_opcodes():
                if op == 'equal':
                    continue
                if op == 'insert' and a == len(node.children):
                    added.extend(encode(item) for item in new[c:d])
                elif op == 'delete':
                    deleted.update(range(a, b))
                elif op == 'replace' and b - a == d - c:
                    for index, item in zip(range(a, b), new[c:d], strict=True):
                        visit(node.children[index][2], item)
                else:
                    # A changed owned array is replaced as one value. Arrays
                    # shared with the user only use append/delete operations.
                    edits[:] = [edit for edit in edits if not node.start <= edit[0] < node.end]
                    replacement = encode(new).replace('\n', '\n' + line_indent(node.start))
                    edits.append((node.start, node.end, replacement))
                    break
            else:
                splice(node, deleted, added)
        else:
            edits.append((node.start, node.end, encode(new)))

    visit(root, value)
    for start, end, replacement in sorted(reversed(edits), key=lambda edit: (edit[0], edit[1]), reverse=True):
        text = text[:start] + replacement + text[end:]
    # Independent parse-back catches punctuation errors before publication.
    if not _same_value(loads(text), value):
        raise ValueError('JSONC edit did not preserve the requested document')
    return text
