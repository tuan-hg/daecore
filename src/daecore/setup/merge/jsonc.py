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

    def remove(node, indexes):
        remaining = [i for i in range(len(node.children)) if i not in indexes]
        for i in indexes:
            _key, start, child, comma = node.children[i]
            edits.append((start, child.end if comma is None else comma + 1, ''))
        # If the final removed item supplied the only valid following comma,
        # an earlier retained item may keep its comma: JSONC allows it.
        return remaining

    def append(node, items, remaining=None):
        if not items:
            return
        # Insert before the closing delimiter, after any user comments.
        at = node.end - 1
        line_start = text.rfind('\n', 0, node.start) + 1
        indent = re.match(r'[ \t]*', text[line_start:]).group() + '  '
        remaining = list(range(len(node.children))) if remaining is None else remaining
        last = node.children[remaining[-1]] if remaining else None
        if last is not None and last[3] is None:
            end = last[2].end
            edits.append((end, end, ','))
        added = ',\n'.join(indent + item.replace('\n', '\n' + indent) for item in items)
        edits.append((at, at, '\n' + added + '\n' + indent[:-2]))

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
            remaining = remove(node, indexes)
            append(node, [json.dumps(key) + ': ' + encode(item) for key, item in new.items() if key not in old_keys], remaining)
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
                    edits.append((node.start, node.end, encode(new)))
                    break
            else:
                remaining = remove(node, deleted)
                append(node, added, remaining)
        else:
            edits.append((node.start, node.end, encode(new)))

    visit(root, value)
    for start, end, replacement in sorted(reversed(edits), key=lambda edit: (edit[0], edit[1]), reverse=True):
        text = text[:start] + replacement + text[end:]
    # Independent parse-back catches punctuation errors before publication.
    if not _same_value(loads(text), value):
        raise ValueError('JSONC edit did not preserve the requested document')
    return text
