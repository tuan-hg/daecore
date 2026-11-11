"""Edit a YAML mapping without reformatting what the user wrote.

A parser that keeps comments still writes a whole document back its own way:
whitespace-only lines, explicit nulls and indentation all come out changed. So
the parser here only reads values and positions, and a change is written as
whole lines placed into the original text. Every byte outside those lines is
kept, and a change that cannot be placed that way is refused, never
approximated.

The changes placed are the ones a keyed patch makes: adding, replacing or
removing a top-level key, or one entry of a top-level block mapping.
"""
from __future__ import annotations

import copy
import io
import json
import math
import re

_BOM = '﻿'
_ROW_RE = re.compile(r'[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+')
_REFUSAL = 'setup cannot change this YAML without reformatting it'


def _parser():
    from ruamel.yaml import YAML

    yaml = YAML(typ='rt')
    yaml.preserve_quotes = True
    yaml.allow_unicode = True
    yaml.default_flow_style = False
    yaml.width = 2 ** 31 - 1  # Never fold a long value onto a second line.
    yaml.indent(mapping=2, sequence=4, offset=2)
    return yaml


def _read(text: str):
    from ruamel.yaml.comments import CommentedMap
    from ruamel.yaml.error import YAMLError

    try:
        root = _parser().load(text.removeprefix(_BOM))
    except YAMLError as exc:
        problem = getattr(exc, 'problem', None) or str(exc).strip().splitlines()[0]
        mark = getattr(exc, 'problem_mark', None)
        raise ValueError(problem if mark is None else f'{problem} (line {mark.line + 1})') from exc
    return CommentedMap() if root is None else root


def _name(key: object) -> str:
    return str(key)


def _plain(node: object) -> object:
    """A value tree of JSON types; what YAML alone can say reads as text."""
    if isinstance(node, dict):
        out: dict[str, object] = {}
        for key, value in node.items():
            if _name(key) in out:
                raise ValueError(f'two keys read as {_name(key)!r}')
            out[_name(key)] = _plain(value)
        return out
    if isinstance(node, (list, tuple)):
        return [_plain(item) for item in node]
    if isinstance(node, (set, frozenset)):
        return sorted(_name(item) for item in node)
    if node is None or isinstance(node, bool):
        return node
    if isinstance(node, int):
        return int(node)
    if isinstance(node, float):
        return float(node) if math.isfinite(node) else str(node)
    return str(node)


def loads(text: str) -> object:
    try:
        return _plain(_read(text))
    except RecursionError as exc:
        raise ValueError('the document refers to itself') from exc


def _same(left: object, right: object) -> bool:
    # Container equality merges booleans and numbers (True == 1).
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _node(value: object):
    from ruamel.yaml.comments import CommentedMap, CommentedSeq
    from ruamel.yaml.scalarstring import DoubleQuotedScalarString

    if isinstance(value, dict):
        node = CommentedMap()
        for key, item in value.items():
            node[key] = _node(item)
        return node
    if isinstance(value, list):
        return CommentedSeq(_node(item) for item in value)
    # A quoted string is text to every reader; a bare `off` or `1e3` is not.
    return DoubleQuotedScalarString(value) if isinstance(value, str) else value


def _render(name: str, value: object, column: int) -> list[str]:
    buffer = io.StringIO()
    _parser().dump(_node({name: value}), buffer)
    return [' ' * column + line if line else line for line in buffer.getvalue().splitlines()]


class _Rows:
    """The text as physical lines, each keeping its own line break."""

    def __init__(self, text: str):
        self.bom = text.startswith(_BOM)
        body = text.removeprefix(_BOM)
        self.rows = _ROW_RE.findall(body)
        self.newline = '\r\n' if '\r\n' in body else '\n'
        self.ends_broken = not self.rows or self.rows[-1].endswith(('\n', '\r'))

    def block_stop(self, start: int, column: int) -> int:
        """The row after the last one holding the entry whose key starts row `start`.

        Blank and comment rows after the entry's last content stay outside it,
        so they are never moved or removed with it.
        """
        stop = start + 1
        for index in range(start + 1, len(self.rows)):
            row = self.rows[index].rstrip('\r\n')
            content = row.lstrip(' ')
            if not content.strip() or content.startswith('#'):
                continue
            indent = len(row) - len(content)
            # A sequence may sit at its key's own column; a sibling key cannot start with a dash.
            if indent > column or indent == column and (content == '-' or content.startswith('- ')):
                stop = index + 1
                continue
            break
        return stop

    def holds_comment(self, start: int, stop: int) -> bool:
        """Whether rendering rows `start` to `stop` anew would drop a comment."""
        return '#' in self.rows[start] or any(
            row.lstrip(' ').startswith('#') for row in self.rows[start + 1:stop])

    def place(self, edits: list[tuple[int, int, list[str]]]) -> str:
        rows = list(self.rows)
        ordered = sorted(enumerate(edits), key=lambda item: (item[1][0], item[1][1], item[0]), reverse=True)
        for _order, (start, stop, lines) in ordered:
            rows[start:stop] = [line + self.newline for line in lines]
        # The text ends with a line break exactly when it did before, so adding
        # an entry and removing it again returns the same bytes.
        for index, row in enumerate(rows[:-1]):
            if not row.endswith(('\n', '\r')):
                rows[index] = row + self.newline
        if rows:
            last = rows[-1].rstrip('\r\n')
            if not self.ends_broken:
                rows[-1] = last
            elif last == rows[-1]:
                rows[-1] = last + self.newline
        return (_BOM if self.bom else '') + ''.join(rows)


def _key_position(node, name: str) -> tuple[int, int]:
    for key in node:
        if _name(key) == name:
            try:
                line, column = node.lc.key(key)
            except (KeyError, TypeError, AttributeError) as exc:
                raise ValueError(_REFUSAL) from exc
            return line, column
    raise ValueError(_REFUSAL)


def _is_block_mapping(node: object) -> bool:
    from ruamel.yaml.comments import CommentedMap

    return isinstance(node, CommentedMap) and bool(node) and not node.fa.flow_style()


def _entry_edits(rows: _Rows, node, old: dict, new: dict, column: int, stop: int):
    """Edits that turn one block mapping's entries from `old` into `new`."""
    edits = []
    for name, value in old.items():
        if name in new and _same(value, new[name]):
            continue
        start, at = _key_position(node, name)
        if at != column:
            raise ValueError(_REFUSAL)
        lines = _render(name, new[name], column) if name in new else []
        edits.append((start, rows.block_stop(start, column), lines))
    added = [line for name, value in new.items() if name not in old for line in _render(name, value, column)]
    if added:
        edits.append((stop, stop, added))
    return edits


def rewrite(text: str, value: dict) -> str:
    """`text` changed to hold `value`, touching only the lines of changed entries."""
    try:
        return _rewrite(text, value)
    except RecursionError as exc:
        raise ValueError(_REFUSAL) from exc


def _rewrite(text: str, value: dict) -> str:
    root = _read(text)
    old = _plain(root)
    if not isinstance(old, dict) or root and not _is_block_mapping(root):
        raise ValueError(_REFUSAL)
    if _same(old, value):
        return text
    rows = _Rows(text)
    edits: list[tuple[int, int, list[str]]] = []
    for name, before in old.items():
        if name in value and _same(before, value[name]):
            continue
        start, column = _key_position(root, name)
        if column != 0:
            raise ValueError(_REFUSAL)
        stop = rows.block_stop(start, 0)
        after = value.get(name)
        if name not in value:
            edits.append((start, stop, []))
        elif isinstance(after, dict) and after and _is_block_mapping(root[_actual_key(root, name)]):
            node = root[_actual_key(root, name)]
            child_column = _key_position(node, next(iter(before)))[1]
            if child_column <= 0:
                raise ValueError(_REFUSAL)
            edits.extend(_entry_edits(rows, node, before, after, child_column, stop))
        elif _survives(before, after) or rows.holds_comment(start, stop):
            raise ValueError(_REFUSAL)
        else:
            edits.append((start, stop, _render(name, after, 0)))
    appended = [line for name, item in value.items() if name not in old for line in _render(name, item, 0)]
    if appended:
        edits.append((len(rows.rows), len(rows.rows), appended))
    result = rows.place(edits)
    _verify(text, result, old, value)
    return result


def _survives(before: object, after: object) -> bool:
    """Whether rendering a key anew would respell text of `before` that `after` keeps."""
    if isinstance(before, dict) and isinstance(after, dict):
        return any(name in after for name in before)
    return isinstance(before, list) and isinstance(after, list) and bool(before) and bool(after)


def _actual_key(node, name: str):
    return next(key for key in node if _name(key) == name)


def _patched(target: object, old: object, new: object) -> object:
    """`target` after the change from `old` to `new`, as another reader's value tree."""
    if not (isinstance(target, dict) and isinstance(old, dict) and isinstance(new, dict)):
        return copy.deepcopy(new)
    out = dict(target)
    for name, before in old.items():
        if name not in new:
            out.pop(name, None)
        elif not _same(before, new[name]):
            out[name] = _patched(target.get(name), before, new[name])
    for name, after in new.items():
        if name not in old:
            out[name] = copy.deepcopy(after)
    return out


def _identical(left: object, right: object) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_identical(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(map(_identical, left, right))
    return left == right or left != left and right != right


def _verify(text: str, result: str, old: dict, value: dict) -> None:
    """Refuse a result that two independent readers do not both read as `value`.

    The second reader follows YAML 1.1, as the hosts that read these files do,
    so it reads its own tree of the original and must find exactly the
    intended change in it.
    """
    import yaml

    try:
        written = loads(result)
        before = yaml.safe_load(text.removeprefix(_BOM))
        after = yaml.safe_load(result.removeprefix(_BOM))
    except (ValueError, RecursionError, yaml.YAMLError) as exc:
        raise ValueError(_REFUSAL) from exc
    expected = _patched({} if before is None else before, old, value)
    if not _same(written, value) or not _identical({} if after is None else after, expected):
        raise ValueError(_REFUSAL)


__all__ = ['loads', 'rewrite']
