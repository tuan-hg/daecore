"""Conservative publication declarations in a document's opening metadata.

This reads original source text, never reconstructed search passages. Only a
leading front-matter field or an opening metadata block can declare a document
historical. Examples, later sections, titles and prose cannot. Unclear,
conflicting, malformed or overlong metadata leaves the document searchable.
Path and operator-configuration rules are applied separately by the projector.
"""
from __future__ import annotations

import re
import tomllib

import yaml
from yaml.nodes import MappingNode, ScalarNode

from daecore.documents._markdown import front_matter
from daecore.documents._markdown import markdown as parse_markdown

HEADER_CHARACTERS = 8192
HEADER_LINES = 80
_HISTORICAL = frozenset({'archived', 'sealed', 'superseded', 'retired', 'withdrawn', 'deprecated'})
_HEADER_FIELDS = frozenset({'status', 'title', 'date', 'created', 'updated', 'owner', 'author', 'authors', 'version'})
_FIELD = re.compile(r'(?P<key>[A-Za-z][A-Za-z _-]*?)[ \t]*:[ \t]*(?P<value>.*)\Z')
_PROMOTED = re.compile(r'promoted[ \t]*;[ \t]*sealed as history[.!]?\Z', re.IGNORECASE)


def _front_status(block: str, delimiter: str) -> list[str | None] | None:
    """Top-level status scalars; None means the metadata could not be read."""
    try:
        if delimiter == '+++':
            fields = tomllib.loads(block)
            return [value if isinstance(value, str) and '\n' not in value and '\r' not in value else None
                    for key, value in fields.items() if key.casefold() == 'status']
        node = yaml.compose(block, Loader=yaml.SafeLoader)
        if node is None:
            return []
        if not isinstance(node, MappingNode):
            return None
        return [value.value if isinstance(value, ScalarNode) and value.tag == 'tag:yaml.org,2002:str'
                and value.style not in ('|', '>') else None
                for key, value in node.value
                if isinstance(key, ScalarNode) and key.value.casefold() == 'status']
    except (yaml.YAMLError, tomllib.TOMLDecodeError, RecursionError):
        return None


def _fields(inline) -> list[tuple[str, str | None]] | None:
    """Read known header fields, stopping at examples or ordinary paragraphs."""
    lines: list[list[str]] = [[]]
    protected = [False]
    in_link = False
    for child in inline.children or ():
        if child.type in ('text', 'code_inline'):
            lines[-1].append(child.content)
            protected[-1] |= in_link or child.type == 'code_inline'
        elif child.type in ('softbreak', 'hardbreak'):
            lines.append([])
            protected.append(False)
        elif child.type == 'link_open':
            in_link = True
        elif child.type == 'link_close':
            in_link = False
        elif child.type not in ('strong_open', 'strong_close', 'em_open', 'em_close'):
            return None
    result = []
    for parts, is_protected in zip(lines, protected, strict=True):
        match = _FIELD.fullmatch(''.join(parts).strip())
        if match is None or match['key'].casefold() not in _HEADER_FIELDS:
            return None
        key = match['key'].casefold()
        # Links in Owner/Author are ordinary metadata. A status supplied by a
        # link or a code example is not the document's own declaration.
        result.append((key, None if key == 'status' and is_protected else match['value'].strip()))
    return result or None


def document_is_sealed(text: str, *, markdown: bool, complete_input: bool = True) -> bool:
    """Whether bounded opening metadata unambiguously declares sealed history.

    Markdown permits one leading H1 and a plain or single-level blockquoted
    metadata block, including emphasis. Other text formats require metadata
    before prose. Records and logs do not call this reader.
    """
    # Slice before normalization or splitting: work never grows with the body.
    bounded = text[:HEADER_CHARACTERS + 1].replace('\r\n', '\n').replace('\r', '\n').lstrip('\ufeff')
    lines = bounded.splitlines(keepends=True)
    complete = complete_input and len(text) <= HEADER_CHARACTERS and len(lines) <= HEADER_LINES
    head = ''.join(lines[:HEADER_LINES])[:HEADER_CHARACTERS]
    if not complete:
        # Never treat a cut status line as a complete declaration.
        head = head[:head.rfind('\n') + 1]
    statuses: list[str | None] = []
    if head.startswith(('---\n', '+++\n')):
        front = front_matter(head)
        if front is None:
            return False
        declared = _front_status(front.group(2), front.group(1))
        if declared is None or len(declared) > 1:
            return False
        statuses.extend(declared)
        head = head[front.end():]

    ended = complete
    if markdown:
        tokens = parse_markdown().parse(head)
        title_seen = False
        metadata_seen = False
        in_title = False
        quote = 0
        for token in tokens:
            if in_title:
                if token.type == 'heading_close':
                    in_title = False
                continue
            if token.type == 'heading_open' and token.tag == 'h1' and not title_seen and not metadata_seen and token.level == 0:
                title_seen = True
                in_title = True
                continue
            if token.type == 'blockquote_open' and quote == 0:
                quote = 1
                continue
            if token.type == 'blockquote_close' and quote == 1:
                quote = 0
                continue
            if token.type in ('paragraph_open', 'paragraph_close'):
                continue
            if token.type == 'inline':
                fields = _fields(token)
                if fields is None:
                    ended = True
                    break
                statuses.extend(value for key, value in fields if key == 'status')
                metadata_seen = True
                continue
            ended = True
            break
    else:
        for line in head.splitlines():
            if not line.strip():
                continue
            match = _FIELD.fullmatch(line.strip())
            if match is None or match['key'].casefold() not in _HEADER_FIELDS:
                ended = True
                break
            if match['key'].casefold() == 'status':
                statuses.append(match['value'].strip())
    if not ended or not statuses or any(value is None for value in statuses):
        return False
    values = {value.strip().casefold() for value in statuses if value is not None}
    return len(values) == 1 and all(value in _HISTORICAL or _PROMOTED.fullmatch(value) for value in values)


__all__ = ['document_is_sealed']
