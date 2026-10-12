"""Ownership and content receipts in a generated Agent Skills document."""
from __future__ import annotations

import re

import yaml

from daecore.sentinel.hashing import canonical_text
from daecore.sentinel.header import WholeFileHeader
from daecore.sentinel.marker import parse_marker
from daecore.sentinel.ownership import parse_ownership_line


def read_frontmatter(text: str) -> WholeFileHeader:
    text = canonical_text(text)
    empty = WholeFileHeader(None, None, False, None, text.strip('\n'))
    if not text.startswith('---\n'):
        return empty
    end = text.find('\n---\n', 4)
    if end < 0:
        return empty
    try:
        data = yaml.safe_load(text[4:end])
    except yaml.YAMLError:
        return empty
    metadata = data.get('metadata') if isinstance(data, dict) else None
    if not isinstance(metadata, dict):
        return empty
    ownership = metadata.get('_daecore_owned')
    parsed = (parse_ownership_line(f'# _daecore_owned: {ownership}', comment_prefix='#')
              if isinstance(ownership, str) and '\n' not in ownership and '\r' not in ownership else None)
    marker = metadata.get('daecore_setup_template')
    match = re.search(r'^  daecore_setup_template: [^\n]*\n', text[:end + 1], re.MULTILINE)
    span = match.span() if match is not None else None
    body = text if span is None else text[:span[0]] + text[span[1]:]
    return WholeFileHeader(parsed, parse_marker(marker) if isinstance(marker, str) else None,
                           span is not None, span, body.strip('\n'))
