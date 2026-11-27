"""Compare a reader result with one independently authored fidelity case.

The caller supplies a decoded manifest entry. This module never runs a reader,
opens fixture files, or looks for a fact by searching for its words.
"""
from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping
from hashlib import sha256

from daecore.documents.model import (
    DocumentUnit,
    ReaderAnchor,
    ReaderLink,
    ReaderNote,
    ReaderResult,
    Section,
    SourceLocation,
)
from daecore.documents.ranges import TextRange


def _span(entry):
    return TextRange('document', *entry['range'])


def _contains(outer, inner):
    return outer.start <= inner.start <= inner.end <= outer.end


def _equal(label, actual, expected):
    if actual != expected:
        raise ValueError(f'{label}: expected {expected!r}, got {actual!r}')


def _note(kind, entry):
    location = SourceLocation(lines=tuple(entry['lines']), record_ordinal=entry.get('row'),
                              pointer=entry.get('pointer'), occurrences=tuple(entry.get('occurrences', ())))
    return ReaderNote(kind, entry['reason'], location, entry['extent'], entry['measure'], _span(entry))


def _account(notes, case):
    remaining = Counter(notes)
    for entry in case['notes']:
        remaining.subtract([_note('recovered', entry)])
    omissions = {}
    for entry in case['allowed_omissions']:
        note = _note('omission', entry)
        if remaining[note] > 0:
            remaining[note] -= 1
            omissions[entry['id']] = note.span
        elif entry['required']:
            raise ValueError(f'missing omission {note!r}')
    _equal('unmatched notes (negative counts are missing)', {n: v for n, v in remaining.items() if v}, {})
    return omissions


def _structure(result, case):
    sections = tuple(Section(_span(s), s['title'], s['level'], s['parent'], s['own_end'], s['subtree_end'])
                     for s in case['outline'])
    _equal('outline', result.outline, sections)
    if 'anchors' in case:
        _equal('anchors', result.anchors, tuple(ReaderAnchor(**a) for a in case['anchors']))
    if 'links' in case:
        links = tuple(ReaderLink(_span(link), link['form'], link['kind'], link['target_kind'], link['target'],
                                 link.get('fragment'), link.get('section')) for link in case['links'])
        _equal('written links', result.links, links)
    for region in case.get('absent', ()):
        lo, hi = region['range']
        kinds = region['kinds']
        if 'heading' in kinds and any(s.span.start < hi and lo < s.span.end for s in result.outline):
            raise ValueError(f'heading inside excluded region {region}')
        if 'anchor' in kinds and any(lo <= a.offset < hi for a in result.anchors):
            raise ValueError(f'anchor inside excluded region {region}')
        if 'link' in kinds and any(link.span.start < hi and lo < link.span.end for link in result.links):
            raise ValueError(f'link inside excluded region {region}')


def _value(value, fact, column, unit):
    label = f'value at {fact["range"]}'
    _equal(label + ' spelling', value.spelling, _span(fact))
    _equal(label + ' type', value.kind, fact['type'])
    rendered = value.rendered.text
    if value.kind == 'string':
        decoded = rendered
    else:
        decoded = json.loads(rendered)
        # Python equality alone equates False and 0, and True and 1.
        _equal(label + ' decoded type', type(decoded), type(fact['value']))
    _equal(label + ' decoded value', decoded, fact['value'])
    _equal(label + ' pointer', value.location.pointer, fact.get('pointer'))
    _equal(label + ' occurrences', value.location.occurrences, tuple(fact.get('occurrences', ())))
    if value.location.record_ordinal is not None:
        _equal(label + ' row', value.location.record_ordinal, unit.location.record_ordinal)
    if value.location.lines is not None:
        start, end = value.location.lines
        first, last = unit.location.lines
        source = value.document.text
        first_line = source.count('\n', 0, value.spelling.start)
        last_line = source.count('\n', 0, max(value.spelling.start, value.spelling.end - 1))
        if not first <= start <= first_line <= last_line < end <= last:
            raise ValueError(f'{label} has unrelated source lines {value.location.lines}')
    if 'column' in fact:
        _equal(label + ' column', column, fact['column'])
    if 'key' in fact:
        key = TextRange('document', *fact['key']) if fact['key'] is not None else None
        _equal(label + ' key spelling', value.key, key)


def _unit(result, unit: DocumentUnit, entry, facts):
    label = f'{entry["kind"]} at {entry["range"]}'
    _equal(label + ' kind', unit.kind, entry['kind'])
    _equal(label + ' generated role', unit.generated_role, None)
    if not _contains(_span(entry), unit.span):
        raise ValueError(f'{label} has unrelated source range {unit.span}')
    _equal(label + ' lines', unit.location.lines, tuple(entry['lines']))
    _equal(label + ' row', unit.location.record_ordinal, entry.get('row'))
    owner = next((i for i, s in enumerate(result.outline) if s.span.start <= unit.span.start < s.own_end), None)
    _equal(label + ' section', owner, entry['section'])
    if unit.kind == 'heading':
        _equal(label + ' level', unit.level, result.outline[owner].level)
    for fact in facts:
        span = _span(fact)
        if not _contains(unit.span, span):
            raise ValueError(f'{label} does not cover {fact["spelling"]!r} at {span}')
        _equal(f'spelling at {span}', result.document.text[span.start:span.end], fact['spelling'])
        if fact['type'] == 'text':
            _equal(f'literal at {span}', fact['spelling'], fact['value'])

    cells = [(c.span, c.row, c.column, c.row_span, c.column_span) for c in unit.cells]
    _equal(label + ' cells', cells, [(_span(f), *f['cell']) for f in facts if 'cell' in f])
    values = [f for f in facts if f['type'] != 'text']
    _equal(label + ' value count', len(unit.values), len(values))
    for column, (value, fact) in enumerate(zip(unit.values, values, strict=True)):
        _value(value, fact, column, unit)


def check_completeness(result: ReaderResult, case: Mapping) -> None:
    """Raise ValueError naming the case and first discrepancy, or return on complete coverage.

    Unit ranges in the case bound admissible syntax around its facts. Each
    occurrence needs its own authored unit, cell or typed value at that spot.
    Only a matching, explicitly permitted, located note can excuse an omission.
    """
    try:
        source = result.document
        _equal('captured input SHA-256', source.input_digest.hex(), case['input_sha256'])
        _equal('normalized text SHA-256', sha256(source.text.encode()).hexdigest(), case['text_sha256'])
        _equal('storage', result.storage_kind, case['storage'])
        _equal('outcome', (result.disposition, result.reason), (case['disposition'], case['reason']))
        for field, expected in case.get('metadata', {}).items():
            _equal(field, getattr(result, field), expected)
        if 'decode' in case:
            _equal('decode', dict(encoding=source.encoding, replaced_count=source.replaced_count,
                                  first_replacements=list(source.first_replacements)), case['decode'])
        if 'retained_units' in case:
            _equal('retained units', list(result.retained_units), case['retained_units'])
        _structure(result, case)
        omissions = _account(result.notes, case)
        actual = iter(result.units)
        for entry in case['units']:
            facts = []
            for fact in entry['facts']:
                scope = omissions.get(fact.get('allow'))
                if scope is None or not _contains(scope, _span(fact)):
                    facts.append(fact)
            if facts:
                unit = next(actual, None)
                if unit is None:
                    raise ValueError(f'missing {entry["kind"]} at {entry["range"]}')
                _unit(result, unit, entry, facts)
        extra = next(actual, None)
        if extra is not None:
            raise ValueError(f'unexpected {extra.kind} at {extra.span}')
    except ValueError as error:
        raise ValueError(f'{case["id"]}: {error}') from error
