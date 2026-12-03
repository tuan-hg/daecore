"""Content measurements taken from the same decoded revision as the document's passages."""
from __future__ import annotations

import hashlib
import math
import re
import struct
import unicodedata
from collections import Counter
from dataclasses import dataclass
from statistics import median

from daecore.documents.model import ReaderResult

_WORDS = re.compile(r'\b\w\w+\b')
_KEY_VALUE = re.compile(r'^\s*[\w.-]+\s*[:=]\s*\S+')
_TIMESTAMP = re.compile(r'\b\d{4}-\d{2}-\d{2}[T ]')
_ASSIGNMENT = re.compile(r'(?<!\w)[A-Za-z_][\w.-]*=')
_NUMBER = re.compile(r'(?<!\w)[+-]?(?:\d+(?:\.\d+)?|0x[0-9a-fA-F]+)(?!\w)')
_UNSPACED = re.compile(r'[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff'
                       r'\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff\U00020000-\U000323af]')
_OPAQUE = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]|'
                     r'(?<!\w)[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}(?!\w)|'
                     r'\b0[xX][\da-fA-F]{6,}\b|'
                     # The exponent of a decimal measurement can also look like a long hex or base64 token.
                     r'(?<![A-Za-z0-9])(?!\+?\d+[eE][+-]?\d+\b)(?:\b(?=[\da-fA-F]*[a-fA-F])[\da-fA-F]{16,}\b|'
                     r'(?<![A-Za-z0-9+/])(?=[A-Za-z0-9+/]*[A-Za-z])(?=[A-Za-z0-9+/]*[\d+/])'
                     r'[A-Za-z0-9+/]{32,}={0,2}(?![A-Za-z0-9+/]))')
_TEMPLATE_FIELD = re.compile(r'\b\w*\d\w*\b')
_TABLE_RULER = re.compile(r'=+(?:[ \t]+=+)+')
_TABLE_FENCE = re.compile(r'[|,:!]={3,}')

# Percentages are inclusive and compared as integers. Non-empty table rows
# contribute to the denominator but can never count as unreadable lines.
_MIN_LINES = 5
_LINE_PERCENT = 95
_CHAR_PERCENT = 60
# A line that also holds this many words outside its unreadable tokens is readable,
# such as a full digest with its note (operator, 2026-12-03).
_READABLE_WORDS = 3
UNREADABLE_RULE = hashlib.sha256(
    '\n'.join((_OPAQUE.pattern, _TABLE_RULER.pattern, _TABLE_FENCE.pattern,
               str(_MIN_LINES), str(_LINE_PERCENT), str(_CHAR_PERCENT), str(_READABLE_WORDS))).encode()
).hexdigest()


def unit_fingerprint(text: str) -> bytes:
    return hashlib.sha256(' '.join(text.split()).encode('utf-8')).digest()


def _word_count(line):
    """Count words for the file, and apply the existing sentence test to runs and unspaced letters."""
    # Keep combining marks with their word (including vowel signs in Indic scripts).
    # Counts, identifiers made entirely of digits, and punctuation are not words.
    words = runs = unspaced = 0
    in_run = in_spaced_word = False
    for char in line:
        if char.isalpha():
            runs += not in_run
            in_run = True
            if not char.isascii() and _UNSPACED.fullmatch(char):
                words += 1
                unspaced += 1
                in_spaced_word = False
            else:
                words += not in_spaced_word
                in_spaced_word = True
        elif not char.isdecimal() and not unicodedata.category(char).startswith('M'):
            in_run = in_spaced_word = False
    return words, runs >= 5 or unspaced >= 8


def _ruled_table_lines(lines):
    """Markup tables whose reader gives paragraph units: delimited cells and aligned simple-table columns."""
    fence = ruler = None
    opened = border = 0
    gaps = ()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if fence is not None:
            if stripped == fence:
                yield from range(opened, index + 1)
                fence = None
        elif _TABLE_FENCE.fullmatch(stripped):
            fence, opened = stripped, index
        if _TABLE_RULER.fullmatch(stripped):
            layout = line.expandtabs().rstrip()
            if layout == ruler:
                yield from range(border, index + 1)
            ruler, border = layout, index
            gaps = tuple(m.span() for m in re.finditer(r'(?<==) +(?==)', layout))
        elif ruler is not None:
            row = line.expandtabs()
            for start, end in gaps:
                if start >= len(row):
                    break
                if row[start:end].strip():
                    ruler = None
                    break


def text_features(text: str, *, table_lines=(), tabular=False) -> dict:
    """Keep the file-wide measurements and the counts behind the review and unreadability rules."""
    lines = text.splitlines()
    nonempty = [line for line in lines if line.strip()]
    lengths = [len(line) for line in nonempty] or [0]
    mean = math.fsum(lengths) / len(lengths)
    chars = max(1, len(text))
    n = max(1, len(nonempty))
    alpha = sum(c.isalpha() for c in text)
    digits = sum(c.isdigit() for c in text)
    whitespace = sum(c.isspace() for c in text)
    words = _WORDS.findall(text)
    shapes = Counter()
    repeated = Counter()
    templates = set()
    protected = set(table_lines)
    if not tabular:
        protected.update(_ruled_table_lines(lines))
    pattern_lines = sentences = opaque_chars = unreadable = word_count = 0
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        repeated[stripped.lower()] += 1
        shapes['heading'] += stripped.startswith(('#', '=', '*'))
        shapes['list'] += stripped.startswith(('- ', '* ', '+ '))
        shapes['fence'] += stripped.startswith(('\x60\x60\x60', '~~~'))
        shapes['pipe'] += '|' in line
        shapes['key_value'] += bool(_KEY_VALUE.match(line))
        shapes['record'] += stripped.startswith(('{', '[')) and stripped.endswith(('}', ']'))
        shapes['csv'] += line.count(',') >= 2
        shapes['timestamp'] += bool(_TIMESTAMP.search(line))
        shapes['long'] += len(line) > 160
        shapes['multi_assignment'] += len(_ASSIGNMENT.findall(line)) >= 3
        shapes['numeric_table'] += '|' in line and len(_NUMBER.findall(line)) >= 3
        readable = _OPAQUE.sub(' ', stripped)
        line_words, sentence_like = _word_count(readable)
        word_count += line_words
        if tabular or index in protected or stripped.startswith('|'):
            continue
        pattern_lines += 1
        marked = sum(m.end() - m.start() for m in _OPAQUE.finditer(stripped))
        opaque_chars += marked
        unreadable += 100 * marked >= len(line) * _CHAR_PERCENT and line_words < _READABLE_WORDS
        sentences += sentence_like
        templates.add(' '.join(_TEMPLATE_FIELD.sub('#', _OPAQUE.sub('#', stripped)).casefold().split()))
    return {
        'log1p_chars': math.log1p(chars), 'log1p_lines': math.log1p(len(lines)),
        'nonempty_line_share': len(nonempty) / max(1, len(lines)),
        'mean_line_length': mean, 'median_line_length': float(median(lengths)),
        'line_length_stddev': math.sqrt(math.fsum((k - mean) ** 2 for k in lengths) / len(lengths)),
        'max_line_length': max(lengths), 'alphabetic_share': alpha / chars, 'digit_share': digits / chars,
        'whitespace_share': whitespace / chars, 'punctuation_share': (chars - alpha - digits - whitespace) / chars,
        'sentence_terminator_share': sum(c in '.!?。！？' for c in text) / chars, 'words_per_char': len(words) / chars,
        'distinct_word_share': len({word.lower() for word in words}) / max(1, len(words)),
        **{f'{shape}_line_share': shapes[shape] / n for shape in (
            'heading', 'list', 'fence', 'pipe', 'key_value', 'record', 'csv', 'timestamp', 'long',
            'multi_assignment', 'numeric_table')},
        'most_repeated_line_share': max(repeated.values(), default=0) / n,
        'word_count': word_count, 'line_count': len(nonempty), 'pattern_line_count': pattern_lines,
        'sentence_line_share': sentences / max(1, pattern_lines), 'distinct_templates': len(templates),
        'unreadable_token_share': opaque_chars / chars, 'unreadable_lines': unreadable,
    }


@dataclass(frozen=True)
class HygieneEvidence:
    features: dict
    units: tuple[bytes, ...]
    spans: bytes

    def almost_entirely_unreadable(self) -> bool:
        lines = self.features['line_count']
        return lines >= _MIN_LINES and 100 * self.features['unreadable_lines'] >= _LINE_PERCENT * lines

    @classmethod
    def from_reader(cls, result: ReaderResult):
        text = result.document.text
        table_lines = set()
        units = []
        spans = bytearray()
        for index, unit in enumerate(result.units):
            if unit.kind == 'table' and unit.span.start < unit.span.end:
                positions = result.document.positions
                table_lines.update(range(positions.char_line(unit.span.start), positions.char_line(unit.span.end - 1) + 1))
            if result.storage_kind == 'records':
                ordinal = unit.location.record_ordinal
                if ordinal is None:  # A declared prose block retains its source position.
                    ordinal = index
                units.append(unit_fingerprint(result.retained_units[ordinal]))
                # Record positions usually address the retained sequence directly.
                # Store half-open spans only when the two orders diverge.
                if ordinal != index and not spans:
                    for previous in range(index):
                        spans.extend(struct.pack('>II', previous, previous + 1))
                if spans or ordinal != index:
                    spans.extend(struct.pack('>II', ordinal, ordinal + 1))
            else:
                units.append(unit_fingerprint(text[unit.span.start:unit.span.end]))
                spans.extend(struct.pack('>II', unit.span.start, unit.span.end))
        return cls(text_features(text, table_lines=table_lines, tabular=result.tabular), tuple(units), bytes(spans))
