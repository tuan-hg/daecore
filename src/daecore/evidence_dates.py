"""Date provenance and display shared by evidence readers."""
from __future__ import annotations

import json
from datetime import date
from typing import TypedDict

from daecore.time_utils import UTC_CALENDAR, Calendar, parse_time, utc_instant

CORPUS_DATE_BASIS_KEY = 'corpus_date_basis'
DATED_IN_DOCUMENT = 'dated_in_document'
LAST_COMMITTED = 'last_committed'
FIRST_INDEXED = 'first_indexed'
UNKNOWN = 'unknown'
MEMORY_TIME_BASES = frozenset({'recorded', 'source_written'})
TIME_BASES = MEMORY_TIME_BASES | {DATED_IN_DOCUMENT, LAST_COMMITTED, FIRST_INDEXED, UNKNOWN}


class ContentDate(TypedDict):
    recorded_at: str | None
    time_basis: str


def source_time(value):
    if not isinstance(value, str):
        return None
    if len(value) == 10:
        try:
            return date.fromisoformat(value).isoformat()
        except ValueError:
            return None
    # Match the stored timeline's admitted instant shapes, rather than dating
    # malformed rows differently in ranked and exact reads.
    return value if len(value) in (20, 27) and value.endswith('Z') and utc_instant(value) else None


def source_date(row, *, document=False) -> ContentDate:
    """Date captured source fields, without borrowing one passage's date for its whole file."""
    fields = dict(row)
    metadata = fields.get('metadata') or {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except (ValueError, TypeError):
            metadata = {}
    if not isinstance(metadata, dict):
        metadata = {}
    for column in (('corpus_date',) if document else ('date', 'corpus_date')):
        value = source_time(fields.get(column))
        if value is not None:
            basis = fields.get(CORPUS_DATE_BASIS_KEY, metadata.get(CORPUS_DATE_BASIS_KEY))
            return {'recorded_at': value, 'time_basis': passage_basis(column, basis)}
    first_seen = utc_instant(fields.get('updated_at'))
    return {'recorded_at': first_seen, 'time_basis': FIRST_INDEXED if first_seen is not None else UNKNOWN}


def shown_date(fields, calendar: Calendar | None = None) -> dict[str, str | None]:
    """Render captured date facts once; a day remains a day rather than a fabricated instant."""
    calendar = calendar or UTC_CALENDAR
    value = fields.get('recorded_at')
    precision = 'day' if isinstance(value, str) and len(value) == 10 else 'instant'
    shown = {'recorded_at': shown_time(value, precision, calendar), 'time_basis': fields.get('time_basis') or UNKNOWN}
    recorded = parse_time(value)
    first = parse_time(fields.get('first_recorded_at'))
    if recorded is not None and first is not None and first.replace(microsecond=0) < recorded.replace(microsecond=0):
        shown['first_recorded_at'] = calendar.show(first)
    return shown


# How a person reads each basis; ``{}`` is the date as the screen shows dates.
_BASIS_LABELS = {
    'recorded': 'recorded {}',
    'source_written': 'written {}',
    DATED_IN_DOCUMENT: 'dated {} in the document',
    LAST_COMMITTED: 'last committed {}',
    FIRST_INDEXED: 'first indexed {}',
}


def date_label(fields, show) -> str:
    """One short human label for a date fact: ``recorded 20 Oct 15:04``, ``dated 18 Oct in the document``.

    ``show`` writes the date the way human screens show dates; a value it cannot read stays as stored.
    """
    value = fields.get('recorded_at')
    if not value:
        return 'date unknown'
    try:
        shown = show(value)
    except ValueError:
        shown = str(value)
    return _BASIS_LABELS.get(fields.get('time_basis') or UNKNOWN, 'dated {}').format(shown)


def passage_basis(timeline_basis: str, stored_basis: object) -> str:
    """Label the source that dates a passage; an unstamped document basis stays unknown."""
    if timeline_basis == 'date':
        return DATED_IN_DOCUMENT
    if timeline_basis == 'corpus_date':
        return stored_basis if stored_basis in (DATED_IN_DOCUMENT, LAST_COMMITTED) else UNKNOWN
    return FIRST_INDEXED


def shown_time(value: str | None, precision: str, calendar: Calendar) -> str | None:
    """Show a day as written and an instant in the reader's calendar."""
    if value is None:
        return None
    if precision == 'day':
        return value[:10]
    parsed = parse_time(value)
    return calendar.show(parsed) if parsed is not None else value
