"""Numbers, sizes, times and versions as every human screen words them."""
from __future__ import annotations

import math
from typing import Any

from daecore.term.safety import safe_text


def version(value: str) -> str:
    """A version as every screen shows it: ``v0.3.1``."""
    text = safe_text(value).strip()
    return text if text.startswith('v') else f'v{text}'


def share(part: int, whole: int) -> str:
    """A part of a whole as a percentage. A part under one percent reads
    ``<1%``, so a few among many never read as none."""
    percent = 100 * part / whole if whole > 0 else 0.0
    return '<1%' if 0 < percent < 1 else f'{round(percent)}%'


def count(value: int, noun: str, plural: str | None = None) -> str:
    """A counted noun with thousands separators: ``1 chunk``, ``4,753 chunks``."""
    return f'{value:,} {noun if value == 1 else plural or noun + "s"}'


def fmt_secs(seconds: float) -> str:
    """How long something took: ``4.2s``, ``23s`` or ``1m 04s``. A tenth says something only below ten seconds."""
    if round(seconds, 1) < 10:
        return f'{seconds:.1f}s'
    minutes, rest = divmod(round(seconds), 60)
    return f'{minutes}m {rest:02d}s' if minutes else f'{rest}s'


def fmt_clock(seconds: float) -> str:
    """The time of work that still runs: whole seconds, so its row holds still between them."""
    minutes, rest = divmod(int(max(0.0, seconds)), 60)
    return f'{minutes}m {rest:02d}s' if minutes else f'{rest}s'


def fmt_eta_coarse(seconds: float) -> str:
    if seconds < 5:
        return ''
    if seconds < 60:
        return f'~{int(round(seconds / 5) * 5)}s'
    if seconds < 3600:
        return f'~{max(1, int(round(seconds / 60)))} min'
    total_minutes = int(round(seconds / 60))
    hours, minutes = divmod(total_minutes, 60)
    return f'~{hours}h {minutes}m'


def format_when(value) -> str:
    """When something happened, as every human screen shows it: a moment in local time,
    ``13 Oct 19:38``, or a day, ``13 Oct``, with the year when it differs from this year's.

    Accepts epoch seconds, a timezone-aware ``datetime``, a ``date``, or ISO text for either; a
    day stays a day rather than becoming a fabricated midnight. The machine's calendar gives both the
    moment's local time and the current year; zone names are omitted because the reader's own clock is
    the reference. Exact timestamps belong to ``--json``.
    """
    from datetime import date, datetime

    from daecore.time_utils import calendar, epoch_instant, parse_time, utc_now

    local = calendar()
    this_year = local.wall(utc_now()).year
    if isinstance(value, str) and len(value) == 10:
        value = date.fromisoformat(value)
    if isinstance(value, date) and not isinstance(value, datetime):
        return f'{value.day} {value:%b}' + ('' if value.year == this_year else f' {value.year}')
    instant = (value if isinstance(value, datetime) else parse_time(value) if isinstance(value, str)
               else epoch_instant(value))
    if instant is None:
        raise ValueError(f'not a moment: {value!r}')
    moment = local.wall(instant)
    if moment.year != this_year:
        return f'{moment.day} {moment:%b %Y %H:%M}'
    return f'{moment.day} {moment:%b %H:%M}'


def format_ago(seconds: float) -> str:
    """An age: ``just now``, ``2 min ago``, ``3 h ago``, ``2 days ago``."""
    seconds = max(0.0, float(seconds))
    if seconds < 60:
        return 'just now'
    if seconds < 3600:
        return f'{int(seconds // 60)} min ago'
    if seconds < 172800:
        return f'{int(seconds // 3600)} h ago'
    days = int(seconds // 86400)
    return f'{days} days ago'


def format_duration_ms_with_seconds(raw: Any) -> str:
    """Render a millisecond duration in the largest human unit that fits.

    A raw millisecond count reads as noise past a few seconds ("2262000 ms"),
    so durations break down into ms / seconds / minutes / hours tiers.
    """
    if raw is None:
        return '?'
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return '?'
    if not math.isfinite(value) or value < 0:
        return '?'
    if round(value) < 1000:
        return f'{value:.0f} ms'
    seconds = value / 1000.0
    hours, minutes = divmod(round(seconds) // 60, 60)
    return f'{hours}h {minutes:02d}m' if hours else fmt_secs(seconds)


_BYTE_SCALES = {'B': 1, 'KiB': 1 << 10, 'MiB': 1 << 20, 'GiB': 1 << 30}


def format_bytes(size: int | None) -> str:
    """A byte size in binary units: ``512 B``, ``12 KiB``, ``340 MiB``, ``1.4 GiB``."""
    size = max(0, int(size or 0))
    if size < 1 << 10:
        return f'{size} B'
    # Pick the unit after rounding, so 1,048,575 bytes reads 1 MiB, not 1024 KiB.
    for unit, scale in (('KiB', 1 << 10), ('MiB', 1 << 20)):
        if round(size / scale) < 1 << 10:
            return f'{size / scale:.0f} {unit}'
    return f'{size / (1 << 30):.1f} GiB'


def measured(done: int, total: int, *, unit: str | None = None) -> str:
    """Measured work beside a bar: ``14/32``, or ``380/500 MiB`` when ``unit`` is
    ``'bytes'``. Both numbers use the total's unit, so the unit is written once."""
    if unit != 'bytes':
        return f'{done:,}/{total:,}'
    number, name = format_bytes(total).split(' ')
    digits = 1 if name == 'GiB' else 0
    return f'{max(0, done) / _BYTE_SCALES[name]:.{digits}f}/{number} {name}'
