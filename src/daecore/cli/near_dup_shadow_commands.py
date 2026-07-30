"""`daecore report near-dup-shadow` — read the near-duplicate shadow sink.

The write-time near-duplicate gate suppresses an insert and reinforces a stored
sibling whenever an injected probe reports a cosine at or above the configured
bar. The shadow sink is the only durable record of those refusals. Before that
evidence is worth labeling, an operator needs to know whether enough of it has
accrued and what shape it has — how many writes the bar judged, how they split
by producer, and where their cosines sit relative to the bar in force.

Content posture. Capture is content-free by default (``metadata`` mode); only
the explicit ``full`` opt-in stores the losing candidate wording verbatim, and
lifecycle redaction can strip it again. This report is content-free by
construction either way: it consumes ``read_content_free_events()``, which
projects the rows through an allowlist before they ever reach this module, so
no rendering path here holds a stored body to print. The rendered notes count
how many rows still hold a verbatim body at the capture path — a read surface
that summarized the file without saying so would leave the operator unaware of
what the file holds. A suppressed row written before capture modes existed
carries no ``content_captured`` marker and is counted as content-bearing: the
old capture was always verbatim, and a privacy disclosure must not undercount.

Read-only and store-free: the sink file is never created, extended, or cleared
here, and the memory store is never opened.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path
from typing import Any

from daecore import term
from daecore.cli import exit_codes

# Fixed edges, deliberately not derived from the recorded threshold: the point
# of the distribution is to show how a DIFFERENT bar would have scored the same
# population, which a threshold-relative axis cannot show. The thresholds
# actually in force are rendered beside the buckets so the two read together.
_BUCKET_NEAR = 0.90
_BUCKET_AT = 0.94
_BUCKET_HIGH = f'>= {_BUCKET_AT:.2f}'
_BUCKET_MID = f'{_BUCKET_NEAR:.2f}-{_BUCKET_AT:.2f}'
_BUCKET_LOW = f'< {_BUCKET_NEAR:.2f}'
_BUCKET_NONE = 'no neighbour'
_BUCKET_ORDER = (_BUCKET_HIGH, _BUCKET_MID, _BUCKET_LOW, _BUCKET_NONE)

ZERO_STATE_LINE = 'no shadow events captured yet'

# Every caveat that changes how these counts read. Rendered dim beneath the
# report rather than left to documentation: the numbers are misleading without
# them, and an operator reading a rate here is exactly the reader who must know
# which writes the population excludes.
_POSTURE_NOTE_CONTENT = (
    '{count} suppressed row(s) hold candidate memory content verbatim in '
    'plaintext at {path} (full capture mode); lifecycle redaction strips '
    'bodies for forgotten or superseded records'
)
_POSTURE_NOTE_FREE = (
    'no captured row currently holds stored memory content; verbatim capture '
    'requires DAECORE_NEAR_DUP_SHADOW=full'
)
_POPULATION_NOTE = (
    'population is writes an armed gate evaluated on the daemon-served path; a '
    'native import bypasses the gate and never appears here'
)
_LAG_NOTE = (
    'a sibling is only matchable once the projection has indexed it, so every '
    'rate here is conditional on projection lag'
)


def cmd_report_near_dup_shadow(args) -> int:
    """Render accrual volume and shape for the near-duplicate shadow sink."""
    from daecore.observability import near_dup_shadow

    path = near_dup_shadow.log_path()
    if not path.exists():
        # Nothing has been captured. Say so in one line and leave the
        # filesystem exactly as it was — a read surface that created its own
        # evidence file would make "collection is on" unfalsifiable.
        term.step('skip', ZERO_STATE_LINE, detail=str(path), stream=sys.stdout)
        return exit_codes.OK

    rows, unreadable = near_dup_shadow.read_content_free_events()
    stats = _aggregate(rows)

    term.header('daecore report near-dup-shadow', str(path), stream=sys.stdout)
    term.panel(
        'capture',
        _capture_rows(
            path, stats, len(rows), unreadable,
            mode=near_dup_shadow.capture_mode(),
            saturated=near_dup_shadow.is_saturated(),
            pending_redactions=len(near_dup_shadow.pending_redaction_ids()),
        ),
        stream=sys.stdout,
    )
    term.panel('gate decisions', _decision_rows(stats), stream=sys.stdout)

    if unreadable:
        term.step(
            'warn', f'{unreadable} unreadable line(s)',
            detail='truncated or malformed rows are excluded from every count above',
            stream=sys.stdout,
        )
    if stats['unknown_outcomes']:
        term.step(
            'warn', f"{stats['unknown_outcomes']} row(s) with an unrecognized outcome",
            detail='counted only in the capture totals',
            stream=sys.stdout,
        )

    term.header('nearest cosine', stream=sys.stdout)
    for label in _BUCKET_ORDER:
        term.step(
            'info', label, detail=str(stats['cosine_buckets'].get(label, 0)),
            stream=sys.stdout,
        )
    term.step(
        'info', 'thresholds in force', detail=_thresholds_detail(stats['thresholds']),
        stream=sys.stdout,
    )

    term.header('by producer kind', stream=sys.stdout)
    for producer, counts in _producer_order(stats['by_producer']):
        term.step(
            'info', producer,
            detail=(
                f"{counts.get('suppressed', 0)} suppressed, "
                f"{counts.get('accepted', 0)} accepted"
            ),
            stream=sys.stdout,
        )

    limit = _events_limit(args)
    if limit:
        recent = rows[-limit:]
        term.header(
            f'recent events ({len(recent)} of {len(rows)})', stream=sys.stdout,
        )
        for row in recent:
            term.step(
                'info', str(row.get('ts') or '(no timestamp)'),
                detail=_event_detail(row), stream=sys.stdout,
            )

    _render_notes(path, content_rows=stats['content_rows'], stream=sys.stdout)
    term.summary('shadow capture report ready', stream=sys.stdout)
    return exit_codes.OK


def _capture_rows(
    path: Path, stats, parsed: int, unreadable: int, *, mode: str,
    saturated: bool, pending_redactions: int = 0,
):
    events = f'{parsed} parsed, {unreadable} unreadable'
    if mode == 'off':
        # Collection being off never gates the read: what already accrued stays
        # readable, and an operator who turned capture off is exactly the one
        # who needs to see what the file already holds.
        collecting = 'off (existing rows still read)'
    else:
        collecting = f'on ({mode}{", SATURATED — new rows dropping" if saturated else ""})'
    rows = [
        ('collecting', collecting),
        ('size', _human_bytes(_file_size(path))),
        ('events', events),
        ('content-bearing rows', str(stats['content_rows'])),
        ('first', stats['first_ts'] or '(none)'),
        ('last', stats['last_ts'] or '(none)'),
    ]
    # Redactions owed but not yet completed: captured content may still be
    # on disk for records the store already forgot or corrected. Shown only
    # when nonzero — the healthy state needs no row.
    if pending_redactions:
        rows.append((
            'pending redactions',
            f'{pending_redactions} record id(s) — retried on the next '
            f'forget sweep or correction',
        ))
    return rows


def _decision_rows(stats):
    return [
        ('evaluated', f"{stats['evaluated']}"),
        ('suppressed', f"{stats['suppressed']}"),
        ('accepted', f"{stats['accepted']}"),
        ('suppression rate', _format_rate(stats['rejection_rate'])),
        # An accepted write whose cosine cleared the bar was released by a
        # later guard, not by the bar. Without this line it is indistinguishable
        # from an ordinary sub-threshold accept.
        ('accepted at or above threshold', f"{stats['supra_threshold_accepted']}"),
    ]


def _aggregate(rows) -> dict[str, Any]:
    """Fold content-free rows into the counts the report renders.

    Both cosine fields and the threshold may be null — an armed probe that found
    no neighbour records a null cosine, and a non-numeric probe artifact records
    as null rather than raising — so every comparison here is guarded and a null
    cosine lands in its own bucket instead of a numeric one.
    """
    outcomes: Counter[str] = Counter()
    by_producer: dict[str, Counter[str]] = {}
    cosine_buckets: Counter[str] = Counter()
    thresholds: Counter[float] = Counter()
    supra_threshold_accepted = 0
    content_rows = 0
    stamps: list[str] = []

    for row in rows:
        outcome = str(row.get('event') or 'unknown')
        outcomes[outcome] += 1
        if _content_bearing(row):
            content_rows += 1
        producer = str(row.get('producer_kind') or '(unattributed)')
        by_producer.setdefault(producer, Counter())[outcome] += 1
        cosine = _nearest_cosine(row)
        cosine_buckets[_bucket(cosine)] += 1
        threshold = _as_float(row.get('threshold'))
        if threshold is not None:
            thresholds[threshold] += 1
        if (
            outcome == 'accepted'
            and cosine is not None
            and threshold is not None
            and cosine >= threshold
        ):
            supra_threshold_accepted += 1
        stamp = row.get('ts')
        if isinstance(stamp, str) and stamp:
            stamps.append(stamp)

    suppressed = outcomes.get('suppressed', 0)
    accepted = outcomes.get('accepted', 0)
    evaluated = suppressed + accepted
    return {
        'by_producer': by_producer,
        'cosine_buckets': cosine_buckets,
        'thresholds': thresholds,
        'supra_threshold_accepted': supra_threshold_accepted,
        'evaluated': evaluated,
        'suppressed': suppressed,
        'accepted': accepted,
        # None, never 0.0: nothing evaluated is an absence of measurement, not
        # a measured zero. Mirrors the sink's own accounting.
        'rejection_rate': (suppressed / evaluated) if evaluated else None,
        'unknown_outcomes': sum(outcomes.values()) - evaluated,
        'content_rows': content_rows,
        'first_ts': min(stamps) if stamps else None,
        'last_ts': max(stamps) if stamps else None,
    }


def _content_bearing(row) -> bool:
    """Whether this row still holds a verbatim candidate body.

    ``content_captured`` is authoritative when present; a redacted row never
    counts. A suppressed row from BEFORE capture modes existed carries neither
    marker and is counted as content-bearing — the old capture was always
    verbatim, and this count is a privacy disclosure that must not undercount.
    """
    if row.get('content_redacted'):
        return False
    if 'content_captured' in row:
        return bool(row.get('content_captured'))
    return str(row.get('event') or '') == 'suppressed'


def _nearest_cosine(row) -> float | None:
    """The cosine the probe reported for this write, from whichever field holds it.

    A suppressed row records the matching ``cosine``; an accepted row records
    the ``nearest_cosine`` the probe found, null when it found none.
    """
    for key in ('cosine', 'nearest_cosine'):
        value = _as_float(row.get(key))
        if value is not None:
            return value
    return None


def _bucket(cosine: float | None) -> str:
    if cosine is None:
        return _BUCKET_NONE
    if cosine >= _BUCKET_AT:
        return _BUCKET_HIGH
    if cosine >= _BUCKET_NEAR:
        return _BUCKET_MID
    return _BUCKET_LOW


def _as_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_rate(rate: float | None) -> str:
    return 'not measured' if rate is None else f'{rate:.1%}'


def _format_cosine(value: float | None) -> str:
    return 'none' if value is None else f'{value:.4f}'


def _thresholds_detail(thresholds) -> str:
    if not thresholds:
        return '(none recorded)'
    return ', '.join(
        f'{value:.2f} ({count})' for value, count in sorted(thresholds.items())
    )


def _producer_order(by_producer):
    """Busiest producer first, name-tied so the ordering is deterministic."""
    return sorted(
        by_producer.items(),
        key=lambda item: (-sum(item[1].values()), item[0]),
    )


def _event_detail(row) -> str:
    parts = [
        str(row.get('event') or 'unknown'),
        str(row.get('producer_kind') or '(unattributed)'),
        f'cosine {_format_cosine(_nearest_cosine(row))}',
        f'threshold {_format_cosine(_as_float(row.get("threshold")))}',
        f"candidate {row.get('candidate_record_id') or '(none)'}",
    ]
    matched = row.get('matched_record_id')
    if matched:
        parts.append(f'matched {matched}')
    return ', '.join(parts)


def _events_limit(args) -> int:
    try:
        return max(0, int(getattr(args, 'events', 0) or 0))
    except (TypeError, ValueError):
        return 0


def _render_notes(path: Path, *, content_rows: int, stream) -> None:
    posture = (
        _POSTURE_NOTE_CONTENT.format(count=content_rows, path=path)
        if content_rows
        else _POSTURE_NOTE_FREE
    )
    notes = (
        posture,
        _POPULATION_NOTE,
        _LAG_NOTE,
    )
    term.block(
        '\n'.join([
            '',  # the notes are their own block, not a tail on the last section
            *(
                '  ' + term.style(f'note: {note}', 'dim', stream=stream)
                for note in notes
            ),
        ]),
        stream=stream,
    )


def _file_size(path: Path) -> int | None:
    try:
        return path.stat().st_size
    except OSError:
        return None


def _human_bytes(size) -> str:
    if size is None:
        return '(unavailable)'
    value = float(size)
    for unit in ('B', 'KB', 'MB'):
        if value < 1024:
            return f'{int(value)} {unit}' if unit == 'B' else f'{value:.1f} {unit}'
        value /= 1024
    return f'{value:.1f} GB'


__all__ = ['ZERO_STATE_LINE', 'cmd_report_near_dup_shadow']
