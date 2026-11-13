"""Content-free memory populations from one admitted canonical snapshot."""
from __future__ import annotations

from datetime import timedelta

from daecore.memory.consent import eligible_consent_keys
from daecore.memory.native_providers import NATIVE_MEMORY_PROVIDERS
from daecore.time_utils import sortable_time


def empty_counts() -> dict:
    return {
        'usable': 0,
        'saved': {'current': 0, 'retained': 0, 'active': 0, 'dormant': 0, 'long_term': 0, 'short_term': 0},
        'imported': {'current': 0, 'retained': 0, 'usable': 0, 'withheld': 0},
        'providers': {provider.kind: {'name': provider.display_name, 'usable': 0, 'retained': 0}
                      for provider in NATIVE_MEMORY_PROVIDERS},
        'retired': 0, 'held': 0, 'bytes': 0,
        'changes_24h': {'saved': 0, 'corrected': 0, 'annotated': 0, 'readopted': 0},
    }


def counts(connection, *, consent, now) -> dict:
    """Count rows, never hydrate memory bodies or replay their event history.

    Eligibility uses the same consent key AND source identity as recall. The
    current predicate excludes pending correction winners as well as history.
    Dormancy changes the breakdown, never the usable population.
    """
    from daecore.memory.canonical.errors import MemoryStoreIntegrityError
    from daecore.memory.canonical.query_projection import padded_time_sql
    from daecore.memory.filter_sql import note_field, note_rows

    rows = connection.execute(
        f"""SELECT r.origin, r.origin_subtype, q.source_consent_key, q.source_id,
                   COUNT(*) AS retained,
                   SUM(q.id IS NULL AND h.record_id IS NULL) AS missing_query_metadata,
                   SUM(r.invalid_at IS NULL AND r.superseded_by IS NULL
                       AND r.pending_winner_for IS NULL AND h.record_id IS NULL) AS current,
                   SUM(r.invalid_at IS NULL AND r.superseded_by IS NULL
                       AND r.pending_winner_for IS NULL AND h.record_id IS NULL
                       AND {padded_time_sql('r.dormant_at')} > ?) AS active,
                   SUM(r.invalid_at IS NULL AND r.superseded_by IS NULL
                       AND r.pending_winner_for IS NULL AND h.record_id IS NULL
                       AND r.auto_long_until IS NOT NULL
                       AND {padded_time_sql('r.auto_long_until')} > ?) AS long_term,
                   SUM(r.invalid_at IS NOT NULL OR r.superseded_by IS NOT NULL
                       OR r.pending_winner_for IS NOT NULL) AS retired
            FROM records r LEFT JOIN record_queries q ON q.id = r.id
            LEFT JOIN record_holds h ON h.record_id = r.id
            GROUP BY r.origin, r.origin_subtype, q.source_consent_key, q.source_id""",
        (sortable_time(now.isoformat()), sortable_time(now.isoformat())),
    ).fetchall()
    saved = {'current': 0, 'retained': 0, 'active': 0, 'dormant': 0, 'long_term': 0, 'short_term': 0}
    imported = {'current': 0, 'retained': 0, 'usable': 0, 'withheld': 0}
    providers = {
        provider.kind: {'name': provider.display_name, 'usable': 0, 'retained': 0}
        for provider in NATIVE_MEMORY_PROVIDERS
    }
    eligible = set(eligible_consent_keys(consent))
    retired = 0
    for row in rows:
        if row['missing_query_metadata']:
            raise MemoryStoreIntegrityError('memory query metadata is incomplete')
        current, retained = int(row['current']), int(row['retained'])
        retired += int(row['retired'])
        if row['origin'] == 'authored':
            saved['current'] += current
            saved['retained'] += retained
            saved['active'] += int(row['active'])
            saved['long_term'] += int(row['long_term'] or 0)
            continue
        imported['current'] += current
        imported['retained'] += retained
        key = row['source_consent_key']
        entry = consent.get(key)
        usable = current if (key in eligible and entry['source_id'] == row['source_id']) else 0
        imported['usable'] += usable
        # Provider attribution belongs to the stored origin, so disconnecting
        # a source or holding a row cannot erase its storage attribution.
        provider = providers.get(row['origin_subtype'])
        if provider is not None:
            provider['usable'] += usable
            provider['retained'] += retained
    saved['dormant'] = saved['current'] - saved['active']
    saved['short_term'] = saved['current'] - saved['long_term']
    imported['withheld'] = imported['current'] - imported['usable']
    held = int(connection.execute('SELECT COUNT(*) FROM record_holds').fetchone()[0])
    # Saved memories and corrections from the last day, from the audit events.
    # Stored times share their first 19 characters' layout, so the raw prefix
    # bound can use the time index; the padded comparison keeps the cutoff exact.
    cutoff = sortable_time((now - timedelta(days=1)).isoformat())
    changes = dict(connection.execute(
        f"""SELECT e.event_type, COUNT(*) FROM events e JOIN records r ON r.id = e.record_id
            WHERE e.created_at >= ? AND {padded_time_sql('e.created_at')} >= ?
              AND (e.event_type IN ('superseded', 'readopted')
                   OR (e.event_type = 'created' AND r.origin = 'authored'))
            GROUP BY e.event_type""",
        (cutoff[:19], cutoff),
    ).fetchall())
    # Notes keep no events: count the current notes last written in that day,
    # which reads every record's metadata once.
    changes['annotated'] = int(connection.execute(
        f"SELECT COUNT(*) FROM records r CROSS JOIN {note_rows('r.payload')} "
        f"WHERE {padded_time_sql(note_field('at'))} >= ?", (cutoff,),
    ).fetchone()[0])
    return {
        'usable': saved['current'] + imported['usable'],
        'saved': saved,
        'imported': imported,
        'providers': providers,
        'retired': retired,
        'held': held,
        'changes_24h': {'saved': changes.get('created', 0), 'corrected': changes.get('superseded', 0),
                        'annotated': changes.get('annotated', 0), 'readopted': changes.get('readopted', 0)},
    }
