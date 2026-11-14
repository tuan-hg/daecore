"""Retained creation attribution shared by exact reads and inspection."""
from typing import Any


def read_creators(reader, record_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Earliest retained creation attribution for each id in a query snapshot.

    The rule of ``creation_attribution``, read for a page of ids without
    decoding their events. Missing events stay absent; unknown client/model
    values stay null. Errors propagate so each caller retains its own
    read-failure policy.
    """
    if not record_ids:
        return {}
    conn = reader._connection()
    placeholders = ','.join('?' for _ in record_ids)
    rows = conn.execute(
        "SELECT record_id, json_extract(payload, '$.metadata.client') AS client, "
        "json_extract(payload, '$.metadata.model') AS model FROM events "
        f"WHERE event_type = 'created' AND record_id IN ({placeholders}) ORDER BY rowid",
        tuple(record_ids),
    ).fetchall()
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        out.setdefault(str(row['record_id']), {'client': row['client'], 'model': row['model']})
    return out
