"""History and orientation recall: recency browses over corpus and memory.

Collaborators that tests patch through the ``daecore.server.search`` namespace
(``_recent_memory_items``, ``_recent_corpus_items``, ``_resolve_scoping``,
``_workspace_rowids_for``) are resolved through the package at call time so
those patches keep intercepting.
"""
from __future__ import annotations

from datetime import UTC

from daecore.server.scoping import CorpusWorkspaceSelection

_HISTORY_MAX_RESULTS = 25  # fixed result cap for recall_history


def _to_utc_iso(dt) -> str:
    """Canonical UTC ISO-8601 string for the recency sort key.

    `_search_history_merged` orders the merged stream by a plain string compare,
    so both surfaces must emit the SAME timestamp shape. Corpus carries an
    explicit `+00:00`; direct callers may supply a tz-naive memory `updated_at`.
    A naive string lacks the offset and lexically sorts BEFORE a
    same-instant offset string, mis-ranking same-date memory-vs-corpus items.
    Normalizing every memory timestamp to a UTC offset keeps the compare monotone.
    """
    aware = dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    return aware.astimezone(UTC).isoformat()


def _memory_history_item(rec, *, now) -> dict | None:
    """Shape one currently eligible memory record for history/orientation."""

    from daecore.memory.coordinates import Origin, governance, standing

    if rec.origin is Origin.DERIVED:
        return None
    updated = getattr(rec, 'updated_at', None)
    if updated is None:
        return None
    revision = _to_utc_iso(updated)
    return {
        'title': f'memory:{rec.id}',
        'text': rec.content,
        # Without this the query log's `_chunk_summary` stamps '?', and
        # `read_entries(source=...)` can never select a history memory row.
        'source': 'generated_memory',
        'source_path': 'generated_memory',
        'lane': 'generated_memory',
        'memory_id': rec.id,
        'origin': rec.origin.value,
        'origin_subtype': rec.origin_subtype,
        'standing': standing(rec.origin, rec.origin_subtype).value,
        'governance': governance(rec.origin).value,
        'attention': (
            attention.value if (attention := rec.attention_state(now)) else None
        ),
        'last_modified': revision,
        'evidence_ref': f'memory:{rec.id}',
        'revision': revision,
    }


def _recent_memory_items(
    max_results: int,
    *,
    include_dormant: bool = True,
    request_cwd: str | None = None,
    strict: bool = False,
) -> list[dict]:
    """Active written/imported memory records, most-recently-MODIFIED first.

    Ordered by updated_at (true wall-clock write time). Derived (shelf-class)
    records are excluded. Reads the store directly and does NOT activate the
    records; this is a non-mutating recency browse that records no
    delivery, query, or lifecycle credit.
    """
    import daecore.server as _s
    from daecore.memory.coordinates import Attention
    from daecore.time_utils import utc_now
    try:
        records = _s._get_memory_store().list_records()
    except Exception:  # noqa: BLE001 — public history is best-effort
        if strict:
            raise
        return []

    at = utc_now()
    rows = []
    for rec in records:
        if not rec.is_current:
            continue
        if (
            not include_dormant
            and rec.attention_state(at) is Attention.DORMANT
        ):
            continue
        item = _memory_history_item(rec, now=at)
        if item is None:
            continue
        rows.append((rec.updated_at, item))
    rows.sort(key=lambda t: t[0], reverse=True)
    return [item for _updated, item in rows[:max_results]]


def _row_col(row, key: str, idx: int):
    return row[key] if hasattr(row, 'keys') else row[idx]


def _corpus_history_item(row) -> dict:
    from daecore.memory.coordinates import standing

    chunk_id = _row_col(row, 'id', 0)
    cd = _row_col(row, 'corpus_date', 4)
    origin = _row_col(row, 'origin', 5)
    origin_subtype = _row_col(row, 'origin_subtype', 6)
    try:
        resolved_standing = standing(origin, origin_subtype).value
    except ValueError:
        # Chunk rows are never revalidated on read; one malformed
        # (origin, origin_subtype) pair degrades attribution instead of
        # failing the whole history read.
        resolved_standing = None
    return {
        'title': _row_col(row, 'source_path', 2)
        or _row_col(row, 'source', 1)
        or '?',
        'text': _row_col(row, 'content', 3) or '',
        'source_path': _row_col(row, 'source_path', 2),
        'lane': 'corpus',
        'origin': origin,
        'origin_subtype': origin_subtype,
        'standing': resolved_standing,
        'last_modified': f'{cd}T00:00:00+00:00' if cd else None,
        'evidence_ref': f'corpus:{chunk_id}',
        'revision': str(chunk_id),
    }


def _recent_corpus_items(
    max_results: int, *, request_cwd: str | None = None,
    workspace_ref: str | None = None, strict: bool = False,
) -> list[dict]:
    """Most-recently-dated corpus documents, one row per source_path.

    corpus_date is the recency signal; NULL-dated docs are omitted. The normal
    strict corpus selection applies; store-owned memory remains global in the
    sibling channel.
    """
    import daecore.server as _s
    import daecore.server.search as _pkg
    searcher = _s._get_searcher()
    conn = getattr(searcher, 'conn', None)
    if conn is None:
        if strict:
            raise RuntimeError('corpus index is unavailable')
        return []
    config = _s._get_config()
    if workspace_ref is None:
        selection, _local, _floor = _pkg._resolve_scoping(
            config, None, cwd=request_cwd,
        )
    else:
        # Conversation binding is stricter than configurable recall posture:
        # its attested cwd selects exactly one registered corpus workspace.
        selection = CorpusWorkspaceSelection.pinned(workspace_ref)
    allowed = _pkg._workspace_rowids_for(selection, config)
    if allowed == set():
        return []
    predicate = (
        "c.memory_id IS NULL AND c.invalid_at IS NULL AND c.served_to IS NULL "
        "AND c.corpus_state = 'live' AND c.corpus_date IS NOT NULL"
    )
    params: list[object] = []
    if allowed is not None:
        placeholders = ','.join('?' for _ in allowed)
        predicate += f" AND c.rowid IN ({placeholders})"
        params.extend(sorted(allowed))
    params.append(max_results)
    parent_geometry = bool(
        getattr(searcher, 'parent_geometry_available', True)
    )
    canonical_content = (
        "COALESCE(p.content, c.content)" if parent_geometry else "c.content"
    )
    parent_join = (
        " LEFT JOIN chunk_parents AS p ON p.id = c.parent_id"
        if parent_geometry else ""
    )
    try:
        rows = conn.execute(
            "SELECT id, source, source_path, canonical_content AS content, "
            "corpus_date, origin, "
            "origin_subtype FROM ("
            "SELECT c.id, c.source, c.source_path, "
            f"{canonical_content} AS canonical_content, "
            "c.corpus_date, c.origin, c.origin_subtype, "
            "ROW_NUMBER() OVER (PARTITION BY c.source_path "
            "ORDER BY c.corpus_date DESC, c.id ASC) AS recency_rank "
            f"FROM chunks AS c{parent_join} "
            f"WHERE {predicate}"
            ") WHERE recency_rank = 1 "
            "ORDER BY corpus_date DESC, source_path ASC, id ASC LIMIT ?",
            params,
        ).fetchall()
    except Exception:  # noqa: BLE001 — public history is best-effort
        if strict:
            raise
        return []
    return [_corpus_history_item(row) for row in rows]


def _orientation_items_for_refs(
    refs: tuple[tuple[str, str], ...],
    *,
    request_cwd: str,
    workspace_ref: str,
) -> list[dict]:
    """Rehydrate only exact receipt refs without a new broad recency browse."""

    import daecore.server as _s
    import daecore.server.search as _pkg
    from daecore.time_utils import utc_now

    at = utc_now()
    requested = {evidence_ref for evidence_ref, _revision in refs}
    if len(requested) != len(refs):
        raise ValueError('orientation receipt contains duplicate evidence refs')

    memory_refs = {
        evidence_ref[len('memory:'):]: evidence_ref
        for evidence_ref in requested
        if evidence_ref.startswith('memory:')
    }
    corpus_refs = {
        evidence_ref[len('corpus:'):]: evidence_ref
        for evidence_ref in requested
        if evidence_ref.startswith('corpus:')
    }
    if len(memory_refs) + len(corpus_refs) != len(requested):
        raise ValueError('orientation receipt contains an unknown evidence lane')

    by_ref: dict[str, dict] = {}
    if memory_refs:
        records = _s._get_memory_store().list_records(include_inactive=False)
        for rec in records:
            evidence_ref = memory_refs.get(str(rec.id))
            if evidence_ref is None:
                continue
            item = _memory_history_item(rec, now=at)
            if item is not None:
                by_ref[evidence_ref] = item

    if corpus_refs:
        searcher = _s._get_searcher()
        conn = getattr(searcher, 'conn', None)
        if conn is None:
            raise RuntimeError('corpus index is unavailable')
        config = _s._get_config()
        allowed = _pkg._workspace_rowids_for(
            CorpusWorkspaceSelection.pinned(workspace_ref), config
        )
        placeholders = ','.join('?' for _ in corpus_refs)
        parent_geometry = bool(
            getattr(searcher, 'parent_geometry_available', True)
        )
        canonical_content = (
            "COALESCE(p.content, c.content)" if parent_geometry else "c.content"
        )
        parent_join = (
            " LEFT JOIN chunk_parents AS p ON p.id = c.parent_id"
            if parent_geometry else ""
        )
        rows = conn.execute(
            "SELECT c.id, c.source, c.source_path, "
            f"{canonical_content} AS content, c.corpus_date, c.origin, "
            "c.origin_subtype, c.rowid FROM chunks AS c "
            f"{parent_join} "
            f"WHERE c.id IN ({placeholders}) AND c.memory_id IS NULL "
            "AND c.invalid_at IS NULL AND c.served_to IS NULL",
            tuple(corpus_refs),
        ).fetchall()
        for row in rows:
            chunk_id = str(_row_col(row, 'id', 0))
            evidence_ref = corpus_refs.get(chunk_id)
            if evidence_ref is None:
                continue
            rowid = int(_row_col(row, 'rowid', 7))
            if allowed is not None and rowid not in allowed:
                continue
            by_ref[evidence_ref] = _corpus_history_item(row)

    if set(by_ref) != requested:
        raise LookupError('one or more orientation refs are unavailable')
    return [by_ref[evidence_ref] for evidence_ref, _revision in refs]


def _search_history_merged(
    max_results: int,
    *,
    include_dormant: bool = True,
    request_cwd: str | None = None,
    telemetry_status: dict[str, object] | None = None,
) -> list[dict]:
    """Most-recently-modified items across corpus + written + imported memory.

    No query or embedding — pure recency browse. Merges both surfaces, sorts
    newest-first on the ISO last_modified key, caps to max_results. Derived
    memory records are excluded (written/imported only). Corpus items appear
    only when their corpus_date is stamped (schema-v10+ index); against a
    freshly-built index the result is memory-only, which is acceptable and
    never errors.
    """
    import daecore.server.search as _pkg
    try:
        memory_items = _pkg._recent_memory_items(
            max_results,
            include_dormant=include_dormant,
            request_cwd=request_cwd,
            strict=True,
        )
    except Exception:  # noqa: BLE001 — public history is best-effort
        memory_items = []
        if telemetry_status is not None:
            telemetry_status['memory_degraded'] = True
            telemetry_status['memory_degradation_reason'] = (
                'memory_store_unavailable'
            )
    else:
        if telemetry_status is not None:
            telemetry_status['memory_degraded'] = False

    try:
        corpus_items = _pkg._recent_corpus_items(
            max_results,
            request_cwd=request_cwd,
            strict=True,
        )
    except Exception:  # noqa: BLE001 — public history is best-effort
        corpus_items = []
        if telemetry_status is not None:
            telemetry_status['corpus_degraded'] = True
            telemetry_status['corpus_degradation_reason'] = (
                'corpus_index_unavailable'
            )
    else:
        if telemetry_status is not None:
            telemetry_status['corpus_degraded'] = False

    items = [
        item
        for item in memory_items + corpus_items
        if item.get('last_modified')
    ]
    items.sort(
        key=lambda it: (it['last_modified'], it.get('evidence_ref') or it.get('title') or ''),
        reverse=True,
    )
    return items[:max_results]
