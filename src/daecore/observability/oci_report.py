"""Counterfactual analysis of coordinate-conditioned ranking from the query log.

Every logged result carries its per-row feature layer under
``score_layers.oci`` (shadow and on modes alike), and the ``fused`` feature is
reciprocal rank — so each record contains enough to reconstruct BOTH
orderings: the fused-only baseline and the coordinate-ranked order. The
analysis is therefore mode-agnostic and label-free: it reports what
coordinate ranking changed on real traffic, not how much better it is (that
claim belongs to labeled evaluation).

Effectiveness needs a USAGE signal, and none exists per delivered result in
the system. Generated-memory recall counters are legacy reinforcement
telemetry and read-only delivery no longer mutates them; the adoption ledger
holds session-level counters. The engagement join therefore builds a proxy
from evidence already logged: when a LATER query in the same session carries
a distinctive phrase from a delivered chunk's content, the agent demonstrably
engaged with that result. Engaged results' ranks under both orderings then
answer the effectiveness question — do the results agents pursue sit higher
under coordinate ranking?
"""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

_SHINGLE_WORDS = 5
_ENGAGEMENT_WINDOW = timedelta(minutes=30)


def _shingles(text: str, size: int = _SHINGLE_WORDS) -> set[str]:
    words = re.findall(r"[a-z0-9_]+", (text or '').lower())
    if len(words) < size:
        return set()
    return {' '.join(words[i:i + size]) for i in range(len(words) - size + 1)}


def _parse_ts(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def _delivered_chunks(entry: dict[str, Any]) -> list[dict[str, Any]]:
    chunks = entry.get('chunks')
    if not isinstance(chunks, list):
        return []
    return [
        chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk.get('shown') != 'computed_only'
    ]


def join_engagement(
    entries: list[dict[str, Any]],
    content_for_chunk_ids: Callable[[set[str]], dict[str, str]],
) -> dict[str, Any]:
    """Mark results ENGAGED when a later same-session query carries a
    distinctive phrase from that result's content, then compare engaged
    results' ranks under the fused vs coordinate orderings.

    Distinctive = the phrase matches exactly ONE of the query's returned
    results, so common boilerplate can't manufacture engagement. Sessions
    fall back to a time window when no session id was logged.
    """
    dated = []
    missing_ts = 0
    for entry in entries:
        ts = _parse_ts(entry.get('ts'))
        if ts is None:
            missing_ts += 1
            continue
        dated.append((ts, entry))
    dated.sort(key=lambda pair: pair[0])

    chunk_ids: set[str] = set()
    for _ts, entry in dated:
        for chunk in _delivered_chunks(entry):
            if (chunk.get('score_layers') or {}).get('oci'):
                cid = chunk.get('chunk_id')
                if cid:
                    chunk_ids.add(cid)
    contents = content_for_chunk_ids(chunk_ids) if chunk_ids else {}

    engaged_fused_ranks: list[int] = []
    engaged_oci_ranks: list[int] = []
    engaged_results = 0
    queries_with_engagement = 0

    for idx, (ts, entry) in enumerate(dated):
        chunks = _delivered_chunks(entry)
        views = [(_row_view(c), c.get('chunk_id')) for c in chunks]
        views = [(v, cid) for v, cid in views if v is not None and cid in contents]
        if len(views) < 2:
            continue
        session = entry.get('agent_session')
        followups = []
        for later_ts, later in dated[idx + 1:]:
            if later_ts - ts > _ENGAGEMENT_WINDOW:
                break
            # Strict when the recall carries a session: a sessionless or
            # other-session follow-up must not manufacture engagement
            # (multi-agent hosts). Window-only fallback applies ONLY when
            # the recall itself has no session id.
            if session and later.get('agent_session') != session:
                continue
            followups.append(later.get('query') or '')
        if not followups:
            continue
        followup_shingles = set()
        for q in followups:
            followup_shingles |= _shingles(q)
        if not followup_shingles:
            continue

        rows = [v for v, _cid in views]
        fused_order = sorted(range(len(rows)), key=lambda i: rows[i]['position'])
        oci_order = sorted(
            range(len(rows)),
            key=lambda i: (-rows[i]['score'], rows[i]['position']),
        )
        fused_rank = {i: r for r, i in enumerate(fused_order)}
        oci_rank = {i: r for r, i in enumerate(oci_order)}

        hits_per_shingle: dict[str, list[int]] = defaultdict(list)
        for i, (_v, cid) in enumerate(views):
            for sh in _shingles(contents.get(cid, '')) & followup_shingles:
                hits_per_shingle[sh].append(i)
        engaged_indices = {
            owners[0] for owners in hits_per_shingle.values() if len(owners) == 1
        }
        if not engaged_indices:
            continue
        queries_with_engagement += 1
        for i in engaged_indices:
            engaged_results += 1
            engaged_fused_ranks.append(fused_rank[i])
            engaged_oci_ranks.append(oci_rank[i])

    mean_fused = (
        sum(engaged_fused_ranks) / len(engaged_fused_ranks)
        if engaged_fused_ranks else None
    )
    mean_oci = (
        sum(engaged_oci_ranks) / len(engaged_oci_ranks)
        if engaged_oci_ranks else None
    )
    return {
        'queries_with_engagement': queries_with_engagement,
        'engaged_results': engaged_results,
        'mean_fused_rank': mean_fused,
        'mean_oci_rank': mean_oci,
        # Honest denominator: entries excluded from the join entirely
        # because they carry no parseable timestamp.
        'entries_missing_ts': missing_ts,
    }


def _fused_position(fused: float) -> int | None:
    """Invert the reciprocal-rank anchor (1/(1+pos)) back to a pool position."""
    if not isinstance(fused, int | float) or fused <= 0:
        return None
    return round(1.0 / float(fused)) - 1


def _row_view(chunk: dict[str, Any]) -> dict[str, Any] | None:
    oci = (chunk.get('score_layers') or {}).get('oci')
    if not isinstance(oci, dict):
        return None
    features = oci.get('features') or {}
    position = _fused_position(features.get('fused'))
    if position is None:
        return None
    return {
        'position': position,
        'score': float(oci.get('score') or 0.0),
        'authority': features.get('authority'),
        'facet_match': features.get('facet_match'),
    }


def _analyze_query(chunks: list[dict[str, Any]]) -> dict[str, Any] | None:
    rows = [v for v in (_row_view(c) for c in chunks) if v is not None]
    if len(rows) < 2:
        return None

    fused_order = sorted(range(len(rows)), key=lambda i: rows[i]['position'])
    oci_order = sorted(
        range(len(rows)),
        key=lambda i: (-rows[i]['score'], rows[i]['position']),
    )
    fused_rank = {idx: r for r, idx in enumerate(fused_order)}
    oci_rank = {idx: r for r, idx in enumerate(oci_order)}

    displacements = [abs(oci_rank[i] - fused_rank[i]) for i in range(len(rows))]
    # Approximation: a row whose pool position lies at or beyond the logged
    # result count came from the tail of the fused pool. Threshold filtering
    # can shrink the logged list below the visible window, so this counts
    # tail-of-pool promotions, not provably cut-crossing ones — the render
    # label says exactly that. Exactness needs the pool size logged at
    # ranking time.
    window_entries = sum(1 for r in rows if r['position'] >= len(chunks))

    ladder_corrections = 0
    for i in range(len(rows)):
        for j in range(len(rows)):
            a, b = rows[i], rows[j]
            if a['authority'] is None or b['authority'] is None:
                continue
            if (
                a['authority'] > b['authority']
                and fused_rank[i] > fused_rank[j]
                and oci_rank[i] < oci_rank[j]
            ):
                ladder_corrections += 1

    facet_values = [r['facet_match'] for r in rows if r['facet_match'] is not None]
    return {
        'reordered': oci_order != fused_order,
        'top5_changed': oci_order[:5] != fused_order[:5],
        'max_displacement': max(displacements),
        'window_entries': window_entries,
        'ladder_corrections': ladder_corrections,
        'facet_covered': len(facet_values),
        'facet_total': len(rows),
    }


def analyze_entries(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate counterfactual stats over query-log entries.

    Entries without OCI layers (pre-update logs, off mode) are counted but
    not analyzed — coverage is part of the report's honesty.
    """
    stats: dict[str, Any] = {
        'total_queries': len(entries),
        'with_layers': 0,
        'reordered': 0,
        'top5_changed': 0,
        'window_entries': 0,
        'ladder_corrections': 0,
        'max_displacement': 0,
        'facet_covered': 0,
        'facet_total': 0,
        'per_tool': defaultdict(lambda: {'queries': 0, 'reordered': 0}),
    }
    for entry in entries:
        q = _analyze_query(_delivered_chunks(entry))
        if q is None:
            continue
        stats['with_layers'] += 1
        stats['reordered'] += int(q['reordered'])
        stats['top5_changed'] += int(q['top5_changed'])
        stats['window_entries'] += q['window_entries']
        stats['ladder_corrections'] += q['ladder_corrections']
        stats['max_displacement'] = max(stats['max_displacement'], q['max_displacement'])
        stats['facet_covered'] += q['facet_covered']
        stats['facet_total'] += q['facet_total']
        tool = stats['per_tool'][entry.get('tool') or '?']
        tool['queries'] += 1
        tool['reordered'] += int(q['reordered'])
    stats['per_tool'] = dict(stats['per_tool'])
    return stats


def render_engagement(engagement: dict[str, Any]) -> list[str]:
    lines = ["", "  engagement (later queries pursuing a returned result):"]
    n = engagement['engaged_results']
    if n == 0:
        lines.append("    none detected in this window")
        return lines
    mean_fused = engagement['mean_fused_rank']
    mean_oci = engagement['mean_oci_rank']
    if mean_fused is None or mean_oci is None:
        lines.append(f"    {n} engaged results; rank data unavailable")
        return lines
    delta = mean_fused - mean_oci  # positive = OCI ranked engaged results higher
    lines += [
        f"    {n} engaged results across {engagement['queries_with_engagement']} queries",
        f"    mean rank: {mean_fused + 1:.1f} (text-match) vs {mean_oci + 1:.1f}"
        f" (coordinate) — {abs(delta):.1f} positions"
        f" {'higher' if delta > 0 else 'lower' if delta < 0 else 'unchanged'}"
        " under coordinate ranking",
    ]
    return lines


def render_report(stats: dict[str, Any], *, window_label: str) -> str:
    lines = [f"Coordinate ranking — {window_label}", ""]
    total, covered = stats['total_queries'], stats['with_layers']
    if covered == 0:
        lines.append(
            f"  {total} logged queries, none carrying ranking layers yet."
        )
        lines.append(
            "  Layers appear once the running daemon serves coordinate ranking."
        )
        return "\n".join(lines)

    def pct(n: int, d: int) -> str:
        return f"{n / d:.0%}" if d else "0%"

    lines += [
        f"  queries analyzed     {covered} of {total} logged",
        f"  refined ordering     {stats['reordered']} ({pct(stats['reordered'], covered)})"
        f" — head (top-5) changed in {stats['top5_changed']}",
        f"  window entries       {stats['window_entries']} results surfaced from the"
        " tail of the fused pool",
        f"  ladder corrections   {stats['ladder_corrections']} provenance-inversion"
        " pairs corrected",
        f"  facet coverage       {pct(stats['facet_covered'], stats['facet_total'])} of"
        " analyzed results carried a tool-matched facet",
    ]
    if stats['per_tool']:
        lines += ["", "  by tool:"]
        for tool in sorted(stats['per_tool']):
            t = stats['per_tool'][tool]
            lines.append(
                f"    {tool:<28} {t['queries']:>5} queries, "
                f"{pct(t['reordered'], t['queries'])} refined"
            )
    return "\n".join(lines)
