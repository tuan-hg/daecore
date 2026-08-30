"""Bi-temporal ``as_of`` recall — time-travel over the supersession chain.

``as_of=T`` answers *"what was believed true at time T?"*: for each
retrieved (active) head, walk its supersession chain backward to the version
current at T and substitute that version into the head's result slot, or drop
the thread if nothing was valid at T. Read-only; writes nothing.

This is a membership transform that runs after retrieval ranking, at the
recall-layer composition (retrieval never sees a superseded record). The
version current at T inherits the head's score/slot — faithful at-T *ranking*
is a documented future enhancement, gated on a real signal.

The walk uses the reverse supersession edge (records whose ``superseded_by``
points at the current node), served from ``idx_records_superseded_by``. The
predecessor is reaped from the retrieval index but lives on disk, so it is
fetched by id, never by vector search.
"""
from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from daecore.memory.coordinates import governance, standing
from daecore.memory.schema import MemoryRecord
from daecore.time_utils import utc_now

log = logging.getLogger(__name__)

# Cap the backward walk so a pathological/corrupt chain can never spin.
_MAX_CHAIN_DEPTH = 256


def parse_as_of(value: str) -> datetime:
    """Parse an ``as_of`` timestamp, fail-closed.

    Accepts an ISO-8601 date or datetime (``2026-03-01`` or
    ``2026-03-01T12:00:00Z``). A naive value is read as UTC. Raises
    ``ValueError`` on anything unparseable — an unparseable ``as_of`` must
    ERROR, never silently fall back to "now" (the original foot-gun this
    feature removes).
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError('as_of must be a non-empty ISO-8601 timestamp')
    raw = value.strip().replace('Z', '+00:00')
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as e:
        raise ValueError(
            f'as_of {value!r} is not an ISO-8601 timestamp '
            f'(e.g. 2026-03-01 or 2026-03-01T12:00:00Z): {e}'
        ) from None
    return _aware(parsed)


def _aware(dt: datetime | None) -> datetime | None:
    """Normalize to tz-aware UTC so chain timestamps and T compare safely."""
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt


def walk_chain(store: Any, head: MemoryRecord) -> list[MemoryRecord]:
    """Collect every version in the supersession thread, walking BACKWARD from
    an active head via the reverse edge ``predecessors_of`` (records superseded
    BY the current node).

    Convergence — a node with >1 predecessor, from content-addressed collapse
    (two records corrected to the same winner id) — is **flattened**: every
    reachable version is returned and ``version_at`` resolves which is current
    at T from each version's self-contained ``[created_at, end)`` interval, so a
    non-nested convergence can never silently drop the branch valid at T.
    Cycle- and depth-guarded.
    """
    chain: list[MemoryRecord] = [head]
    seen = {head.id}
    queue: list[MemoryRecord] = [head]
    while queue and len(chain) < _MAX_CHAIN_DEPTH:
        cur = queue.pop()
        for p in store.predecessors_of(cur.id):
            if p.id in seen:
                continue
            seen.add(p.id)
            chain.append(p)
            queue.append(p)
    if queue:
        log.warning(
            'as_of: supersession thread from %s exceeded depth %d; truncating '
            '(possible corrupt chain)', head.id, _MAX_CHAIN_DEPTH,
        )
    return chain


def _end_of(v: MemoryRecord) -> datetime | None:
    """Exclusive end of a version's validity: its ``superseded_at``, else a
    retire-without-replacement's ``invalid_at``, else None (+∞ for the live
    head). ``superseded_at`` wins when both are set (a superseded member ends at
    supersession)."""
    return _aware(v.superseded_at) or _aware(v.invalid_at)


_MIN_AWARE = datetime.min.replace(tzinfo=UTC)


def _record_labels(
    record: MemoryRecord,
    *,
    now: datetime,
) -> dict[str, object]:
    """Project one record through the current coordinate vocabulary."""

    from daecore.memory.index_projection import index_content_types

    return {
        # Settlement identity travels with the substitution. Without it a
        # resurrected owned revision renders as `source_projection` — a false
        # governance claim about the record — and a delivery receipt could not
        # tell an owned revision from a mirrored one.
        "kind": "owned_memory" if record.is_owned else "source_projection",
        "revision_identity": record.correction_revision_identity,
        "tier_mode": record.tier_mode.value if record.tier_mode else None,
        "tier": (tier.value if (tier := record.effective_tier(now)) else None),
        "attention": (
            attention.value if (attention := record.attention_state(now)) else None
        ),
        "origin": record.origin.value,
        "origin_subtype": record.origin_subtype,
        "standing": standing(record.origin, record.origin_subtype).value,
        "governance": governance(record.origin).value,
        "zone": record.zone,
        "content_types": index_content_types(record),
        "current": record.is_current,
    }


def versions_at(chain: list[MemoryRecord], at: datetime) -> list[MemoryRecord]:
    """Every version current at ``at`` — the co-valid set, newest-authored first.

    Each version is current in ``[created_at, end)`` where ``end`` is its
    ``superseded_at``, else its ``invalid_at`` (a retire with no replacement),
    else ``+∞`` (the live head). ``created_at`` is when the version was authored,
    so the intervals are self-contained and robust to convergence. Empty ⇒ the
    fact did not exist at ``at`` ⇒ DROP. More than one ⇒ a genuine merge /
    convergent thread whose predecessors coexisted at ``at`` (they were separate
    active memories then); ALL are returned so the caller can surface every
    memory believed at that time.
    """
    cands = [
        v for v in chain
        if (_aware(v.created_at) is None or _aware(v.created_at) <= at)
        and (_end_of(v) is None or at < _end_of(v))
    ]
    if len(cands) > 1:
        log.warning(
            'as_of: %d co-valid versions bracket T (merged/convergent thread); '
            'returning all', len(cands),
        )
    cands.sort(key=lambda v: (_aware(v.created_at) or _MIN_AWARE, v.id), reverse=True)
    return cands


def version_at(chain: list[MemoryRecord], at: datetime) -> MemoryRecord | None:
    """The single newest-authored version current at ``at`` (or None). A
    convenience wrapper over :func:`versions_at`; the recall post-pass uses
    ``versions_at`` directly so a merge surfaces every co-valid predecessor."""
    vs = versions_at(chain, at)
    return vs[0] if vs else None


def _substitute(
    item: dict,
    record: MemoryRecord,
    *,
    now: datetime,
) -> dict:
    """Overlay a resurrected predecessor onto a head's result slot.

    Inherits the head's score and position, then swaps the revision identity,
    content, and current coordinate fields.
    """
    out = dict(item)
    out['memory_id'] = record.id
    out['text'] = record.content
    out['content'] = record.content
    out['chunk_id'] = None  # the predecessor is reaped — no live index chunk
    out.update(_record_labels(record, now=now))
    return out


def _to_head(store: Any, record: MemoryRecord) -> MemoryRecord:
    """Climb the supersession chain FORWARD to the active head.

    A retrieved item can be any chain member: the facet/memory surfaces return
    active heads, but the timeline returns superseded records directly. Follow
    ``superseded_by`` until it is None (the head) so the backward walk always
    reconstructs the FULL chain. Cycle- and depth-guarded; a broken forward link
    leaves ``record`` as the head.
    """
    seen = {record.id}
    cur = record
    for _ in range(_MAX_CHAIN_DEPTH):
        nxt_id = cur.superseded_by
        if not nxt_id or nxt_id in seen:
            return cur
        nxt = store.get(nxt_id)
        if nxt is None:
            return cur
        seen.add(nxt_id)
        cur = nxt
    return cur


def apply_as_of(
    items: list[dict],
    at: datetime,
    store: Any,
    *,
    consent: dict | None = None,
    now: datetime | None = None,
) -> tuple[list[dict], int, int, int]:
    """Rewrite a recall result list to the versions current at ``at``.

    Returns ``(items, substituted, dropped, expanded)``. Corpus rows (no
    ``memory_id``) pass through. For each memory row, climb to the active head
    and resolve the version(s) current at ``at``: the head still current is
    kept; a head superseded since ``at`` is replaced by its at-``at`` predecessor
    in the same slot; a merge whose predecessors coexisted at ``at`` expands into
    one row per co-valid predecessor (extras counted as ``expanded``); a thread
    with nothing valid at ``at`` is dropped. Each thread resolves once — the
    timeline can return several members of it. A memory row whose id cannot be
    loaded is dropped (fail-closed): an unloadable row cannot be time-bounded, so
    it must not be asserted as the belief at ``at`` (a current/pending overlay
    row is exactly this case). Corpus rows (no ``memory_id``) always pass through.

    Store-owned memory is installation-global, including historical versions.
    """
    now = now or utc_now()
    out: list[dict] = []
    seen_heads: set[str] = set()
    substituted = dropped = expanded = 0
    loaded_consent = consent

    def eligible(record: MemoryRecord) -> bool:
        nonlocal loaded_consent
        from daecore.memory.coordinates import Origin
        from daecore.sync.consent import imported_record_is_eligible

        if record.origin is Origin.IMPORTED and loaded_consent is None:
            from daecore.memory.native_import import consent_state

            loaded_consent = consent_state()
        return imported_record_is_eligible(record, loaded_consent)

    for item in items:
        mid = item.get('memory_id')
        if not mid:
            out.append(item)
            continue
        record = store.get(mid)
        if record is None or not eligible(record):
            # Fail-closed: a memory row that can't be loaded can't be
            # time-bounded, so it must not surface as the belief at T. This is
            # what stops a current/pending overlay row (no durable record) from
            # passing through a time-travel read unchanged.
            dropped += 1
            continue
        head = _to_head(store, record)
        if not eligible(head):
            dropped += 1
            continue
        if head.id in seen_heads:
            dropped += 1  # this thread already resolved (e.g. a timeline dup)
            continue
        seen_heads.add(head.id)
        # Dormancy deliberately does NOT filter here: it is a present-time
        # posture, while as_of reconstructs validity at ``at``. A revision
        # that was current at ``at`` but has since gone dormant is still the
        # honest answer to "what was believed then", and reactive recall is
        # lossless across attention states in the first place.
        versions = [
            version
            for version in versions_at(walk_chain(store, head), at)
            if eligible(version)
        ]
        if not versions:
            dropped += 1
            continue
        for k, v in enumerate(versions):
            slot = item if k == 0 else dict(item)
            if v.id == mid:
                out.append(slot)             # head still current at T
            elif k == 0:
                out.append(_substitute(slot, v, now=now))
                substituted += 1
            else:
                out.append(_substitute(slot, v, now=now))
                expanded += 1
    return out, substituted, dropped, expanded


def resolve_history(
    items: list[dict], query: str, at: datetime, store: Any, *,
    limit: int = 20,
    now: datetime | None = None,
) -> tuple[list[dict], int, int, int]:
    """``apply_as_of`` with the candidate set a time-travel read actually needs.

    Resolving only the CURRENT result set is not enough: a query term that lives
    ONLY in a retired version is absent from current results, so it would be
    silently omitted whenever any unrelated active hit is present (a "fallback
    only when the set is empty" gate has the same hole). So every call merges the
    query's matching supersession-chain predecessors into the candidate set
    before resolving.

    Only closed correction revisions are admitted. Admission is relevance-only (no
    content_types stamp gate): the memory channel is membership-monotone like
    the live recall path. ``apply_as_of`` dedupes by thread, so a predecessor
    whose head is already present collapses into it; one whose head is absent is
    what this recovers. Returns ``apply_as_of``'s ``(items, substituted, dropped,
    expanded)``, sliced to ``limit``.

    The candidate scan is UNBOUNDED (``search_memory(limit=None)``): the
    closed-revision filter runs AFTER scoring, so a fetch pre-capped by ``limit``
    would let higher-ranked active records crowd out a weakly-matching superseded
    predecessor before it is ever filtered. The *admitted* predecessor count is
    bounded by ``limit`` instead — the cap that actually matters — so a deep field
    of active noise can never starve a relevant superseded predecessor.

    Historical store memory is installation-global, like the live channel.
    """
    from daecore.memory.search import search_memory

    now = now or utc_now()
    merged = list(items)
    seen = {it.get('memory_id') for it in merged if it.get('memory_id')}
    admitted = 0
    # The scan hunts retired predecessors; only non-current records are
    # admitted below, so it never widens the live surface.
    for h in search_memory(
        store,
        query,
        limit=None,
        include_retired=True,
        now=now,
    ):
        rec = h.record
        if rec.is_current or rec.id in seen:
            continue
        if (rec.metadata or {}).get('_sac_pending_winner'):
            continue
        seen.add(rec.id)
        admitted += 1
        merged.append({
            'channel': 'generated_memory',
            'memory_id': rec.id,
            'text': rec.content,
            'content': rec.content,
            'source': 'generated_memory',
            'linked_memory_ids': list(rec.linked_memory_ids),
            'score': h.score,
            'score_kind': 'lexical_overlap',
            **_record_labels(rec, now=now),
        })
        if admitted >= limit:
            break
    resolved, sub, drop, exp = apply_as_of(merged, at, store, now=now)
    return resolved[:limit], sub, drop, exp
