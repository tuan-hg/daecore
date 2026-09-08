"""Presentation of the fused pass's canonical memory rows.

Functions here call `_get_config`, `_get_searcher`, `_get_model`, and sibling
singletons via a lazy `daecore.server` import so that test-side assignments
like `server._get_config = lambda: ...` patch the live binding visible to
these helpers at call time. Collaborators that tests patch through the
``daecore.server.search`` namespace (``attach_evidence``, ``_resolve_workspace_ids``,
``_workspace_selection_for``) are resolved through the
package at call time for the same reason.
"""
from __future__ import annotations


class _MemoryStoreUnavailable:
    """Sentinel: memory rows were RANKED but the store could not be opened.

    Distinct from ``None`` (nothing projected for the memory channel to rank)
    on purpose: the two used to share ``None``, so a transient store fault was
    reported to the caller as ``no_memory_index_rows`` with a false instruction
    to refresh the index.
    """

    __slots__ = ()

    def __repr__(self) -> str:  # pragma: no cover — debugging aid only
        return '<MEMORY_STORE_UNAVAILABLE>'


MEMORY_STORE_UNAVAILABLE = _MemoryStoreUnavailable()


def _memory_hits_from_rows(rows: list[dict], *, records: dict):
    """Present ranked records retained by the canonical query snapshot.

    Hydration cannot discover new identities, change text, or query live state
    after ranking. A missing record is an internal invariant failure.
    """
    from daecore.memory.search import MemorySearchHit

    hits = []
    rank_metadata = {}
    for row in rows:
        memory_id = row['memory_id']
        record = records[memory_id]
        score = float(row['score'])
        rank_metadata[memory_id] = {
            key: row[key] for key in (
                'fused_rank', 'hybrid_rank', 'rerank_score', 'search_text_id',
                'provenance', 'provenance_count', 'score_kind',
            ) if key in row
        }
        hits.append(MemorySearchHit(record=record, score=score, reasons=[f'hybrid={score:.4f}']))
    return hits, rank_metadata
