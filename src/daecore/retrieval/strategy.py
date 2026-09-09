"""Daecore index-strategy reporting.

Only ``tier1_cached_bulk`` is shipped: a single-process, batched indexer
with content-hash inference reuse and exact vector retrieval. No current
evidence proves a universal chunk-count ceiling or preselects its successor.
The dense LRU retains at most 1 GiB (about 344k unique 768-dimensional vectors);
larger sequential scans can miss on every block. That is a known cache limit,
not proof of acceptable latency at larger corpus sizes.

The 100k workload is an evidence target, not a capability boundary. The scale
gate measures exact-dense and end-to-end latency, space, RAM/VRAM, ingestion,
and interrupted-build reuse against an operator-registered budget. An
approximate index, partitioning scheme, parallel inference path, or another
replacement opens only after those measurements identify the failing stage.

Until another strategy ships, this selector reports the strategy that will
actually run at every corpus size. It must not make ``reports stats`` fail at
an arbitrary unmeasured threshold or claim an unimplemented backend wins.
"""

from __future__ import annotations

from dataclasses import dataclass

TIER1_SCALE_PROBE_CHUNKS = 100_000
"""Canonical synthetic workload size for the future scale gate."""

INDEX_STRATEGIES = ('tier1_cached_bulk',)


@dataclass(frozen=True)
class IndexScaleAssessment:
    """Operator posture for the exact-scan evidence boundary."""

    status: str
    notice: str | None


def assess_index_scale(chunk_count: int) -> IndexScaleAssessment:
    """Surface missing scale evidence without inventing a capacity failure."""
    if chunk_count < TIER1_SCALE_PROBE_CHUNKS:
        return IndexScaleAssessment('within_probe_range', None)
    return IndexScaleAssessment(
        'evidence_required',
        'Exact scan latency and space are not validated at this corpus size; '
        'bank the registered 100k scale probe before treating this posture as '
        'operationally supported.',
    )


def select_index_strategy(chunk_count: int) -> str:
    """Return the only strategy that is currently implemented."""
    return 'tier1_cached_bulk'


def describe_strategy(strategy: str) -> str:
    """Human-readable one-liner about the named strategy."""
    return {
        'tier1_cached_bulk': (
            "single-process indexer; batched in-process inference; content-hash "
            "reuse; exact vector retrieval. Capacity and successor choice "
            "remain measurement-gated."
        ),
    }.get(strategy, '<unknown strategy>')
