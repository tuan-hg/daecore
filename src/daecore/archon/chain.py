"""SHA hash chain over Archon's audit streams.

Implements the tamper-evidence layer for ``meta.enc.archon_global`` and
each project's ``store.enc.archon_per_project``. Each row carries a
``prev_hash`` (the hash of the previous row in the same stream) and a
``row_hash`` (sha256 over the canonical payload concatenated with the
prev_hash). A daemon-side walker re-derives the chain on demand and
flags any divergence as a breach signal.

Streams are independent: the global chain at ``meta.enc.archon_global``
and each project's per-project chain are distinct hash chains. Chain
anchor reset records live in ``meta.enc.chain_anchors`` and legitimize
an explicit operator-initiated chain segmentation — post-forget,
post-restore, post-breach-acknowledge.

The chain genesis row (one per stream) carries ``prev_hash =
GENESIS_PREV_HASH`` so the walker has a known anchor.

Composition: this module is purely the hash protocol + walker. The
DecisionLog is what calls into it before record(); the Breach module
consumes it for the validate-recall gate; the Transparency module
consumes it for segment-boundary Merkle proofs.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

GENESIS_PREV_HASH = '0' * 64
"""Anchor for every stream's first row.

All-zero 64-char hex string makes the genesis row uniquely identifiable
(any subsequent row's prev_hash is a sha256 digest of real content; the
all-zero literal is reserved for genesis).
"""


class ChainBreakError(RuntimeError):
    """Raised by :func:`validate_chain` on hash mismatch.

    The exception carries the offending row index + the expected hash +
    the actual hash so the breach module can render a precise operator
    message and route ``breach_chain_break`` to doctor.
    """

    def __init__(
        self,
        message: str,
        *,
        stream: str,
        row_index: int,
        expected: str,
        actual: str,
    ) -> None:
        super().__init__(message)
        self.stream = stream
        self.row_index = row_index
        self.expected = expected
        self.actual = actual


def compute_row_hash(prev_hash: str, payload: dict[str, Any]) -> str:
    """Compute the canonical hash for one chain row.

    Deterministic over canonical-JSON payload + prev_hash; same inputs
    always yield the same digest.
    """
    if not isinstance(prev_hash, str) or len(prev_hash) != 64:
        raise ValueError(
            f'prev_hash must be a 64-char hex sha256 digest; got {prev_hash!r}'
        )
    canonical = json.dumps(payload, sort_keys=True, separators=(',', ':'))
    h = hashlib.sha256()
    h.update(prev_hash.encode('ascii'))
    h.update(b'|')
    h.update(canonical.encode('utf-8'))
    return h.hexdigest()


@dataclass(frozen=True, slots=True)
class ChainRow:
    """Normalized view of one chain row for walker consumption.

    Both ``archon_global`` and ``archon_per_project`` rows project into
    this shape via the readers below — keeps the walker independent of
    which stream it's validating.
    """

    row_index: int
    decision_id: str | None
    timestamp: str
    prev_hash: str
    row_hash: str
    payload: dict[str, Any]


class _MetaStoreProtocol(Protocol):
    def read_archon_global(
        self,
        *,
        since: str | None = None,
        kind: str | None = None,
        correlation_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]: ...


class _ProjectBackendProtocol(Protocol):
    def read_archon_per_project(
        self,
        *,
        since: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]: ...


def read_global_chain(meta_store: _MetaStoreProtocol) -> list[ChainRow]:
    """Read the global chain from ``meta.enc.archon_global`` in order."""
    rows = meta_store.read_archon_global()
    out: list[ChainRow] = []
    for idx, row in enumerate(rows):
        out.append(ChainRow(
            row_index=idx,
            decision_id=row.get('decision_id'),
            timestamp=row.get('timestamp') or '',
            prev_hash=row.get('prev_hash') or '',
            row_hash=row.get('row_hash') or '',
            payload=row.get('payload') or {},
        ))
    return out


_PROJECT_ROW_NON_PAYLOAD_KEYS: frozenset[str] = frozenset({
    '_archon_meta',
    'kind',
})
"""Keys the per-project read-side spread adds that aren't in the original
``decision.to_payload()``.

``_archon_meta`` is the chain-bookkeeping sub-dict. ``kind`` is a column
the SQL row spread adds (``read_archon_per_project`` merges
``{timestamp, kind, **payload}``); the original payload doesn't carry
``kind`` because the writer extracts ``decision.action`` into the column.
Both must be stripped before recomputing the canonical chain hash so
the read-side and write-side payloads agree.
"""


def read_project_chain(backend: _ProjectBackendProtocol) -> list[ChainRow]:
    """Read one project's chain from ``store.enc.archon_per_project`` in order.

    The per-project storage flattens ``_archon_meta`` into the row spread
    on read; this helper repacks the chain fields into the canonical
    :class:`ChainRow` view.
    """
    rows = backend.read_archon_per_project()
    out: list[ChainRow] = []
    for idx, row in enumerate(rows):
        meta = row.get('_archon_meta') or {}
        # Reconstruct the original payload that was passed to
        # compute_row_hash() at write time. The SQL row's spread adds
        # `kind` (a column) and `_archon_meta` (chain bookkeeping); the
        # original `decision.to_payload()` had neither, so both must be
        # excluded for the recomputed hash to match the stored one.
        payload = {
            k: v for k, v in row.items()
            if k not in _PROJECT_ROW_NON_PAYLOAD_KEYS
        }
        out.append(ChainRow(
            row_index=idx,
            decision_id=meta.get('decision_id'),
            timestamp=row.get('timestamp') or '',
            prev_hash=meta.get('prev_hash') or '',
            row_hash=meta.get('row_hash') or '',
            payload=payload,
        ))
    return out


def validate_chain(
    rows: Sequence[ChainRow],
    *,
    stream: str = 'archon_global',
    genesis_prev_hash: str = GENESIS_PREV_HASH,
) -> None:
    """Walk the chain and raise :class:`ChainBreakError` on any divergence.

    Validation rules:
      - Row 0 (genesis) must have ``prev_hash == genesis_prev_hash``.
      - For every row, ``row_hash`` must equal
        ``compute_row_hash(prev_hash, payload)``.
      - Row N+1's ``prev_hash`` must equal Row N's ``row_hash``.

    Empty streams pass silently — no rows means no chain to break.
    Rows lacking a ``row_hash`` (legacy / pre-chain rows) are treated as
    fatal break candidates only when a prior row in the same stream HAS
    a row_hash; pure pre-chain streams (every row hash empty) pass with
    a warning indicator captured in a follow-up release.
    """
    if not rows:
        return
    if all(not r.row_hash for r in rows):
        return
    prev = genesis_prev_hash
    for idx, row in enumerate(rows):
        if not row.row_hash:
            raise ChainBreakError(
                f'{stream}: row {idx} has no row_hash but prior rows do; '
                f'unhashed-row appended to hashed chain',
                stream=stream,
                row_index=idx,
                expected='<non-empty hex digest>',
                actual=row.row_hash,
            )
        if row.prev_hash != prev:
            raise ChainBreakError(
                f'{stream}: row {idx} prev_hash {row.prev_hash!r} does not '
                f'match prior row_hash {prev!r}',
                stream=stream,
                row_index=idx,
                expected=prev,
                actual=row.prev_hash,
            )
        expected = compute_row_hash(prev, row.payload)
        if row.row_hash != expected:
            raise ChainBreakError(
                f'{stream}: row {idx} row_hash {row.row_hash!r} does not '
                f'match computed {expected!r}; payload was tampered or '
                f'serialization diverged',
                stream=stream,
                row_index=idx,
                expected=expected,
                actual=row.row_hash,
            )
        prev = row.row_hash


def latest_row_hash(
    rows: Sequence[ChainRow],
    *,
    genesis_prev_hash: str = GENESIS_PREV_HASH,
) -> str:
    """Return the most-recent row_hash (or genesis_prev_hash for empty streams).

    Used by the next-write site to populate ``prev_hash`` on the row it's
    about to append.
    """
    if not rows:
        return genesis_prev_hash
    return rows[-1].row_hash or genesis_prev_hash


def chain_anchor_walk(
    rows: Iterable[ChainRow],
    anchors: Iterable[dict[str, Any]],
) -> list[tuple[str, list[ChainRow]]]:
    """Split a stream into segments at every chain_anchor reset.

    Returns a list of ``(segment_id, segment_rows)`` tuples. An
    operator-anchored reset (post-restore, post-forget-recover,
    post-breach-acknowledge) writes a ``chain_anchor`` record whose
    ``new_segment_id`` is the label for the post-reset rows; the
    pre-reset rows belong to ``prev_segment_id``.

    The walker matches each anchor to the row whose ``decision_id``
    references it (the anchor's ``new_segment_id`` field), and uses that
    row as the segment boundary.
    """
    rows_list = list(rows)
    anchor_list = sorted(anchors, key=lambda a: a.get('timestamp') or '')
    if not anchor_list:
        return [('seg-001', rows_list)] if rows_list else []
    segments: list[tuple[str, list[ChainRow]]] = []
    current_segment_id = 'seg-001'
    current_rows: list[ChainRow] = []
    anchor_timestamps = [(a.get('timestamp') or '', a.get('new_segment_id') or '') for a in anchor_list]
    next_anchor_idx = 0
    for row in rows_list:
        while (
            next_anchor_idx < len(anchor_timestamps)
            and anchor_timestamps[next_anchor_idx][0] <= row.timestamp
        ):
            if current_rows:
                segments.append((current_segment_id, current_rows))
            current_segment_id = anchor_timestamps[next_anchor_idx][1] or f'seg-{next_anchor_idx + 2:03d}'
            current_rows = []
            next_anchor_idx += 1
        current_rows.append(row)
    if current_rows:
        segments.append((current_segment_id, current_rows))
    return segments


__all__ = [
    'ChainBreakError',
    'ChainRow',
    'GENESIS_PREV_HASH',
    'chain_anchor_walk',
    'compute_row_hash',
    'latest_row_hash',
    'read_global_chain',
    'read_project_chain',
    'validate_chain',
]
