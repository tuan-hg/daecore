"""How one file's stored passages change: planned before a write transaction, applied inside it.

Every route that replaces a single file's passages goes through here, so the same bytes give the same rows,
document and withdrawal handoff whichever route wrote them.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from itertools import batched

from daecore.stage_timings import stage
from daecore.storage.index import chunk_projection
from daecore.storage.index.payloads import TEXT_BATCH, payloads
from daecore.storage.index.search_atoms import vectors_for_texts


@dataclass(frozen=True)
class PassageChange:
    """One file's passages as they will be stored, and the difference from what is stored now."""

    workspace_id: str
    source_path: str
    passages: list[dict]
    ids: frozenset[str]
    to_insert: list[dict]
    to_delete: frozenset[str]
    unchanged: frozenset[str]
    document: object | None
    vectors: dict[str, bytes]
    existing: frozenset[str]


@dataclass(frozen=True)
class PlannedChange:
    """One file's passage change before the vectors of its texts that no index holds are known."""

    workspace_id: str
    source_path: str
    passages: list[dict]
    ids: frozenset[str]
    inserted: list[dict]
    existing: frozenset[str]
    document: object | None
    vectors: dict[str, bytes]
    # Inserted passages whose exact text the index does not hold: the model's work.
    missing: list[dict]

    def complete(self, embedded: dict[str, bytes]) -> PassageChange:
        """The change, with the vectors embedded for ``missing`` by passage id."""
        return PassageChange(
            workspace_id=self.workspace_id, source_path=self.source_path, passages=self.passages, ids=self.ids,
            to_insert=self.inserted, to_delete=self.existing - self.ids, unchanged=self.existing & self.ids,
            document=self.document, vectors={**self.vectors, **embedded}, existing=self.existing,
        )


def check_index_contracts(conn, geometry, *, active=None) -> None:
    """Refuse a write into an index whose passage geometry, document rules, keyword rule or embedding identity
    differ."""
    from daecore.inference import profile as execution_profile
    from daecore.retrieval import freshness
    from daecore.storage.index import errors, lexical

    mismatched_contracts = freshness._build_contract_meta_mismatches(conn, geometry)
    if mismatched_contracts:
        raise errors.PassageGeometryMismatchError(
            "index passage geometry or document rules do not match this "
            f"runtime ({mismatched_contracts}); run `daecore refresh --all`"
        )
    if word_fault := lexical.word_rule_fault(conn):
        raise errors.PassageGeometryMismatchError(word_fault)
    compat_fault = execution_profile.embed_compat_mismatch(conn, active=active)
    if compat_fault:
        raise errors.EmbeddingCompatibilityMismatchError(compat_fault)

def stored_passages(conn, source_path: str, workspace_id: str) -> frozenset[str]:
    """The ids of the file's stored passages in this workspace.

    A bare ``WHERE source_path = ?`` would match a sibling workspace's same-relative-path rows.
    """
    return frozenset(str(row[0]) for row in conn.execute(
        "SELECT id FROM chunks WHERE memory_id IS NULL AND source_path = ? AND workspace_id = ?",
        (source_path, workspace_id),
    ))


def plan_change(conn, *, workspace_id: str, source_path: str, passages: list[dict], document,
                embed: Callable[[list[dict]], dict[str, bytes]]) -> PassageChange:
    """Diff the packed passages against the stored ones and embed only new texts, before any write.

    A passage's identity includes its exact text, so a kept passage keeps its text and its vector.
    """
    existing, ids, inserted = _diff(conn, workspace_id, source_path, passages)
    # Embedding runs before the transaction: inference inside it would hold the write lock. A passage whose exact
    # text the index already holds takes that text's vector instead.
    with stage('embedding'):
        planned = _planned(conn, workspace_id, source_path, passages, document, existing, ids, inserted)
        embedded = embed(planned.missing)
    return planned.complete(embedded)


def plan_lookup(conn, *, workspace_id: str, source_path: str, passages: list[dict], document) -> PlannedChange:
    """``plan_change`` up to the model: the diff, and the vector of every inserted passage whose exact text the
    index already holds. ``complete`` adds the model's vectors for the rest."""
    existing, ids, inserted = _diff(conn, workspace_id, source_path, passages)
    with stage('embedding'):
        return _planned(conn, workspace_id, source_path, passages, document, existing, ids, inserted)


def _diff(conn, workspace_id: str, source_path: str, passages: list[dict]):
    existing = stored_passages(conn, source_path, workspace_id)
    ids = [chunk_projection.resolve_chunk_id(chunk, workspace_id=workspace_id) for chunk in passages]
    inserted = [(chunk, chunk_id) for chunk, chunk_id in zip(passages, ids, strict=True) if chunk_id not in existing]
    return existing, ids, inserted


def _planned(conn, workspace_id, source_path, passages, document, existing, ids, inserted) -> PlannedChange:
    found = vectors_for_texts(conn, (chunk['content'] for chunk, _chunk_id in inserted))
    return PlannedChange(
        workspace_id=workspace_id, source_path=source_path, passages=passages, ids=frozenset(ids),
        inserted=[chunk for chunk, _chunk_id in inserted], existing=existing, document=document,
        vectors={chunk_id: found[chunk['content']] for chunk, chunk_id in inserted if chunk['content'] in found},
        missing=[chunk for chunk, _chunk_id in inserted if chunk['content'] not in found],
    )


def apply_change(conn, cur, change: PassageChange) -> int:
    """Write the change inside the caller's transaction; return the epoch its rows were stamped with.

    Deleted passages are handed to the memory owner in the same transaction, which removes delivered links
    later, so store contention cannot turn a committed file update into a failed one.
    """
    from daecore.memory.projection_outbox import enqueue_query_result_withdrawals
    from daecore.storage.index import document_writers

    for chunk_id in change.to_delete:
        cur.execute('DELETE FROM chunks WHERE id = ?', (chunk_id,))
    now_epoch = int(time.time())
    for window in batched(change.to_insert, TEXT_BATCH):
        _prepare_texts(conn, [chunk['content'] for chunk in window])
        for chunk in window:
            chunk_id = chunk_projection.resolve_chunk_id(chunk, workspace_id=change.workspace_id)
            chunk_projection.insert_chunk(conn, chunk=chunk, embedding=change.vectors[chunk_id], now_epoch=now_epoch)
    # The file's document moves with its passages: rewritten when its bytes changed, removed when the file no
    # longer projects any.
    if change.document is not None:
        document_writers.write_document(conn, change.document, (chunk['content'] for chunk in change.passages))
    else:
        document_writers.delete_document(conn, change.workspace_id, change.source_path)
    # An edit elsewhere in the file changes a kept passage's place among the file's passages, and an edit in its
    # section the label input it shares with the section's other passages: its position, dates, input digest and
    # source metadata are refreshed, and it keeps its text and vector.
    projected = {chunk_projection.resolve_chunk_id(chunk, workspace_id=change.workspace_id): chunk
                 for chunk in change.passages}
    for chunk_id in change.unchanged:
        chunk_projection.refresh_chunk_projection(conn, chunk_id, chunk=projected[chunk_id], now_epoch=now_epoch)
    enqueue_query_result_withdrawals(conn, sorted(change.to_delete))
    return now_epoch


def _prepare_texts(conn, texts: list[str]) -> None:
    """Allocate these texts' shared identities in one batch, so binding each passage to its text needs no
    transaction of its own."""
    if texts:
        payloads(conn).prepare_texts(texts)


__all__ = ['PassageChange', 'PlannedChange', 'apply_change', 'check_index_contracts', 'plan_change', 'plan_lookup',
           'stored_passages']
