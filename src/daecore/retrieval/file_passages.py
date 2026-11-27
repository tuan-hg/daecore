"""How one file's stored passages change: planned before a write transaction, applied inside it.

Every route that replaces a single file's passages goes through here, so the same bytes give the same rows,
document and withdrawal handoff whichever route wrote them.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from itertools import batched

from daecore.retrieval.build import source as build_source
from daecore.stage_timings import stage
from daecore.storage.index import chunk_projection
from daecore.storage.index.payloads import TEXT_BATCH, payloads
from daecore.storage.index.search_atoms import exact_text_sha256, vectors_for_texts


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
    # Kept passages whose exact text changed: a passage's identity leaves out part of the text its parse gives it.
    retexted: frozenset[str]
    stale_parent_ids: frozenset[str]
    overflow_parents: list[dict]
    document: object | None
    vectors: dict[str, bytes]
    existing: frozenset[str]


def check_index_contracts(conn, geometry, *, active=None) -> None:
    """Refuse a write into an index whose passage geometry, document rules or embedding identity differ."""
    from daecore.inference import profile as execution_profile
    from daecore.retrieval import freshness
    from daecore.storage.index import errors

    mismatched_contracts = freshness._build_contract_meta_mismatches(conn, geometry)
    if mismatched_contracts:
        raise errors.PassageGeometryMismatchError(
            "index passage geometry or document rules do not match this "
            f"runtime ({mismatched_contracts}); run `daecore refresh --all`"
        )
    compat_fault = execution_profile.embed_compat_mismatch(conn, active=active)
    if compat_fault:
        raise errors.EmbeddingCompatibilityMismatchError(compat_fault)

def stored_passages(conn, source_path: str, workspace_id: str) -> tuple[dict[str, str], frozenset[str]]:
    """The file's stored passages in this workspace, each with the digest of the exact text it carries, and its
    overflow parent ids.

    A bare ``WHERE source_path = ?`` would match a sibling workspace's same-relative-path rows.
    """
    rows = conn.execute(
        "SELECT id, content_ref FROM chunks WHERE memory_id IS NULL AND source_path = ? AND workspace_id = ?",
        (source_path, workspace_id),
    ).fetchall()
    parents = conn.execute(
        "SELECT id FROM chunk_parents WHERE source_path = ? AND workspace_id = ?",
        (source_path, workspace_id),
    ).fetchall()
    return {str(row[0]): str(row[1]) for row in rows}, frozenset(str(row[0]) for row in parents)


def project_source_chunks(config, source, chunks: list[dict], *, corpus, workspace_id: str, git_state=None,
                          date_cache=None) -> None:
    """Prepare one file's canonical inputs and dates, then stamp its workspace and project it, in place.

    A caller reading many files shares ``git_state`` and ``date_cache`` across them.
    """
    build_source.prepare_corpus_chunks(config, chunks, git_state=git_state, date_cache=date_cache)
    for chunk in chunks:
        chunk["workspace_id"] = workspace_id
    corpus.projector.project_source(chunks, source)


def project_file(config, source, canonical_chunks: list[dict], *, corpus, geometry, workspace_id: str,
                 parse_outcome, git_state=None, fitted=None) -> tuple[list[dict], list[dict], object | None]:
    """Prepare canonical inputs and dates, then project and cut passages; return them with the file's document.

    A caller reading many files shares ``git_state``.
    """
    project_source_chunks(config, source, canonical_chunks, corpus=corpus, workspace_id=workspace_id,
                          git_state=git_state)
    if geometry is None:
        raise AssertionError("projected source has no passage geometry")
    document = corpus.document(workspace_id=workspace_id, outcome=parse_outcome, chunks=canonical_chunks)
    if not canonical_chunks:
        return [], [], document
    with stage('packing'):
        projection = geometry.project(canonical_chunks, fitted=fitted)
    return projection.passages, projection.overflow_parents, document


def plan_change(conn, *, workspace_id: str, source_path: str, passages: list[dict], overflow_parents: list[dict],
                document, embed: Callable[[list[dict]], dict[str, bytes]]) -> PassageChange:
    """Diff the projected passages against the stored ones and embed only new texts, before any write."""
    stored, existing_parents = stored_passages(conn, source_path, workspace_id)
    existing = frozenset(stored)
    ids = [chunk_projection.resolve_chunk_id(chunk, workspace_id=workspace_id) for chunk in passages]
    new_parents = {str(parent.get("id") or parent.get("parent_id") or "") for parent in overflow_parents}
    if "" in new_parents:
        raise ValueError("overflow parent requires a stable parent id")
    inserted = [(chunk, chunk_id) for chunk, chunk_id in zip(passages, ids, strict=True) if chunk_id not in stored]
    # A vector belongs to an exact text, so a kept passage whose text changed needs its new text's vector too.
    retexted = [(chunk, chunk_id) for chunk, chunk_id in zip(passages, ids, strict=True)
                if chunk_id in stored and exact_text_sha256(chunk['content']) != stored[chunk_id]]
    needing = inserted + retexted
    # Embedding runs before the transaction: inference inside it would hold the write lock. A passage whose exact
    # text the index already holds takes that text's vector instead.
    with stage('embedding'):
        held = vectors_for_texts(conn, (chunk['content'] for chunk, _chunk_id in needing))
        vectors = {chunk_id: held[chunk['content']] for chunk, chunk_id in needing if chunk['content'] in held}
        vectors.update(embed([chunk for chunk, _chunk_id in needing if chunk['content'] not in held]))
    return PassageChange(
        workspace_id=workspace_id, source_path=source_path, passages=passages, ids=frozenset(ids),
        to_insert=[chunk for chunk, _chunk_id in inserted], to_delete=existing - set(ids),
        unchanged=existing & set(ids), retexted=frozenset(chunk_id for _chunk, chunk_id in retexted),
        stale_parent_ids=existing_parents - new_parents, overflow_parents=overflow_parents, document=document,
        vectors=vectors, existing=existing,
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
    for parent_id in change.stale_parent_ids:
        cur.execute("DELETE FROM chunk_parents WHERE id = ?", (parent_id,))
    for parent in change.overflow_parents:
        chunk_projection.stage_chunk_parent(conn, chunk=parent, now_epoch=now_epoch)
    for window in batched(change.to_insert, TEXT_BATCH):
        _prepare_texts(conn, [chunk['content'] for chunk in window])
        for chunk in window:
            chunk_id = chunk_projection.resolve_chunk_id(chunk, workspace_id=change.workspace_id)
            chunk_projection.insert_chunk(conn, chunk=chunk, embedding=change.vectors[chunk_id], now_epoch=now_epoch)
    # The file's document moves with its passages: rewritten when its bytes changed, removed when the file no
    # longer projects any.
    if change.document is not None:
        document_writers.write_document(conn, change.document)
    else:
        document_writers.delete_document(conn, change.workspace_id, change.source_path)
    # An edited fragment changes the input of its whole logical group, including passages whose identity did not
    # change: their dates, input digests and source metadata are refreshed. A kept passage keeps its vector unless
    # its exact text changed, when it takes its new text's vector.
    projected = {chunk_projection.resolve_chunk_id(chunk, workspace_id=change.workspace_id): chunk
                 for chunk in change.passages}
    for window in batched(change.unchanged, TEXT_BATCH):
        _prepare_texts(conn, [projected[chunk_id]['content'] for chunk_id in window if chunk_id in change.retexted])
        for chunk_id in window:
            chunk_projection.refresh_chunk_projection(
                conn, chunk_id, chunk=projected[chunk_id], now_epoch=now_epoch,
                embedding=change.vectors[chunk_id] if chunk_id in change.retexted else None)
    enqueue_query_result_withdrawals(conn, sorted(change.to_delete))
    return now_epoch


def _prepare_texts(conn, texts: list[str]) -> None:
    """Allocate these texts' shared identities in one batch, so binding each passage to its text needs no
    transaction of its own."""
    if texts:
        payloads(conn).prepare_texts(texts)


__all__ = ['PassageChange', 'apply_change', 'check_index_contracts', 'plan_change', 'project_file',
           'project_source_chunks', 'stored_passages']
