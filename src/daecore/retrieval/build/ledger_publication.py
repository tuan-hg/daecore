"""Publish a sealed ledger candidate: hand it what is still due, switch to it, and complete its publication.

A build holds the generation lease through publication. A full build can admit memory writes to the predecessor
until it closes the projection window and reconciles the journal before sealing. No other writer can change
the served index during the build. The candidate can still miss a folder edit after the build last compared it,
and, when its build stopped and was resumed or its sealed candidate waited for a later run, whatever happened to the
files and the served generation meanwhile. The publication owes each such workspace a sweep in the candidate before
the switch, so the debt is in the served generation's own ledger from the moment it is served, and carries the
query-result withdrawals the switch causes. Nothing is left to an interrupted publication but marking it complete.
"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from contextlib import ExitStack, closing
from datetime import datetime
from functools import partial
from pathlib import Path

from daecore import envconf, file_probe
from daecore.config import Config
from daecore.inference import passage_geometry
from daecore.memory.projection_outbox import journal_generation_withdrawals
from daecore.retrieval import sweep
from daecore.retrieval.build import (
    candidate_seal,
    global_build,
    identity,
    loss_checks,
    precommit,
    results,
    served_evidence,
    state,
)
from daecore.retrieval.build.loss_checks import LossNotProven
from daecore.retrieval.build.workspaces import Approval, CandidateWorkspace, check_approval
from daecore.storage.index import connections, file_ledger
from daecore.storage.index import pointer as _pointer
from daecore.storage.index.generations import publication, retention


class CannotPublish(ValueError):
    """The candidate was built from a generation that is no longer the one served, so it is set aside."""


def can_adopt(target, serving, *, finalized: bool) -> bool:
    """A stopped build may reproject newer memories. A sealed one may no longer change its rows."""
    handoff = state.read_ledger_handoff(target)
    present = served_evidence.served_state(serving)
    if not finalized:
        record = state.read_ledger_build_record(target)
        rechecked = {key for key, _ in json.loads(record.basis_json)['workspaces']}
        return served_evidence.same_ledger(handoff.fork, present, rechecked=rechecked)
    if not _same_predecessor(handoff, present):
        return False
    # A file can return after an empty publication was withheld. Rebuild from that file instead of
    # repeatedly presenting the same sealed empty candidate to the publication guard.
    if not envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'):
        if handoff.dropped:
            return False
        try:
            _refuse_empty_publication(target, serving, scope=json.loads(handoff.basis_json)['scope'], emptied=handoff.emptied)
        except loss_checks.EmptyRebuildError:
            return False
    return True


def _same_predecessor(handoff, present) -> bool:
    rechecked = {key for key, outcome in handoff.outcomes.items() if outcome in ('settled', 'approved')}
    return (handoff.fork['search_revision'] == present['search_revision']
            and served_evidence.same_ledger(handoff.fork, present, rechecked=rechecked))


def publish_ledger_candidate(root_config: Config, *, candidate_path: Path, target_encryption_key: bytes | None,
                             now: datetime, built: str | None = None, watched_quiet: Iterable[str] = (),
                             precommit_validator: Callable[[Path], None] | None = None,
                             after_switch: Callable[[dict, dict], None] | None = None,
                             approved: Iterable[tuple[CandidateWorkspace,
                                                      Approval]] = ()) -> dict:
    """Publish the sealed ledger candidate at ``candidate_path`` in place of the served generation. The caller holds
    the generation lease and the authority to replace the served generation.

    ``built`` is the id of the build this run sealed the candidate with, and ``watched_quiet`` the workspaces the
    caller watched without seeing a change from before that build compared their folders until now. Every other
    workspace the candidate holds is owed a sweep, and every one of them when an earlier run sealed the candidate or
    its build was resumed. A candidate whose build dropped what it could not see is published only with
    ``DAECORE_ALLOW_EMPTY_REBUILD=1`` set again, and one that would leave nothing where the served generation holds
    passages or memories is refused unless that is set. A candidate built by setup or ``add`` is published only
    with ``approved``, each approved workspace with the approval its build applied, and only while each still
    describes its workspace (``ApprovalStale``). Just before the switch, the caller may veto publication and the
    build's semantic inputs and configuration are rechecked. A configuration change returns
    ``publication_incomplete`` with its reason. On success the result names the generation now served, the
    workspaces owed a sweep, and what was dropped.
    """
    base = Path(root_config.index_path)
    served = global_build.resolve_rebuild_source(base)[0]
    served = served if file_probe.path_exists(served) else None
    allow_loss = bool(envconf.get('DAECORE_ALLOW_EMPTY_REBUILD'))
    approved = tuple(approved)
    with ExitStack() as stack:
        target = stack.enter_context(closing(connections.open_db(candidate_path, encryption_key=target_encryption_key)))
        receipt = candidate_seal.read_finalized_build_receipt(target)
        if receipt is None:
            raise ValueError('only a sealed ledger candidate is published')
        sealed_now = built == receipt.build_id
        if not sealed_now:  # Time has passed since its seal. This run's own candidate was proved by the seal itself.
            candidate_seal.verify_finalized_build_receipt(target, receipt)
        handoff = state.read_ledger_handoff(target)
        basis = json.loads(handoff.basis_json)
        _require_same_inputs(basis, served, approved)
        serving = None if served is None else stack.enter_context(closing(connections.open_db_readonly(
            served, allow_wal=True, metadata_only=True)))
        _require_nothing_lost(target, serving, handoff, basis, allow_loss=allow_loss)
        quiet = frozenset(watched_quiet) if sealed_now and not handoff.resumed else frozenset()
        owed = _hand_over(target, serving, scope=basis['scope'], quiet=quiet, now=now)
    from daecore.testing.crashpoints import crashpoint

    crashpoint('ledger-publication-handed-over')

    withheld = precommit.check(
        candidate_path, precommit.ConfigRevision(**basis['config_revision']), precommit_validator=precommit_validator,
        semantic_contract=(receipt.semantic_contract_sha256, partial(_current_contract, root_config, basis, approved)),
    )
    if withheld is not None:
        return results.publication_result(publication_incomplete=withheld)
    pointer = publication.commit_generation(base, candidate_path, encryption_key=target_encryption_key)
    crashpoint('ledger-publication-switched')
    try:
        _finish(base, pointer.path, target_encryption_key, after_switch, basis, handoff.outcomes)
    except Exception as exc:  # noqa: BLE001 - the switch already happened; recovery finishes this generation
        return results.publication_result(publication_incomplete=f'could not complete the served publication: {exc}',
                                          serving_incomplete=True)
    return results.publication_result(generation=pointer.generation, owed=owed, dropped=handoff.dropped)


def _require_same_inputs(basis: dict, served: Path | None, approved: tuple) -> None:
    """Refuse a candidate built from another served generation, or from other approvals, than it is published with."""
    if basis['predecessor'] != (None if served is None else served.name):
        raise CannotPublish('the candidate was built from a generation that is no longer served')
    if ({workspace.workspace_id: approval.sha256 for workspace, approval in approved} != basis['approved']
            or {ws.workspace_id: ws.approval_root for ws, _ in approved} != basis['approved_roots']):
        raise CannotPublish('the candidate was built from other approvals than the ones it is published by')


def _require_nothing_lost(target, serving, handoff, basis: dict, *, allow_loss: bool) -> None:
    """Refuse a switch that would lose what the served generation took in since the build began. Unless the operator
    allows the loss, refuse one that drops what the build could not see or everything the served generation holds."""
    # Even a file edit whose size and time did not change, or a memory saved meanwhile, is not something a sweep after
    # the switch can find again.
    if not _same_predecessor(handoff, served_evidence.served_state(serving)):
        raise CannotPublish('the served index changed since the candidate was built')
    if handoff.dropped and not allow_loss:
        raise LossNotProven(f'publishing the candidate drops what its build could not see: {", ".join(handoff.dropped)}')
    if not (allow_loss or _restores_memory_alone(basis, serving)):
        _refuse_empty_publication(target, serving, scope=basis['scope'], emptied=handoff.emptied)


def _restores_memory_alone(basis: dict, serving) -> bool:
    """Whether the candidate restores a checkpoint with no documents over an index without any. Such a checkpoint is
    authoritative for memory: it may restore zero memories, but never over a generation that contains documents."""
    if basis['restore'] is None or basis['workspaces']:
        return False
    return serving is None or not serving.execute('SELECT 1 FROM chunks WHERE memory_id IS NULL LIMIT 1').fetchone()


def _current_contract(root_config: Config, basis: dict, approved: tuple):
    """The contract a build of this candidate would have now, once every approval still describes its workspace."""
    for workspace, approval in approved:
        check_approval(workspace, approval)
    bundle = passage_geometry.resolve_staged_embedder_bundle(root_config.embedder_model)
    if bundle is None:
        raise identity.BuildIdentityError('the staged embedder bundle is unavailable at publication')
    geometry = passage_geometry.passage_geometry_for_config(root_config, embedder_bundle_path=bundle)
    return identity.semantic_contract_for_build(
        root_config, encrypted_index=True, resolved_config_sha256=basis['resolved_config_sha256'],
        embedder_bundle_path=bundle, passage_counter_sha256=geometry.counter.identity,
        passage_total_tokens=geometry.max_total_tokens,
    )


def complete_ledger_publication(root_config: Config, *, target_encryption_key: bytes | None = None,
                                after_switch: Callable[[dict, dict], None] | None = None) -> bool:
    """Complete a ledger publication that stopped after its switch, and return whether there was one. The caller
    holds the generation lease. A served generation switched to before its handoff, or whose handoff cannot be read
    or is gone while its receipt still binds one, raises ``BuildStateIntegrityError``: it is not taken for one with
    nothing to finish."""
    current = _pointer.read_pointer(Path(root_config.index_path))
    if current is None:
        return False
    with closing(connections.open_db_readonly(current.path, encryption_key=target_encryption_key,
                                               allow_wal=True, metadata_only=True)) as conn:
        handoff, receipt = unfinished_handoff(conn)
        if handoff is None:
            return False
        basis = json.loads(handoff.basis_json)
        if basis['restore'] is not None:
            raise state.BuildStateIntegrityError('the interrupted checkpoint restore must be recovered by its restore journal')
    with closing(connections.open_db_readonly(current.path, encryption_key=target_encryption_key,
                                               allow_wal=True)) as conn:
        candidate_seal.verify_finalized_build_receipt(conn, receipt)
    _finish(Path(root_config.index_path), current.path, target_encryption_key, after_switch, basis, handoff.outcomes)
    return True


def unfinished_handoff(conn):
    """The handoff a stopped publication still has to complete and the receipt that binds it, or ``(None, None)``."""
    handoff = state.read_ledger_handoff(conn)
    if handoff is None:
        if candidate_seal.read_finalized_build_receipt(conn) is not None:
            raise state.BuildStateIntegrityError('the served generation has lost the handoff its receipt binds')
        return None, None
    if handoff.phase == state.HANDOFF_COMPLETE:
        return None, None
    if handoff.phase != state.HANDOFF_HANDED_OVER:
        raise state.BuildStateIntegrityError('only a handed-over generation completes its publication')
    receipt = candidate_seal.read_finalized_build_receipt(conn)
    if receipt is None:
        raise state.BuildStateIntegrityError('the served handoff has no publication receipt')
    return handoff, receipt


def _hand_over(target, serving, *, scope, quiet: frozenset[str], now: datetime) -> list[str]:
    """In one candidate transaction: owe a sweep in each workspace outside ``quiet`` that owes none yet, carry the
    served generation's pending query-result withdrawals and journal the corpus results the switch withdraws.
    Repeating it after a stop before the switch owes nothing twice. Returns the workspaces newly owed a sweep."""
    target.execute('BEGIN IMMEDIATE')
    try:
        owed = []
        for (workspace_id,) in target.execute(
                'SELECT workspace_id FROM ledger_workspaces WHERE ? IS NULL OR workspace_id=? ORDER BY workspace_id',
                (scope, scope)):
            record = file_ledger.read_workspace(target, workspace_id)
            # A sweep already owed starts after the switch, so it covers whatever changed before.
            if workspace_id in quiet or record.sweep_covered < record.sweep_requested:
                continue
            owed.append(str(workspace_id))
        for workspace_id in owed:
            sweep.record_sweep_owed(target, workspace_id, 'changes the build may not have seen', now)
        journal_generation_withdrawals(target, serving)
        state.record_ledger_handed_over(target)
        target.commit()
    except BaseException:
        target.rollback()
        raise
    target.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    return owed


def _refuse_empty_publication(target, serving, *, scope: str | None, emptied: tuple[str, ...]) -> None:
    """Refuse a candidate that holds nothing where the served generation holds passages or memories. A workspace
    whose files the build read and left out, such as a file over its size limit, may lose its passages."""
    if serving is None:
        return
    if scope is not None:
        if scope not in emptied and _holds_documents(serving, scope) and not _holds_documents(target, scope):
            raise loss_checks.EmptyRebuildError(f'scoped re-index of workspace {scope!r} produced 0 chunks; refusing to wipe it; '
                                             'set DAECORE_ALLOW_EMPTY_REBUILD=1 to publish it')
        return
    if target.execute('SELECT 1 FROM chunks LIMIT 1').fetchone() is not None:
        return
    owners = serving.execute('SELECT DISTINCT workspace_id, memory_id IS NOT NULL FROM chunks').fetchall()
    if all(not memory and str(owner) in emptied for owner, memory in owners):
        return
    raise loss_checks.EmptyRebuildError(
        'the candidate holds nothing while the index it replaces is not empty, refusing to wipe it. Check the '
        'registered workspace folders for moved or emptied repositories. Set DAECORE_ALLOW_EMPTY_REBUILD=1 to '
        'publish it.')


def _holds_documents(conn, workspace_id: str) -> bool:
    return conn.execute('SELECT 1 FROM chunks WHERE workspace_id = ? AND memory_id IS NULL LIMIT 1',
                        (workspace_id,)).fetchone() is not None


def _finish(base, path, encryption_key, after_switch, basis, outcomes):
    retention.prune_generations(base)
    if after_switch is not None:
        after_switch(basis, outcomes)
    _complete(path, encryption_key)


def _complete(path: Path, encryption_key: bytes | None) -> None:
    with closing(connections.open_db(path, encryption_key=encryption_key)) as conn:
        candidate_seal.complete_ledger_handoff(conn)
        conn.commit()
        conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')


__all__ = ['CannotPublish', 'can_adopt', 'complete_ledger_publication', 'publish_ledger_candidate', 'unfinished_handoff']
