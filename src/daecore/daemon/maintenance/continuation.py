"""Journal-lineage continuation adapter for idempotent offline operations."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any

from daecore.daemon.maintenance.identity import (
    capture_installation_identity,
    jsonl_store_identity_snapshot,
)
from daecore.daemon.maintenance.verification import installation_identity_sha256

# Journal kinds whose interrupted partial state is a valid, servable store
# state: every mutation step is idempotent (rerunning the verb converges), or
# the mutation commits through a crash-safe backend journal/transaction. When
# no backend journal is pending, the journal-proven continuation after a
# dead-owner crash is roll-forward onto the CURRENT durable state: reopen
# under the attested identity, then converge by rerunning the named verb.
# When a sealed backend journal IS pending, the durable files may be torn
# between the journaled multi-file replaces (records already at the target,
# events/edges still at the predecessor), so the continuation REPLAYS the
# journal under the fence before reopening — the store never serves the torn
# state. The daemon is stopped and admission is barred while the maintenance
# manifest exists, so the attested evidence stays stable across the
# adjudicate -> apply -> finalize reinspections the recovery contract
# requires: the journal bytes are the sealed artifact, apply replays without
# clearing, and finalize discards the journal after verification began.
_CONTINUATION_REASONS: dict[str, str] = {
    'classifier-restamp-v1': (
        'the classifier restamp is idempotent per record, so the interrupted '
        'partial state is servable; rerun `daecore memory reclassify --all` '
        'to converge the remaining records'
    ),
    'encrypted-index-cutover-v1': (
        'index cutover steps are idempotent and the serving pointer flips '
        'atomically; rerun `daecore store encrypt-index --no-dry-run` to '
        'converge'
    ),
    'plaintext-cleanup-v1': (
        'plaintext cleanup deletions are idempotent; rerun '
        '`daecore store encrypt --confirm-cleanup` to finish removing '
        'residue'
    ),
    'content-id-rekey-v1': (
        'the content rekey commits through a crash-safe journal; the '
        'interrupted store is already at its committed state — rerun '
        '`daecore store rekey --apply` to converge remaining work'
    ),
    'portable-jsonl-import-v1': (
        'the portable import commits through a crash-safe journaled replace; '
        'the interrupted store is already at its committed state — rerun '
        '`daecore store import` if the import did not complete'
    ),
    'forget-snapshot-recovery-v1': (
        'the forget-snapshot restore commits atomically on the encrypted '
        'backend and through a crash-safe journal on JSONL; rerun '
        '`daecore store recover --from <snapshot>` if the restore did not '
        'complete'
    ),
}

_REPLAY_REASONS: dict[str, str] = {
    'content-id-rekey-v1': (
        'a sealed content-rekey journal holds the full committed target '
        'state; replaying it under the fence converges records, events, and '
        'edges before the store reopens'
    ),
    'portable-jsonl-import-v1': (
        'a sealed import journal holds the full committed target state; '
        'replaying it under the fence converges records, events, and edges '
        'before the store reopens'
    ),
    'forget-snapshot-recovery-v1': (
        'a sealed restore journal holds the full committed target state; '
        'replaying it under the fence converges records, events, and edges '
        'before the store reopens'
    ),
}


def _open_store_for_journal(config: Any, *, recovery_ro: bool):
    from daecore.memory.store import MemoryStore

    return MemoryStore(config, create=False, recovery_ro=recovery_ro)


def _pending_journal_bytes(config: Any) -> bytes | None:
    """Raw sealed backend journal, or None (absent store, encrypted backend,
    no journal). Absence of evidence routes to the attest-current plan."""
    try:
        store = _open_store_for_journal(config, recovery_ro=True)
    except Exception:
        return None
    try:
        reader = getattr(store.backend, 'pending_rekey_journal_bytes', None)
        return reader() if callable(reader) else None
    finally:
        store.close()


def _parse_journal(journal_bytes: bytes) -> dict[str, str] | None:
    """The journal's target texts, or None when the bytes are not a
    replayable journal (mirrors the backend's own corrupt-journal policy:
    files are in a consistent pre-replace state, so attest-current stands)."""
    try:
        journal = json.loads(journal_bytes.decode('utf-8'))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(journal, dict):
        return None
    if not all(isinstance(journal.get(k), str) for k in ('records', 'edges')):
        return None
    if 'events' in journal and not isinstance(journal['events'], str):
        return None
    return journal


def _journal_target_identity(config: Any, journal: dict[str, str]):
    """Identity the installation will present once the journal is replayed.

    Writes the journal's target texts into a shadow directory and captures
    the store portion through the same code path reopen verification uses,
    so semantic-vs-raw degradation stays in exact parity. The index, config,
    and runtime portions come from the live capture: the replay touches only
    the three store files, and the fence keeps everything else stable.
    """
    current = capture_installation_identity(config)
    with tempfile.TemporaryDirectory(prefix='daecore-replay-') as shadow_root:
        shadow = Path(shadow_root) / 'memory'
        shadow.mkdir()
        (shadow / 'records.jsonl').write_text(
            journal['records'], encoding='utf-8',
        )
        (shadow / 'edges.jsonl').write_text(journal['edges'], encoding='utf-8')
        if 'events' in journal:
            (shadow / 'events.jsonl').write_text(
                journal['events'], encoding='utf-8',
            )
        else:
            # The replay leaves the live events log untouched; mirror its
            # exact bytes so the shadow capture sees the post-replay state.
            store = _open_store_for_journal(config, recovery_ro=True)
            try:
                events_path = getattr(store.backend, 'events_path', None)
            finally:
                store.close()
            if isinstance(events_path, Path) and events_path.exists():
                shutil.copy2(events_path, shadow / 'events.jsonl')
        target_store = jsonl_store_identity_snapshot(shadow)
    return replace(
        current,
        store_semantic_sha256=target_store.semantic_sha256,
        store_schema_version=target_store.schema_version,
        store_record_count=target_store.record_count,
        projection_outbox_count=target_store.projection_outbox_count,
        projection_outbox_max_seq=target_store.projection_outbox_max_seq,
    )


def pending_replay_journal_exists(config: Any, journal_kind: str) -> bool:
    """Whether a sealed, replayable backend journal is pending for this kind.

    Adjudication consults this BEFORE its identity short-circuits: an
    identity that matches the frozen state only proves no file replace
    landed — a durable journal is stronger evidence that the operation
    reached its commit point. Reopening on the identity match alone would
    orphan the journal in a serving store, and the operation's next rerun
    would replay the stale target over everything written since.
    """
    if journal_kind not in _REPLAY_REASONS:
        return False
    journal_bytes = _pending_journal_bytes(config)
    if journal_bytes is None:
        return False
    return _parse_journal(journal_bytes) is not None


class _JournaledContinuationAdapter:
    """Attest the durable committed state as the one proven continuation."""

    @staticmethod
    def inspect(config: Any, request):
        from daecore.operations.recovery import (
            OperationRecoveryError,
            OperationRecoveryPlan,
        )

        reason = _CONTINUATION_REASONS.get(request.journal_kind)
        if reason is None:
            raise OperationRecoveryError(
                'continuation recovery lineage is invalid'
            )
        journal_bytes = _pending_journal_bytes(config)
        journal = (
            _parse_journal(journal_bytes) if journal_bytes is not None else None
        )
        if journal is not None:
            replay_reason = _REPLAY_REASONS.get(request.journal_kind)
            if replay_reason is None:
                raise OperationRecoveryError(
                    'a sealed store journal is pending for an operation whose '
                    'continuation does not replay journals'
                )
            try:
                identity = _journal_target_identity(config, journal)
            except Exception as exc:
                raise OperationRecoveryError(
                    'continuation recovery could not derive the journal '
                    f'target identity: {exc}'
                ) from exc
            return OperationRecoveryPlan(
                request=request,
                disposition='roll_forward',
                resume_phase='cutover',
                expected_identity_sha256=installation_identity_sha256(identity),
                artifact_sha256=hashlib.sha256(journal_bytes).hexdigest(),
                reason=replay_reason,
            )
        try:
            identity = capture_installation_identity(config)
        except Exception as exc:
            raise OperationRecoveryError(
                'continuation recovery could not capture the installation '
                f'identity: {exc}'
            ) from exc
        lineage = {
            'schema_version': 1,
            'operation_type': request.operation_type,
            'journal_kind': request.journal_kind,
            'journal_id': request.journal_id,
            'continuation': 'idempotent-rerun',
        }
        artifact_sha256 = hashlib.sha256(json.dumps(
            lineage,
            sort_keys=True,
            separators=(',', ':'),
            ensure_ascii=True,
        ).encode('ascii')).hexdigest()
        return OperationRecoveryPlan(
            request=request,
            disposition='roll_forward',
            resume_phase='cutover',
            expected_identity_sha256=installation_identity_sha256(identity),
            artifact_sha256=artifact_sha256,
            reason=reason,
        )

    @staticmethod
    def apply(config: Any, plan, *, operation_context) -> None:
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery import OperationRecoveryError

        if operation_context.descriptor.operation_type != plan.request.operation_type:
            raise OperationRecoveryError(
                'continuation recovery context belongs to another operation'
            )
        if plan.reason not in _REPLAY_REASONS.values():
            # Attest-current plan: the durable state IS the continuation and
            # nothing is mutated. The pre-apply reinspection already proved no
            # journal appeared since adjudication (a journal would change the
            # sealed artifact hash).
            return
        try:
            operation_context.require(Authority.CANONICAL_STORE, Effect.REPLACE)
            store = _open_store_for_journal(config, recovery_ro=False)
            try:
                backend = store.backend
                journal_bytes = backend.pending_rekey_journal_bytes()
                if (
                    journal_bytes is None
                    or hashlib.sha256(journal_bytes).hexdigest()
                    != plan.artifact_sha256
                ):
                    raise OperationRecoveryError(
                        'the sealed store journal changed after adjudication'
                    )
                with store._locked():
                    # Replay WITHOUT clearing: the journal is the sealed
                    # evidence finalize re-validates. Re-applying the same
                    # journal converges to the same state, so a crash between
                    # apply and finalize re-enters here safely.
                    backend.recover_pending_rekey(clear_journal=False)
            finally:
                store.close()
        except (OperationAuthorityError, OSError, RuntimeError) as exc:
            raise OperationRecoveryError(
                f'continuation journal replay could not be applied: {exc}'
            ) from exc

    @staticmethod
    def finalize(config: Any, plan, *, operation_context) -> None:
        from daecore.operations.contract import Authority, Effect
        from daecore.operations.errors import OperationAuthorityError
        from daecore.operations.recovery import OperationRecoveryError

        if plan.reason not in _REPLAY_REASONS.values():
            # Nothing operation-owned to destroy; there was no journal.
            return None
        try:
            operation_context.require(
                Authority.RECOVERY_ARTIFACT, Effect.DESTROY,
            )
            store = _open_store_for_journal(config, recovery_ro=False)
            try:
                backend = store.backend
                journal_bytes = backend.pending_rekey_journal_bytes()
                if journal_bytes is None:
                    return None
                if (
                    hashlib.sha256(journal_bytes).hexdigest()
                    != plan.artifact_sha256
                ):
                    raise OperationRecoveryError(
                        'the sealed store journal changed before finalize'
                    )
                with store._locked():
                    backend.discard_pending_rekey()
            finally:
                store.close()
        except (OperationAuthorityError, OSError, RuntimeError) as exc:
            raise OperationRecoveryError(
                f'continuation journal could not be finalized: {exc}'
            ) from exc
        return None


JOURNALED_CONTINUATION_RECOVERY_ADAPTER = _JournaledContinuationAdapter()


__all__ = [
    'JOURNALED_CONTINUATION_RECOVERY_ADAPTER',
    'pending_replay_journal_exists',
]
