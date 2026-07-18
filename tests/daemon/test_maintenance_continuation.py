"""Continuation adapter drills: pending backend journals replay under the fence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from daecore.daemon.maintenance.continuation import (
    JOURNALED_CONTINUATION_RECOVERY_ADAPTER as ADAPTER,
)
from daecore.daemon.maintenance.continuation import pending_replay_journal_exists
from daecore.daemon.maintenance.identity import capture_installation_identity
from daecore.daemon.maintenance.verification import installation_identity_sha256
from daecore.memory.jsonl_backend import JsonlBackend
from daecore.operations.context import current_operation_context
from daecore.operations.recovery import (
    OperationRecoveryError,
    OperationRecoveryRequest,
)

_OLD_RECORD = {'id': 'legacy-1', 'created_at': '2026-01-01T00:00:00Z'}
_NEW_RECORD = {'id': 'content-1', 'created_at': '2026-01-01T00:00:00Z'}
_OLD_EVENT = {'record_id': 'legacy-1', 'kind': 'created'}
_NEW_EVENT = {'record_id': 'content-1', 'kind': 'created'}
_OLD_EDGE = {'id': 'edge-1', 'src': 'legacy-1', 'created_at': '2026-01-01T00:00:00Z'}
_NEW_EDGE = {'id': 'edge-1', 'src': 'content-1', 'created_at': '2026-01-01T00:00:00Z'}


def _line(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True) + '\n'


def _request(operation_type: str = 'daecore.cli.store.rekey.apply'):
    return OperationRecoveryRequest(
        operation_type=operation_type,
        journal_kind='content-id-rekey-v1',
        journal_id='rekey-1',
        manifest_hash='a' * 64,
        manifest_phase='cutover',
        frozen_identity_sha256='b' * 64,
    )


@pytest.fixture
def torn_store(tmp_path: Path):
    """A JSONL store crashed between the journaled multi-file replaces:
    records already at the rekey target, events/edges still legacy, and the
    sealed journal holding the full target state."""
    memory_dir = tmp_path / 'memory'
    memory_dir.mkdir()
    (memory_dir / 'records.jsonl').write_text(
        _line(_NEW_RECORD), encoding='utf-8',
    )
    (memory_dir / 'events.jsonl').write_text(_line(_OLD_EVENT), encoding='utf-8')
    (memory_dir / 'edges.jsonl').write_text(_line(_OLD_EDGE), encoding='utf-8')
    journal = {
        'records': _line(_NEW_RECORD),
        'events': _line(_NEW_EVENT),
        'edges': _line(_NEW_EDGE),
    }
    backend = JsonlBackend(SimpleNamespace(memory_root=memory_dir))
    journal_path = backend.rekey_journal_path
    journal_path.write_text(json.dumps(journal, sort_keys=True), encoding='utf-8')
    return SimpleNamespace(memory_root=memory_dir), memory_dir, journal_path


class ContinuationReplayTests:
    def test_pending_journal_replays_before_reopen_and_finalize_clears(
        self,
        offline_store_replacement_authority: None,
        torn_store,
    ) -> None:
        config, memory_dir, journal_path = torn_store
        context = current_operation_context()
        request = _request()

        plan = ADAPTER.inspect(config, request)
        assert plan.disposition == 'roll_forward'
        assert plan.artifact_sha256 == hashlib.sha256(
            journal_path.read_bytes()
        ).hexdigest()

        # Evidence must be stable across the framework's reinspections.
        again = ADAPTER.inspect(config, request)
        assert again.evidence_sha256 == plan.evidence_sha256

        ADAPTER.apply(config, plan, operation_context=context)
        assert json.loads(
            (memory_dir / 'events.jsonl').read_text(encoding='utf-8')
        ) == _NEW_EVENT
        assert json.loads(
            (memory_dir / 'edges.jsonl').read_text(encoding='utf-8')
        ) == _NEW_EDGE
        # The journal is the sealed evidence: apply must NOT clear it.
        assert journal_path.exists()

        # Pre-finalize reinspection still derives the identical plan.
        post_apply = ADAPTER.inspect(config, request)
        assert post_apply.evidence_sha256 == plan.evidence_sha256

        ADAPTER.finalize(config, plan, operation_context=context)
        assert not journal_path.exists()

        # Reopen-verification parity: the live identity now matches the plan.
        live = installation_identity_sha256(
            capture_installation_identity(config)
        )
        assert live == plan.expected_identity_sha256

    def test_apply_replays_are_idempotent_across_a_crash_retry(
        self,
        offline_store_replacement_authority: None,
        torn_store,
    ) -> None:
        config, memory_dir, journal_path = torn_store
        context = current_operation_context()
        plan = ADAPTER.inspect(config, _request())

        ADAPTER.apply(config, plan, operation_context=context)
        first = (memory_dir / 'events.jsonl').read_bytes()
        ADAPTER.apply(config, plan, operation_context=context)
        assert (memory_dir / 'events.jsonl').read_bytes() == first
        assert journal_path.exists()

    def test_apply_refuses_a_journal_changed_after_adjudication(
        self,
        offline_store_replacement_authority: None,
        torn_store,
    ) -> None:
        config, memory_dir, journal_path = torn_store
        context = current_operation_context()
        plan = ADAPTER.inspect(config, _request())

        tampered = {'records': _line(_OLD_RECORD), 'edges': ''}
        journal_path.write_text(json.dumps(tampered), encoding='utf-8')

        with pytest.raises(OperationRecoveryError, match='changed after'):
            ADAPTER.apply(config, plan, operation_context=context)
        # The tampered journal and the store were left untouched.
        assert json.loads(
            (memory_dir / 'events.jsonl').read_text(encoding='utf-8')
        ) == _OLD_EVENT

    def test_pending_replay_probe_matches_only_sealed_replayable_journals(
        self,
        offline_store_replacement_authority: None,
        torn_store,
    ) -> None:
        config, _memory_dir, journal_path = torn_store

        assert pending_replay_journal_exists(config, 'content-id-rekey-v1')
        # Kinds without a replay contract never claim the journal.
        assert not pending_replay_journal_exists(
            config, 'classifier-restamp-v1',
        )

        journal_path.write_bytes(b'{not-json')
        assert not pending_replay_journal_exists(config, 'content-id-rekey-v1')

        journal_path.unlink()
        assert not pending_replay_journal_exists(config, 'content-id-rekey-v1')

    def test_no_journal_attests_the_current_state_without_mutation(
        self,
        offline_store_replacement_authority: None,
        torn_store,
    ) -> None:
        config, memory_dir, journal_path = torn_store
        journal_path.unlink()
        context = current_operation_context()
        before = (memory_dir / 'events.jsonl').read_bytes()

        plan = ADAPTER.inspect(config, _request())
        assert plan.expected_identity_sha256 == installation_identity_sha256(
            capture_installation_identity(config)
        )
        ADAPTER.apply(config, plan, operation_context=context)
        ADAPTER.finalize(config, plan, operation_context=context)
        assert (memory_dir / 'events.jsonl').read_bytes() == before
