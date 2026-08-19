from __future__ import annotations

import dataclasses
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from daecore.agent_use.binding import (
    BIND_REQUEST_SCHEMA_VERSION,
    POLICY_ID,
    RECEIPT_SCHEMA_VERSION,
    BindSnapshot,
    ConversationBindRequest,
    ConversationContextReceipt,
    ReceiptOrientationRef,
    ReceiptStateBusyError,
    ReceiptStateIntegrityError,
    bind_conversation,
    conversation_handoff_token,
    fingerprint_host_session,
    prepare_receipt_identity,
    read_receipts,
    record_conversation_handoff,
)

KEY = b"k" * 32


def _request(
    *,
    raw_session_id: str = "host-session-secret",
    host: str = "claude-code",
    event_kind: str = "session_start",
) -> ConversationBindRequest:
    return ConversationBindRequest.from_mapping(
        {
            "schema_version": BIND_REQUEST_SCHEMA_VERSION,
            # Track the shipped policy id rather than a literal: the bind
            # contract is 'the adapter speaks the policy this build owns',
            # and a version bump must not silently read as a rejection
            # test. The mismatch case is pinned separately below.
            "policy_id": POLICY_ID,
            "host_adapter_id": host,
            "host_version": "2.1.216",
            "adapter_contract_version": "1",
            "raw_host_session_id": raw_session_id,
            "event_kind": event_kind,
            "request_cwd": "C:\\projects\\daecore",
            "declared_delivery_capabilities": ["session_seed_context"],
            "created_at": "2026-07-21T12:00:00Z",
        }
    )


def _snapshot(
    *,
    workspace_ref: str = "ws-daecore",
    served_generation: int = 1,
    generation_token: str = "gen-1",
    digest: str = "a" * 64,
    orientation_refs: tuple[ReceiptOrientationRef, ...] = (
        ReceiptOrientationRef("memory:m1", "r1"),
        ReceiptOrientationRef("corpus:c1", "g1"),
    ),
    captured_at: str = "2026-07-21T12:00:00Z",
) -> BindSnapshot:
    return BindSnapshot(
        workspace_ref=workspace_ref,
        served_generation=served_generation,
        generation_token=generation_token,
        orientation_refs=orientation_refs,
        orientation_digest=digest,
        delivery_mode="additional_context",
        degradation_codes=(),
        captured_at=captured_at,
    )


def test_request_schema_is_strict_and_raw_identity_is_never_exposed() -> None:
    payload = _request().__dict__ | {"unexpected": True}
    with pytest.raises(ReceiptStateIntegrityError, match="fields"):
        ConversationBindRequest.from_mapping(payload)

    digest = fingerprint_host_session("claude-code", "secret", KEY)
    assert digest != "secret"
    assert len(digest) == 64


def test_a_foreign_policy_id_is_refused_rather_than_bound() -> None:
    # An adapter written against a different policy generation may believe
    # different things about routing, write authority, and what a receipt
    # implies. Binding it anyway would hand it a receipt that vouches for an
    # orientation contract it does not implement.
    payload = _request().__dict__ | {"policy_id": "agent-use.v0"}
    with pytest.raises(ReceiptStateIntegrityError, match="policy"):
        ConversationBindRequest.from_mapping(payload)


def test_receipt_reference_roundtrip_is_unambiguous() -> None:
    ref = ReceiptOrientationRef(
        "memory:item@host", "2026-07-21T11:00:00+00:00"
    )
    assert ReceiptOrientationRef.from_mapping(ref.as_mapping()) == ref


def test_fresh_bind_persists_content_free_receipt_without_raw_identity_or_path(
    tmp_path: Path,
) -> None:
    result = bind_conversation(
        _request(),
        _snapshot(),
        fingerprint_key=KEY,
        home_root=tmp_path,
        observed_at="2026-07-21T12:00:01Z",
    )

    assert result.status == "fresh"
    assert result.receipt.receipt_schema_version == RECEIPT_SCHEMA_VERSION
    durable = (tmp_path / "conversation-receipts.jsonl").read_text(encoding="utf-8")
    assert "host-session-secret" not in durable
    assert "C:\\\\projects\\\\daecore" not in durable
    assert "memory body" not in durable
    assert result.receipt.session_fingerprint in durable


def test_same_conversation_reuses_receipt_and_workspace_is_part_of_the_key(
    tmp_path: Path,
) -> None:
    first = bind_conversation(
        _request(), _snapshot(), fingerprint_key=KEY, home_root=tmp_path,
        observed_at="2026-07-21T12:00:01Z",
    )
    resumed = bind_conversation(
        _request(event_kind="resume"), _snapshot(), fingerprint_key=KEY,
        home_root=tmp_path, observed_at="2026-07-21T12:00:02Z",
    )
    other_workspace = bind_conversation(
        _request(), _snapshot(workspace_ref="ws-other"), fingerprint_key=KEY,
        home_root=tmp_path, observed_at="2026-07-21T12:00:03Z",
    )

    assert resumed.status == "reused"
    assert resumed.receipt.receipt_id == first.receipt.receipt_id
    assert other_workspace.receipt.receipt_id != first.receipt.receipt_id
    assert len(read_receipts(tmp_path / "conversation-receipts.jsonl")) == 2


def test_receipt_identity_can_be_prepared_before_capsule_rendering(tmp_path: Path) -> None:
    prepared = prepare_receipt_identity(
        _request(), workspace_ref="ws-daecore", fingerprint_key=KEY
    )
    result = bind_conversation(
        _request(), _snapshot(), fingerprint_key=KEY, home_root=tmp_path,
        observed_at="2026-07-21T12:00:01Z",
    )

    assert prepared.receipt_id == result.receipt.receipt_id
    assert prepared.session_fingerprint == result.receipt.session_fingerprint


def test_handoff_is_acknowledged_separately_from_composition(tmp_path: Path) -> None:
    result = bind_conversation(
        _request(), _snapshot(), fingerprint_key=KEY, home_root=tmp_path,
        observed_at="2026-07-21T12:00:01Z",
    )
    assert result.receipt.handoff_attempt_count == 0
    token = conversation_handoff_token(
        result.receipt.receipt_id,
        result.receipt.orientation_digest,
        result.receipt.host_adapter_id,
        KEY,
    )

    handed_off = record_conversation_handoff(
        receipt_id=result.receipt.receipt_id,
        orientation_digest=result.receipt.orientation_digest,
        host_adapter_id=result.receipt.host_adapter_id,
        handoff_status="handed_off",
        handoff_token=token,
        fingerprint_key=KEY,
        home_root=tmp_path,
        observed_at="2026-07-21T12:00:02Z",
    )
    failed = record_conversation_handoff(
        receipt_id=result.receipt.receipt_id,
        orientation_digest=result.receipt.orientation_digest,
        host_adapter_id=result.receipt.host_adapter_id,
        handoff_status="failed",
        handoff_token=token,
        fingerprint_key=KEY,
        home_root=tmp_path,
        observed_at="2026-07-21T12:00:03Z",
    )

    assert handed_off.handoff_attempt_count == 1
    assert handed_off.handed_off_count == 1
    assert failed.handoff_attempt_count == 2
    assert failed.handed_off_count == 1
    assert failed.last_handoff_status == "failed"
    with pytest.raises(ReceiptStateIntegrityError, match="token does not match"):
        record_conversation_handoff(
            receipt_id=result.receipt.receipt_id,
            orientation_digest=result.receipt.orientation_digest,
            host_adapter_id=result.receipt.host_adapter_id,
            handoff_status="handed_off",
            handoff_token="0" * 64,
            fingerprint_key=KEY,
            home_root=tmp_path,
            observed_at="2026-07-21T12:00:04Z",
        )


def test_generation_or_selected_revision_change_refreshes_same_receipt(
    tmp_path: Path,
) -> None:
    first = bind_conversation(
        _request(), _snapshot(), fingerprint_key=KEY, home_root=tmp_path,
        observed_at="2026-07-21T12:00:01Z",
    )
    generation_change = bind_conversation(
        _request(event_kind="resume"),
        BindSnapshot(
            **{
                **_snapshot(digest="b" * 64, captured_at="2026-07-21T12:00:02Z").__dict__,
                "served_generation": 2,
                "generation_token": "gen-2",
            }
        ),
        fingerprint_key=KEY,
        home_root=tmp_path,
        observed_at="2026-07-21T12:00:02Z",
    )
    selected_revision_change = bind_conversation(
        _request(event_kind="compaction_reentry"),
        _snapshot(
            served_generation=2,
            generation_token="gen-2",
            digest="c" * 64,
            orientation_refs=(
                ReceiptOrientationRef("memory:m1", "r2"),
                ReceiptOrientationRef("corpus:c1", "g2"),
            ),
            captured_at="2026-07-21T12:00:03Z",
        ),
        fingerprint_key=KEY,
        home_root=tmp_path,
        observed_at="2026-07-21T12:00:03Z",
    )

    assert generation_change.status == "refreshed"
    assert selected_revision_change.status == "refreshed"
    assert generation_change.receipt.receipt_id == first.receipt.receipt_id
    assert selected_revision_change.receipt.receipt_id == first.receipt.receipt_id
    assert len(read_receipts(tmp_path / "conversation-receipts.jsonl")) == 1


def test_concurrent_first_bind_materializes_one_logical_receipt(tmp_path: Path) -> None:
    def bind_once(_index: int):
        return bind_conversation(
            _request(), _snapshot(), fingerprint_key=KEY, home_root=tmp_path,
            observed_at="2026-07-21T12:00:01Z",
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(bind_once, range(16)))

    assert len({result.receipt.receipt_id for result in results}) == 1
    assert len(read_receipts(tmp_path / "conversation-receipts.jsonl")) == 1


def test_receipt_state_retains_latest_200_deterministically(tmp_path: Path) -> None:
    for index in range(205):
        bind_conversation(
            _request(raw_session_id=f"session-{index}"),
            _snapshot(),
            fingerprint_key=KEY,
            home_root=tmp_path,
            observed_at=f"2026-07-21T12:{index // 60:02d}:{index % 60:02d}Z",
        )

    rows = read_receipts(tmp_path / "conversation-receipts.jsonl")
    assert len(rows) == 200
    evicted = fingerprint_host_session("claude-code", "session-0", KEY)
    retained = fingerprint_host_session("claude-code", "session-204", KEY)
    assert evicted not in {row.session_fingerprint for row in rows}
    assert retained in {row.session_fingerprint for row in rows}


def test_out_of_order_retry_cannot_move_last_seen_backwards(tmp_path: Path) -> None:
    bind_conversation(
        _request(), _snapshot(), fingerprint_key=KEY, home_root=tmp_path,
        observed_at="2026-07-21T12:00:05Z",
    )
    retry = bind_conversation(
        _request(event_kind="resume"), _snapshot(), fingerprint_key=KEY,
        home_root=tmp_path, observed_at="2026-07-21T12:00:01Z",
    )

    assert retry.receipt.last_seen_at == "2026-07-21T12:00:05.000000Z"


def test_older_changed_snapshot_cannot_overwrite_newer_receipt(tmp_path: Path) -> None:
    newer = bind_conversation(
        _request(),
        _snapshot(
            served_generation=8,
            generation_token="gen-8",
            digest="8" * 64,
            orientation_refs=(
                ReceiptOrientationRef("memory:m1", "r8"),
                ReceiptOrientationRef("corpus:c1", "g8"),
            ),
            captured_at="2026-07-21T12:00:10Z",
        ),
        fingerprint_key=KEY,
        home_root=tmp_path,
        observed_at="2026-07-21T12:00:11Z",
    )

    delayed = bind_conversation(
        _request(event_kind="resume"),
        _snapshot(
            served_generation=7,
            generation_token="gen-7",
            digest="7" * 64,
            orientation_refs=(
                ReceiptOrientationRef("memory:m1", "r7"),
                ReceiptOrientationRef("corpus:c1", "g7"),
            ),
            captured_at="2026-07-21T12:00:05Z",
        ),
        fingerprint_key=KEY,
        home_root=tmp_path,
        observed_at="2026-07-21T12:00:12Z",
    )

    assert delayed.snapshot_accepted is False
    assert delayed.receipt.receipt_id == newer.receipt.receipt_id
    assert delayed.receipt.served_generation == 8
    assert delayed.receipt.orientation_digest == "8" * 64
    persisted = read_receipts(tmp_path / "conversation-receipts.jsonl")
    assert len(persisted) == 1
    assert persisted[0].served_generation == 8


def test_older_identical_retry_cannot_weaken_later_stale_snapshot_guard(
    tmp_path: Path,
) -> None:
    current = _snapshot(
        served_generation=8,
        generation_token="gen-8",
        digest="8" * 64,
        orientation_refs=(ReceiptOrientationRef("corpus:c1", "g8"),),
        captured_at="2026-07-21T12:00:10Z",
    )
    bind_conversation(
        _request(), current, fingerprint_key=KEY, home_root=tmp_path,
        observed_at="2026-07-21T12:00:11Z",
    )
    identical_but_older = dataclasses.replace(
        current, captured_at="2026-07-21T12:00:05Z"
    )
    reused = bind_conversation(
        _request(event_kind="resume"), identical_but_older,
        fingerprint_key=KEY, home_root=tmp_path,
        observed_at="2026-07-21T12:00:12Z",
    )

    assert reused.receipt.snapshot_captured_at == "2026-07-21T12:00:10.000000Z"

    stale_changed = _snapshot(
        served_generation=7,
        generation_token="gen-7",
        digest="7" * 64,
        orientation_refs=(ReceiptOrientationRef("corpus:c1", "g7"),),
        captured_at="2026-07-21T12:00:08Z",
    )
    refused = bind_conversation(
        _request(event_kind="resume"), stale_changed,
        fingerprint_key=KEY, home_root=tmp_path,
        observed_at="2026-07-21T12:00:13Z",
    )

    assert refused.snapshot_accepted is False
    assert refused.receipt.served_generation == 8
    assert refused.receipt.orientation_digest == "8" * 64


def test_corrupt_state_fails_closed_without_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "conversation-receipts.jsonl"
    path.write_text('{"not":"a receipt"}\n', encoding="utf-8")

    with pytest.raises(ReceiptStateIntegrityError):
        bind_conversation(
            _request(), _snapshot(), fingerprint_key=KEY, home_root=tmp_path,
            observed_at="2026-07-21T12:00:01Z",
        )

    assert json.loads(path.read_text(encoding="utf-8"))["not"] == "a receipt"


def test_a_prior_policy_generation_row_is_skipped_not_poisonous(
    tmp_path: Path,
) -> None:
    # An upgrade leaves rows stamped with the previous policy behind. The
    # logical key includes policy_id, so such a row can never be matched or
    # reused — but raising on it would make one line permanently unreadable
    # state, and nothing prunes it. It is skipped, and retention drops it.
    path = tmp_path / "conversation-receipts.jsonl"
    stale = dataclasses.asdict(
        bind_conversation(
            _request(), _snapshot(), fingerprint_key=KEY, home_root=tmp_path,
            observed_at="2026-07-21T12:00:01Z",
        ).receipt
    ) | {"policy_id": "agent-use.v0"}
    path.write_text(json.dumps(stale) + "\n", encoding="utf-8")

    assert read_receipts(path) == []

    result = bind_conversation(
        _request(), _snapshot(), fingerprint_key=KEY, home_root=tmp_path,
        observed_at="2026-07-21T12:00:02Z",
    )
    assert result.status == "fresh"
    assert [row.policy_id for row in read_receipts(path)] == [POLICY_ID]


def test_receipt_row_rejects_unknown_fields() -> None:
    with pytest.raises(ReceiptStateIntegrityError, match="fields"):
        ConversationContextReceipt.from_mapping({"unexpected": True})


def test_busy_state_is_typed(monkeypatch, tmp_path: Path) -> None:
    from daecore.agent_use import binding

    def _busy(_path):
        raise binding.LockHeldError("held")

    monkeypatch.setattr(binding, "acquire_exclusive", _busy)
    with pytest.raises(ReceiptStateBusyError):
        bind_conversation(
            _request(), _snapshot(), fingerprint_key=KEY, home_root=tmp_path,
            observed_at="2026-07-21T12:00:01Z", lock_timeout_sec=0,
        )
