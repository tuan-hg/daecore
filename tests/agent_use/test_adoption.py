from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from daecore.agent_use.adoption import (
    EVENT_SCHEMA_VERSION,
    FINGERPRINT_VERSION,
    LEDGER_SCHEMA_VERSION,
    POLICY_VERSION,
    AdoptionEvent,
    AdoptionLedgerIntegrityError,
    fingerprint_session_id,
    read_adoption_rows,
    read_adoption_summary,
    record_adoption_event,
)
from daecore.security.keys import derive_adoption_key

KEY = b"k" * 32


def _event(
    *,
    raw_session_id: str = "session-raw-1",
    ended_at: str = "2026-07-20T18:00:00Z",
    history_calls: int = 1,
    without_context: int = 0,
    context_before_material_action: bool | None = True,
) -> AdoptionEvent:
    return AdoptionEvent.from_mapping(
        {
            "schema_version": EVENT_SCHEMA_VERSION,
            "policy_version": POLICY_VERSION,
            "host_adapter": "claude-code",
            "raw_session_id": raw_session_id,
            "started_at": "2026-07-20T17:00:00Z",
            "ended_at": ended_at,
            "substantive": True,
            "brief_calls": 1,
            "history_calls": history_calls,
            "decision_calls": 0,
            "constraint_calls": 1,
            "mechanism_calls": 2,
            "procedure_calls": 0,
            "risk_calls": 1,
            "timeline_calls": 0,
            "memory_recall_calls": 1,
            "remember_calls": 0,
            "annotate_calls": 1,
            "supersede_calls": 0,
            "merge_calls": 0,
            "revert_calls": 0,
            "first_daecore_context_call_before_first_material_action": context_before_material_action,
            "lifecycle_action_with_prior_daecore_context_call_count": 1,
            "lifecycle_action_without_prior_daecore_context_call_count": without_context,
            "finding_codes": [],
        }
    )


def test_session_fingerprint_is_versioned_keyed_and_content_free() -> None:
    first = fingerprint_session_id("claude-code", "session-raw-1", KEY)
    assert first == fingerprint_session_id("claude-code", "session-raw-1", KEY)
    assert first != fingerprint_session_id("claude-code", "session-raw-1", b"z" * 32)
    assert first != fingerprint_session_id("cursor", "session-raw-1", KEY)
    assert len(first) == 64
    assert "session-raw-1" not in first


def test_adoption_key_has_its_own_stable_cryptographic_domain() -> None:
    master = b"m" * 32
    derived = derive_adoption_key(master)
    assert len(derived) == 32
    assert derived == derive_adoption_key(master)
    assert derived != master


def test_repeated_stop_upserts_one_logical_session(tmp_path: Path) -> None:
    first = record_adoption_event(_event(), fingerprint_key=KEY, home_root=tmp_path)
    second = record_adoption_event(_event(), fingerprint_key=KEY, home_root=tmp_path)
    advanced = record_adoption_event(
        _event(ended_at="2026-07-20T18:05:00Z", history_calls=2),
        fingerprint_key=KEY,
        home_root=tmp_path,
    )

    assert first.disposition == "inserted"
    # "unchanged" holds only for a byte-identical resubmit; the Stop hook stamps
    # a fresh ended_at every event, so in production this branch is effectively
    # always "updated" -- pinned by the next test.
    assert second.disposition == "unchanged"
    assert advanced.disposition == "updated"
    rows = read_adoption_rows(tmp_path / "adoption-ledger.jsonl", fingerprint_key=KEY)
    assert len(rows) == 1
    assert rows[0].history_calls == 2
    assert rows[0].ended_at == "2026-07-20T18:05:00.000000Z"
    ledger_text = (tmp_path / "adoption-ledger.jsonl").read_text(encoding="utf-8")
    assert "session-raw-1" not in ledger_text


def test_resubmit_with_only_advanced_timestamp_is_updated_not_unchanged(
    tmp_path: Path,
) -> None:
    # Pins the ended_at-folding quirk: _merge_rows folds ended_at=max(...) into
    # the row that record_adoption_event compares with == to decide disposition.
    # A resubmit with IDENTICAL counters but an advanced ended_at (exactly what
    # the Stop hook produces on every event) is therefore "updated", never
    # "unchanged" -- so "unchanged" is effectively unreachable in production.
    record_adoption_event(
        _event(ended_at="2026-07-20T18:00:00Z"),
        fingerprint_key=KEY,
        home_root=tmp_path,
    )
    resubmit = record_adoption_event(
        _event(ended_at="2026-07-20T18:00:01Z"),
        fingerprint_key=KEY,
        home_root=tmp_path,
    )

    assert resubmit.disposition == "updated"


def test_same_second_fractional_timestamp_advances_in_chronological_order(
    tmp_path: Path,
) -> None:
    record_adoption_event(
        _event(ended_at="2026-07-20T18:00:00Z"),
        fingerprint_key=KEY,
        home_root=tmp_path,
    )
    record_adoption_event(
        _event(ended_at="2026-07-20T18:00:00.500Z", history_calls=2),
        fingerprint_key=KEY,
        home_root=tmp_path,
    )

    row = read_adoption_rows(
        tmp_path / "adoption-ledger.jsonl", fingerprint_key=KEY
    )[0]
    assert row.ended_at == "2026-07-20T18:00:00.500000Z"
    assert row.history_calls == 2


def test_late_cumulative_snapshot_cannot_rewrite_a_missed_first_context_call(
    tmp_path: Path,
) -> None:
    record_adoption_event(
        _event(context_before_material_action=False),
        fingerprint_key=KEY,
        home_root=tmp_path,
    )
    record_adoption_event(
        _event(
            ended_at="2026-07-20T18:05:00Z",
            history_calls=2,
            context_before_material_action=True,
        ),
        fingerprint_key=KEY,
        home_root=tmp_path,
    )

    row = read_adoption_rows(
        tmp_path / "adoption-ledger.jsonl", fingerprint_key=KEY
    )[0]
    assert row.first_daecore_context_call_before_first_material_action is False


def test_legacy_snapshots_reduce_to_one_v2_row_and_leave_encrypted_recovery(
    tmp_path: Path,
) -> None:
    legacy = tmp_path / "adoption-ledger.jsonl"
    legacy.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {
                    "session_id": "legacy-session",
                    "ts": "2026-07-20T17:00:00Z",
                    "total_tool_calls": 12,
                    "edits": 3,
                    "recall_calls": 1,
                    "remember_calls": 0,
                    "brief_calls": 1,
                },
                {
                    "session_id": "legacy-session",
                    "ts": "2026-07-20T17:05:00Z",
                    "total_tool_calls": 15,
                    "edits": 4,
                    "recall_calls": 2,
                    "remember_calls": 1,
                    "brief_calls": 1,
                },
            )
        )
        + "\n",
        encoding="utf-8",
    )

    record_adoption_event(_event(raw_session_id="new-session"), fingerprint_key=KEY, home_root=tmp_path)

    rows = read_adoption_rows(legacy, fingerprint_key=KEY)
    assert len(rows) == 2
    legacy_rows = [row for row in rows if row.host_adapter == "claude-code-legacy"]
    assert len(legacy_rows) == 1
    assert legacy_rows[0].remember_calls == 1
    assert legacy_rows[0].ended_at == "2026-07-20T17:05:00.000000Z"
    recovery = tmp_path / "adoption-ledger.v1-recovery.enc"
    assert recovery.exists()
    assert b"legacy-session" not in recovery.read_bytes()
    assert "legacy-session" not in legacy.read_text(encoding="utf-8")


def test_malformed_live_ledger_refuses_without_rewriting(tmp_path: Path) -> None:
    ledger = tmp_path / "adoption-ledger.jsonl"
    original = b'{"schema_version":2}\nnot-json\n'
    ledger.write_bytes(original)

    with pytest.raises(AdoptionLedgerIntegrityError):
        record_adoption_event(_event(), fingerprint_key=KEY, home_root=tmp_path)

    assert ledger.read_bytes() == original


def test_retention_keeps_most_recent_distinct_sessions(tmp_path: Path) -> None:
    for i in range(205):
        record_adoption_event(
            _event(
                raw_session_id=f"session-{i}",
                ended_at=f"2026-07-20T18:{i // 60:02d}:{i % 60:02d}Z",
            ),
            fingerprint_key=KEY,
            home_root=tmp_path,
        )

    rows = read_adoption_rows(tmp_path / "adoption-ledger.jsonl", fingerprint_key=KEY)
    assert len(rows) == 200
    hashes = {row.session_id_hash for row in rows}
    for i in range(5):
        assert fingerprint_session_id("claude-code", f"session-{i}", KEY) not in hashes


def test_summary_reports_context_coverage_not_write_quota(tmp_path: Path) -> None:
    record_adoption_event(_event(), fingerprint_key=KEY, home_root=tmp_path)
    record_adoption_event(
        _event(raw_session_id="session-2", without_context=1),
        fingerprint_key=KEY,
        home_root=tmp_path,
    )

    summary = read_adoption_summary(tmp_path / "adoption-ledger.jsonl", fingerprint_key=KEY)
    assert summary.distinct_sessions == 2
    assert summary.substantive_sessions == 2
    assert summary.sessions_with_context_before_material_action == 2
    assert summary.lifecycle_actions_with_context == 2
    assert summary.lifecycle_actions_without_context == 1
    assert not hasattr(summary, "write_adoption_rate")


def test_v2_rows_carry_frozen_identity_versions(tmp_path: Path) -> None:
    record_adoption_event(_event(), fingerprint_key=KEY, home_root=tmp_path)
    payload = json.loads(
        (tmp_path / "adoption-ledger.jsonl").read_text(encoding="utf-8").strip()
    )
    assert payload["schema_version"] == LEDGER_SCHEMA_VERSION
    assert payload["fingerprint_version"] == FINGERPRINT_VERSION
    assert payload["policy_version"] == POLICY_VERSION


def test_concurrent_writers_preserve_every_distinct_session(tmp_path: Path) -> None:
    def write(index: int) -> None:
        record_adoption_event(
            _event(raw_session_id=f"concurrent-{index}"),
            fingerprint_key=KEY,
            home_root=tmp_path,
            lock_timeout_sec=5.0,
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(24)))

    rows = read_adoption_rows(tmp_path / "adoption-ledger.jsonl", fingerprint_key=KEY)
    assert len(rows) == 24


def test_writer_death_releases_the_os_lock_for_the_next_recorder(tmp_path: Path) -> None:
    lock_path = tmp_path / "adoption-ledger.lock"
    code = (
        "from pathlib import Path\n"
        "from daecore._exclusive_lock import acquire_exclusive\n"
        f"with acquire_exclusive(Path({str(lock_path)!r})):\n"
        " print('locked', flush=True)\n"
        " import time; time.sleep(60)\n"
    )
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")}
    process = subprocess.Popen(
        [sys.executable, "-c", code],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        assert process.stdout is not None
        assert process.stdout.readline().strip() == "locked"
        process.kill()
        process.wait(timeout=10)
        result = record_adoption_event(
            _event(), fingerprint_key=KEY, home_root=tmp_path, lock_timeout_sec=2.0
        )
        assert result.disposition == "inserted"
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
