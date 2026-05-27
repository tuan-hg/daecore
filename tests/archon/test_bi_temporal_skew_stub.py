from __future__ import annotations

from datetime import UTC, datetime


def test_bi_temporal_skew_stub_flags_operator_review():
    from daecore.archon.reconcilers.bi_temporal_skew_stub import reconcile_bi_temporal_skew

    payload = reconcile_bi_temporal_skew(
        {
            "id": "mem_1",
            "valid_at": "2026-05-20T00:00:00Z",
            "observed_at": "2026-05-26T00:00:00Z",
        }
    )

    assert payload["status"] == "operator_review"
    assert payload["signal"] == "bi_temporal_skew_detected"


def test_bi_temporal_skew_stub_noops_without_skew():
    from daecore.archon.reconcilers.bi_temporal_skew_stub import reconcile_bi_temporal_skew

    payload = reconcile_bi_temporal_skew(
        {
            "id": "mem_1",
            "valid_at": datetime(2026, 5, 26, tzinfo=UTC).isoformat(),
            "observed_at": datetime(2026, 5, 20, tzinfo=UTC).isoformat(),
        }
    )

    assert payload["status"] == "no_action"
