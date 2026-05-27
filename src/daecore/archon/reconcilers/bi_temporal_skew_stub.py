"""Rule-based bi-temporal skew reconciler stub."""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Any


def reconcile_bi_temporal_skew(record: dict[str, Any]) -> dict[str, Any]:
    valid_at = _parse_time(record.get("valid_at"))
    observed_at = _parse_time(record.get("observed_at"))
    if valid_at is None or observed_at is None or valid_at >= observed_at:
        return {
            "schema_version": "1.0",
            "record_id": record.get("id"),
            "signal": "bi_temporal_skew_detected",
            "status": "no_action",
            "reason": "no valid_at < observed_at skew",
        }
    return {
        "schema_version": "1.0",
        "record_id": record.get("id"),
        "signal": "bi_temporal_skew_detected",
        "status": "operator_review",
        "reason": "valid_at predates observed_at; automated reconciliation deferred",
    }


def _parse_time(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


__all__ = ["reconcile_bi_temporal_skew"]
