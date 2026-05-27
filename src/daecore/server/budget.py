"""Session token-budget helper and MCP tool."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SessionBudgetState:
    per_zone_cost_history: dict[str, list[int]] = field(default_factory=dict)
    grounded_ratio_per_zone: dict[str, float] = field(default_factory=dict)


def session_token_budget(
    *,
    session_id: str = "unknown",
    context_window_tokens: int = 128_000,
    estimated_used_tokens: int = 0,
    state: SessionBudgetState | None = None,
) -> dict[str, Any]:
    remaining = max(0, int(context_window_tokens) - int(estimated_used_tokens))
    suggested = _suggested_max_results(remaining)
    budget_state = state or SessionBudgetState()
    return {
        "schema_version": "1.0",
        "session_id": session_id,
        "estimated_used_tokens": int(estimated_used_tokens),
        "estimated_remaining_tokens": remaining,
        "per_zone_cost_history": dict(budget_state.per_zone_cost_history),
        "grounded_ratio_per_zone": dict(budget_state.grounded_ratio_per_zone),
        "suggested_max_results": suggested,
        "rationale": (
            "Lower max_results as remaining context shrinks; keep retrieval "
            "wide enough for source diversity while preserving working room."
        ),
    }


def _suggested_max_results(remaining_tokens: int) -> int:
    if remaining_tokens >= 80_000:
        return 20
    if remaining_tokens >= 40_000:
        return 13
    if remaining_tokens >= 20_000:
        return 8
    if remaining_tokens >= 8_000:
        return 5
    return 3


__all__ = ["SessionBudgetState", "session_token_budget"]
