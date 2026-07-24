"""Current structural and pacing contract for the Salience gate."""
from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

from daecore.salience.candidate import SalienceCandidate
from daecore.salience.gate import GateConfig, _content_hash, apply_gate
from daecore.salience.situation import SituationVector
from daecore.salience.stats import SessionState


def _corpus(
    candidate_id: str = "c1",
    *,
    content: str = "Use the transactional ledger path.",
    score: float = 0.9,
    corpus_state: str = "live",
    content_type: str = "constraint",
) -> SalienceCandidate:
    return SalienceCandidate(
        id=candidate_id,
        content=content,
        score=score,
        source="corpus",
        origin="declared",
        origin_subtype=None,
        standing="canonical",
        governance="mirrored",
        attention=None,
        corpus_state=corpus_state,
        content_type=content_type,
        score_kind="corpus_fused",
    )


def _memory(attention: str = "established") -> SalienceCandidate:
    return SalienceCandidate(
        id="m1",
        content="Generated implementation detail.",
        score=0.99,
        source="generated_memory",
        origin="authored",
        origin_subtype="codex",
        standing="provisional",
        governance="owned",
        attention=attention,
        corpus_state=None,
        content_type="mechanism",
        score_kind="hybrid_fused",
    )


def _anchored() -> SituationVector:
    return SituationVector(recent_edit_paths=("src/ledger.py",))


def _cfg(**updates) -> GateConfig:
    values = {
        "fire_min_gap_evals": 0,
        "corroboration_min_signals": 1,
        "budget_drip_floor_tokens": 1000,
        "advisory_token_budget": 1000,
    }
    values.update(updates)
    return GateConfig(**values)


def test_live_corpus_candidate_can_fire() -> None:
    result = apply_gate([_corpus()], _anchored(), SessionState(), _cfg())
    assert result.fired_record_ids == ("c1",)
    assert result.token_cost > 0


def test_sealed_corpus_is_below_structural_floor() -> None:
    result = apply_gate(
        [_corpus(corpus_state="sealed")],
        _anchored(),
        SessionState(),
        _cfg(),
    )
    assert not result.survivors
    assert result.drops[0].reason == "below_floor"


def test_generated_memory_is_monitor_only_even_when_established() -> None:
    result = apply_gate([_memory()], _anchored(), SessionState(), _cfg())
    assert not result.survivors
    assert [(drop.candidate_id, drop.reason) for drop in result.drops] == [
        ("m1", "monitor_only_uncalibrated")
    ]


def test_candidate_memory_never_reaches_salience_output() -> None:
    result = apply_gate(
        [_memory(attention="candidate")],
        _anchored(),
        SessionState(),
        _cfg(),
    )
    assert not result.survivors
    assert [(drop.candidate_id, drop.reason) for drop in result.drops] == [
        ("m1", "monitor_only_uncalibrated")
    ]


def test_relevance_fails_closed_on_nan() -> None:
    result = apply_gate(
        [_corpus(score=math.nan)],
        _anchored(),
        SessionState(),
        _cfg(),
    )
    assert result.drops[0].reason == "below_relevance"


def test_observation_uses_its_higher_relevance_threshold() -> None:
    result = apply_gate(
        [_corpus(score=0.4, content_type="observation")],
        _anchored(),
        SessionState(),
        _cfg(relevance_threshold=0.3, observation_relevance_threshold=0.5),
    )
    assert result.drops[0].reason == "below_relevance"


def test_content_hash_dedup_prevents_repeat() -> None:
    candidate = _corpus()
    session = SessionState(shown_hashes={_content_hash(candidate.content)})
    result = apply_gate([candidate], _anchored(), session, _cfg())
    assert result.drops[0].reason == "deduped"


def test_context_pressure_skips_entire_batch() -> None:
    situation = SituationVector(
        context_window_tokens=100,
        estimated_used_tokens=90,
        recent_edit_paths=("src/ledger.py",),
    )
    result = apply_gate([_corpus()], situation, SessionState(), _cfg())
    assert result.skipped and result.skip_reason == "context_pressure_skip"


def test_anchorless_turn_requires_independent_corroboration() -> None:
    result = apply_gate(
        [_corpus()],
        SituationVector(),
        SessionState(),
        _cfg(corroboration_min_signals=2),
    )
    assert result.drops[0].reason == "corroboration_suppressed"


def test_budget_and_top_k_are_enforced_in_rank_order() -> None:
    candidates = [_corpus(str(index), content=f"fact {index}") for index in range(4)]
    result = apply_gate(
        candidates,
        _anchored(),
        SessionState(),
        _cfg(max_fire_items=2),
    )
    assert result.fired_record_ids == ("0", "1")


def test_rate_limit_defers_without_committing_candidate() -> None:
    session = SessionState(evals_seen=5, last_fire_eval=4)
    result = apply_gate(
        [_corpus()],
        _anchored(),
        session,
        _cfg(fire_min_gap_evals=3),
    )
    assert result.skipped and result.skip_reason == "rate_limited"
    assert not result.shown_hashes


def test_nudge_is_independent_and_frequency_capped() -> None:
    now = datetime(2026, 7, 22, tzinfo=UTC)
    ready = apply_gate(
        [],
        _anchored(),
        SessionState(),
        _cfg(nudge_cooldown_seconds=60),
        now=now,
    )
    recent = apply_gate(
        [],
        _anchored(),
        SessionState(last_nudge_at=now - timedelta(seconds=30)),
        _cfg(nudge_cooldown_seconds=60),
        now=now,
    )
    assert ready.nudge
    assert not recent.nudge
