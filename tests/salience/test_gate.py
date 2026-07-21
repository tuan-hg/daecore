"""Attention gate — the fail-closed firing barrier (stage 3).

Floor (fail-closed pedigree allowlist), relevance, content-hash dedup,
context-pressure skip, global token budget, corroboration, and the generic
adoption NUDGE. Each gate is exercised in isolation (anchored situations keep
the corroboration gate from interfering with floor/relevance/budget tests).
Inference is the sole firing model — there are no explicit operator rules.
"""
from __future__ import annotations

from daecore.memory.coordinates import EpistemicClass, ValidationStatus
from daecore.salience.candidate import SalienceCandidate
from daecore.salience.gate import GateConfig, _content_hash, apply_gate
from daecore.salience.situation import SituationVector

from daecore.salience.stats import SessionState  # isort: skip


def _cand(
    cid='c',
    *,
    content='some advisory content',
    score=0.9,
    epistemic_class=EpistemicClass.CANONICAL.value,
    validation_status=ValidationStatus.CANONICAL.value,
    evidence=None,
    workspace_id=None,
    content_type=None,
    source='canonical_corpus',
):
    # Default source is the CORPUS surface: generated-memory candidates are
    # monitor-only (diverted before every other gate) until the relevance
    # calibration lands, so the floor/relevance/dedup/budget machinery is
    # exercised through corpus candidates. MonitorOnlyGateTests pins the
    # memory diversion; _passes_floor keeps its memory clauses unit-tested
    # directly for the post-calibration return.
    return SalienceCandidate(
        id=cid,
        content=content,
        score=score,
        source=source,
        epistemic_class=epistemic_class,
        validation_status=validation_status,
        action_vector=None,
        content_type=content_type,
        evidence=dict(evidence or {}),
        workspace_id=workspace_id,
    )


def _mem_cand(cid='m', **kwargs):
    """A generated-memory-source candidate (the monitor-only class)."""
    return _cand(cid, source='generated_memory', **kwargs)


def _situation(
    *,
    zone='unanchored',
    recent_edit_paths=(),
    code_anchors=(),
    context_window_tokens=0,
    estimated_used_tokens=0,
    prompt='do the thing',
):
    return SituationVector(
        zone=zone,
        recent_edit_paths=tuple(recent_edit_paths),
        code_anchors=tuple(code_anchors),
        context_window_tokens=context_window_tokens,
        estimated_used_tokens=estimated_used_tokens,
        prompt=prompt,
    )


def _anchored():
    """A non-research situation: an anchored zone + a recent edit, so the
    corroboration gate never fires and floor/relevance/budget tests stay clean."""
    return _situation(zone='ledger', recent_edit_paths=('ledger/x.py',))


def _confirmed():
    """A confirmed-class inferred candidate's pedigree fields (fires)."""
    return dict(
        epistemic_class=EpistemicClass.CONFIRMED.value,
        validation_status=ValidationStatus.EMPIRICALLY_VALIDATED.value,
    )


class RateLimitAndTopKTests:
    def test_max_fire_items_caps_survivors(self) -> None:
        # Five floor-passing, above-threshold, distinct candidates; the top-K cap
        # keeps only the strongest 3 (candidates arrive OCI-ranked best-first).
        cands = [_cand(cid=f'c{i}', content=f'distinct advisory number {i}')
                 for i in range(5)]
        r = apply_gate(cands, _anchored(), SessionState(),
                       GateConfig(max_fire_items=3, fire_min_gap_evals=0))
        assert len(r.survivors) == 3
        assert [c.id for c in r.survivors] == ['c0', 'c1', 'c2']

    def test_rate_limit_defers_fire_within_gap(self) -> None:
        s = SessionState()
        s.evals_seen, s.last_fire_eval = 3, 0   # 3 evals since fire, gap of 5
        r = apply_gate([_cand()], _anchored(), s, GateConfig(fire_min_gap_evals=5))
        assert r.skipped and r.skip_reason == 'rate_limited'
        assert r.survivors == ()

    def test_rate_limit_allows_after_gap(self) -> None:
        s = SessionState()
        s.evals_seen, s.last_fire_eval = 6, 0   # 6 >= 5
        r = apply_gate([_cand()], _anchored(), s, GateConfig(fire_min_gap_evals=5))
        assert len(r.survivors) == 1

    def test_rate_limit_zero_disables(self) -> None:
        s = SessionState()
        s.evals_seen, s.last_fire_eval = 1, 0   # 1 since fire, but gap=0 disables
        r = apply_gate([_cand()], _anchored(), s, GateConfig(fire_min_gap_evals=0))
        assert len(r.survivors) == 1

    def test_rate_limit_inert_without_survivors(self) -> None:
        # A survivor-less turn is NOT rate-limited; the gap only paces real fires.
        s = SessionState()
        s.evals_seen, s.last_fire_eval = 1, 0
        r = apply_gate([_cand(score=0.1)], _anchored(), s,
                       GateConfig(relevance_threshold=0.3, fire_min_gap_evals=5))
        assert r.skip_reason != 'rate_limited'
        assert r.survivors == ()


class ObservationFloorTests:
    cfg = GateConfig(relevance_threshold=0.3, observation_relevance_threshold=0.5)

    def test_observation_below_higher_bar_dropped(self) -> None:
        # 0.4 clears the base 0.3 bar but NOT the 0.5 observation bar -> dropped.
        r = apply_gate([_cand(content_type='observation', score=0.4)],
                       _anchored(), SessionState(), self.cfg)
        assert r.survivors == ()
        assert any(d.reason == 'below_relevance' for d in r.drops)

    def test_observation_above_higher_bar_fires(self) -> None:
        r = apply_gate([_cand(content_type='observation', score=0.6)],
                       _anchored(), SessionState(), self.cfg)
        assert len(r.survivors) == 1

    def test_actionable_facet_keeps_base_bar(self) -> None:
        # A trap at the same 0.4 score clears the base bar — the higher
        # observation bar does NOT apply to actionable facets.
        for facet in ('trap', 'decision', 'constraint', 'mechanism', 'procedure'):
            r = apply_gate([_cand(content_type=facet, score=0.4)],
                           _anchored(), SessionState(), self.cfg)
            assert len(r.survivors) == 1, f'{facet} should fire at 0.4'

    def test_untyped_candidate_keeps_base_bar(self) -> None:
        # content_type=None (unclassified) is not the observation facet -> base bar.
        r = apply_gate([_cand(content_type=None, score=0.4)],
                       _anchored(), SessionState(), self.cfg)
        assert len(r.survivors) == 1


class PedigreeFloorTests:
    cfg = GateConfig()

    def test_canonical_fires(self) -> None:
        r = apply_gate([_cand(epistemic_class=EpistemicClass.CANONICAL.value)],
                       _anchored(), SessionState(), self.cfg)
        assert len(r.survivors) == 1

    def test_confirmed_fires(self) -> None:
        r = apply_gate([_cand(**_confirmed())], _anchored(), SessionState(), self.cfg)
        assert len(r.survivors) == 1

    def test_agent_authored_fires(self) -> None:
        # Operator-ratified widening (2026-06-24): durable agent-authored memory
        # now clears the pedigree floor (the hard-won written traps/decisions),
        # where it was previously dropped below_floor.
        r = apply_gate([_cand(epistemic_class=EpistemicClass.AGENT_AUTHORED.value)],
                       _anchored(), SessionState(), self.cfg)
        assert len(r.survivors) == 1

    def test_imported_memory_clears_floor_but_imported_corpus_does_not(self) -> None:
        # Operator-ratified (2026-06-24): an imported MEMORY (native Claude/Codex
        # import — a generated-memory record) clears the floor; an imported-class
        # CORPUS draft does NOT. Both carry epistemic_class='imported'; the source
        # tag separates them. Unit-tested on _passes_floor directly because
        # memory-source candidates are diverted monitor-only before the floor
        # runs — the clause stays load-bearing for the post-calibration return.
        from daecore.salience.gate import _passes_floor
        assert _passes_floor(_mem_cand(epistemic_class=EpistemicClass.IMPORTED.value))
        assert not _passes_floor(_cand(epistemic_class=EpistemicClass.IMPORTED.value))

    def test_imported_corpus_dropped_below_floor_via_gate(self) -> None:
        # The corpus-side half end-to-end: an imported-class corpus draft is
        # floor-blocked through apply_gate.
        r = apply_gate([_cand(epistemic_class=EpistemicClass.IMPORTED.value)],
                       _anchored(), SessionState(), self.cfg)
        assert r.survivors == ()
        assert r.drops[0].reason == 'below_floor'

    def test_synth_and_expertise_canonical_never_fire(self) -> None:
        # The floor still EXCLUDES auto-synthesized content (the prime indirect-
        # injection laundering surface — stays pull-only) and the ambiguous
        # expertise_canonical (out of the injection barrier until separately
        # ratified). Only the synth/expertise classes remain floor-blocked.
        for ec in (
            EpistemicClass.GENERATED_SYNTH.value,
            EpistemicClass.ADVISORY_SYNTH.value,
            EpistemicClass.DERIVED_SYNTHESIS.value,
            EpistemicClass.EXPERTISE_CANONICAL.value,
        ):
            r = apply_gate([_cand(epistemic_class=ec)], _anchored(), SessionState(), self.cfg)
            assert r.survivors == (), f'{ec} must not fire pre-attentively'
            assert r.drops[0].reason == 'below_floor', f'{ec} must be floor-blocked, not silently empty'

    def test_none_class_never_fires(self) -> None:
        r = apply_gate([_cand(epistemic_class=None)], _anchored(), SessionState(), self.cfg)
        assert r.survivors == ()
        assert r.drops[0].reason == 'below_floor'

    def test_nan_score_drops_fail_closed(self) -> None:
        # A bare `score < threshold` is fail-OPEN on NaN (`nan < x` is False), so a
        # NaN-scored candidate would fire — and the floor-passing memory channel
        # carries no dense-cosine floor, so an uncalibrated NaN can reach the gate.
        # The relevance gate is fail-CLOSED: a floor-passing canonical candidate
        # with a NaN score still drops below_relevance, never fires.
        import math
        r = apply_gate(
            [_cand(epistemic_class=EpistemicClass.CANONICAL.value, score=math.nan)],
            _anchored(), SessionState(), self.cfg,
        )
        assert r.survivors == ()
        assert r.drops[0].reason == 'below_relevance'

    def test_observed_runtime_unpromoted_does_not_fire(self) -> None:
        r = apply_gate(
            [_cand(epistemic_class=EpistemicClass.OBSERVED_RUNTIME.value,
                   validation_status=ValidationStatus.UNVERIFIED.value, evidence={})],
            _anchored(), SessionState(), self.cfg,
        )
        assert r.survivors == ()
        assert r.drops[0].reason == 'below_floor'

    def test_observed_runtime_empirically_validated_fires(self) -> None:
        r = apply_gate(
            [_cand(epistemic_class=EpistemicClass.OBSERVED_RUNTIME.value,
                   validation_status=ValidationStatus.EMPIRICALLY_VALIDATED.value)],
            _anchored(), SessionState(), self.cfg,
        )
        assert len(r.survivors) == 1

    def test_observed_runtime_with_evidence_fires(self) -> None:
        r = apply_gate(
            [_cand(epistemic_class=EpistemicClass.OBSERVED_RUNTIME.value,
                   validation_status=ValidationStatus.UNVERIFIED.value,
                   evidence={'ref': 'pr#1'})],
            _anchored(), SessionState(), self.cfg,
        )
        assert len(r.survivors) == 1

    def test_expertise_canonical_excluded_fail_closed(self) -> None:
        # Flagged decision: an ambiguous class defaults OUT of the injection
        # barrier. expertise_canonical stays recall-able, just not pushed.
        r = apply_gate([_cand(epistemic_class=EpistemicClass.EXPERTISE_CANONICAL.value)],
                       _anchored(), SessionState(), self.cfg)
        assert r.survivors == ()
        assert r.drops[0].reason == 'below_floor'

    def test_fire_unverified_bypasses_floor(self) -> None:
        r = apply_gate([_cand(epistemic_class=EpistemicClass.AGENT_AUTHORED.value)],
                       _anchored(), SessionState(), GateConfig(fire_unverified=True))
        assert len(r.survivors) == 1  # surfaced (pedigree tag rendered downstream)


class RelevanceTests:
    def test_inferred_below_threshold_dropped(self) -> None:
        r = apply_gate([_cand(score=0.1)], _anchored(), SessionState(),
                       GateConfig(relevance_threshold=0.3))
        assert r.survivors == ()
        assert r.drops[0].reason == 'below_relevance'

    def test_inferred_above_threshold_fires(self) -> None:
        r = apply_gate([_cand(score=0.5)], _anchored(), SessionState(),
                       GateConfig(relevance_threshold=0.3))
        assert len(r.survivors) == 1


class NoveltyTests:
    def test_inferred_content_hash_dedup_from_session(self) -> None:
        s = SessionState()
        s.mark_shown(_content_hash('repeated advice'))
        r = apply_gate([_cand(content='repeated advice')], _anchored(), s, GateConfig())
        assert r.survivors == ()
        assert r.drops[0].reason == 'deduped'

    def test_inferred_intra_call_dedup(self) -> None:
        r = apply_gate(
            [_cand(cid='a', content='same text'), _cand(cid='b', content='same text')],
            _anchored(), SessionState(), GateConfig(),
        )
        assert len(r.survivors) == 1
        assert r.survivors[0].id == 'a'
        assert any(d.reason == 'deduped' for d in r.drops)


class ContextPressureTests:
    def test_high_pressure_skips_all(self) -> None:
        sit = _situation(zone='ledger', recent_edit_paths=('x.py',),
                         context_window_tokens=1000, estimated_used_tokens=700)
        r = apply_gate([_cand()], sit, SessionState(), GateConfig(context_pressure_ratio=0.6))
        assert r.skipped is True
        assert r.skip_reason == 'context_pressure_skip'
        assert r.survivors == ()

    def test_low_pressure_proceeds(self) -> None:
        sit = _situation(zone='ledger', recent_edit_paths=('x.py',),
                         context_window_tokens=1000, estimated_used_tokens=300)
        r = apply_gate([_cand()], sit, SessionState(), GateConfig(context_pressure_ratio=0.6))
        assert r.skipped is False
        assert len(r.survivors) == 1

    def test_zero_window_is_not_pressured(self) -> None:
        sit = _situation(zone='ledger', recent_edit_paths=('x.py',),
                         context_window_tokens=0, estimated_used_tokens=5000)
        r = apply_gate([_cand()], sit, SessionState(), GateConfig())
        assert r.skipped is False


class BudgetTests:
    def test_budget_caps_survivors_in_priority_order(self) -> None:
        # ~400 chars -> ~100 tokens each; budget 150 admits the first, the second
        # would overflow (200 > 150). Distinct content avoids the dedup path.
        c1 = _cand(cid='a', content='a' * 400)
        c2 = _cand(cid='b', content='b' * 400)
        r = apply_gate([c1, c2], _anchored(), SessionState(),
                       GateConfig(advisory_token_budget=150))
        assert len(r.survivors) == 1
        assert r.survivors[0].id == 'a'
        assert any(d.reason == 'budget_exhausted' for d in r.drops)
        assert r.token_cost <= 150

    def test_budget_respects_prior_window_usage(self) -> None:
        s = SessionState()
        s.consume_tokens(1450)  # near the 1500 cap; ~50 remain
        r = apply_gate([_cand(content='a' * 400)], _anchored(), s,
                       GateConfig(advisory_token_budget=1500))
        assert r.survivors == ()
        assert r.drops[0].reason == 'budget_exhausted'


class DripBudgetTests:
    """The available ceiling drips in — min(advisory_token_budget,
    budget_drip_floor_tokens + budget_drip_rate_tokens_per_eval * evals_seen) —
    rather than opening at the full total up front."""

    def test_floor_allows_early_fire_before_any_evals(self) -> None:
        # A fresh session (evals_seen=0) still gets the floor's worth of budget,
        # so a small early fire is not starved waiting for accrual.
        s = SessionState()
        r = apply_gate([_cand(content='a' * 40)], _anchored(), s,  # ~10 tokens
                       GateConfig(advisory_token_budget=5000,
                                  budget_drip_floor_tokens=20,
                                  budget_drip_rate_tokens_per_eval=0))
        assert len(r.survivors) == 1

    def test_accrual_grows_with_evals_seen(self) -> None:
        # floor=100, rate=50: at evals_seen=5 the ceiling is 100+250=350, enough
        # for a ~300-token candidate the floor alone (100) could not afford.
        s = SessionState()
        s.evals_seen = 5
        r = apply_gate([_cand(content='c' * 1200)], _anchored(), s,  # ~300 tokens
                       GateConfig(advisory_token_budget=5000,
                                  budget_drip_floor_tokens=100,
                                  budget_drip_rate_tokens_per_eval=50))
        assert len(r.survivors) == 1

    def test_below_accrued_ceiling_still_exhausted(self) -> None:
        # Same candidate as above, but at evals_seen=0 the ceiling is just the
        # floor (100) -- too small for the ~300-token candidate.
        s = SessionState()
        r = apply_gate([_cand(content='c' * 1200)], _anchored(), s,  # ~300 tokens
                       GateConfig(advisory_token_budget=5000,
                                  budget_drip_floor_tokens=100,
                                  budget_drip_rate_tokens_per_eval=50))
        assert r.survivors == ()
        assert any(d.reason == 'budget_exhausted' for d in r.drops)

    def test_ceiling_never_exceeds_total_budget(self) -> None:
        # Regardless of accrual, the ceiling is capped at advisory_token_budget.
        s = SessionState()
        s.evals_seen = 1000
        r = apply_gate([_cand(content='c' * 4000)], _anchored(), s,  # ~1000 tokens
                       GateConfig(advisory_token_budget=200,
                                  budget_drip_floor_tokens=100,
                                  budget_drip_rate_tokens_per_eval=100))
        assert r.survivors == ()
        assert any(d.reason == 'budget_exhausted' for d in r.drops)

    def test_flat_budget_degradation_ignores_evals_seen(self) -> None:
        # rate=0 with floor >= total collapses to the old flat-budget behavior,
        # independent of evals_seen.
        cfg = GateConfig(advisory_token_budget=150, budget_drip_floor_tokens=150,
                          budget_drip_rate_tokens_per_eval=0)
        for evals_seen in (0, 1, 999):
            s = SessionState()
            s.evals_seen = evals_seen
            r = apply_gate([_cand(content='c' * 400)], _anchored(), s, cfg)  # ~100 tokens
            assert len(r.survivors) == 1, f'evals_seen={evals_seen} should still fire under flat budget'

    def test_reset_restarts_accrual(self) -> None:
        # Before reset, an accrued ceiling (evals_seen=100) admits a large
        # candidate; after reset, evals_seen restarts at 0 and the ceiling
        # collapses back to the floor -- the same candidate now exhausts it.
        cfg = GateConfig(advisory_token_budget=5000, budget_drip_floor_tokens=100,
                          budget_drip_rate_tokens_per_eval=50)
        big = _cand(content='c' * 8000)  # ~2000 tokens
        s = SessionState()
        s.evals_seen = 100  # ceiling = 100 + 50*100 = 5100, capped at 5000
        assert len(apply_gate([big], _anchored(), s, cfg).survivors) == 1
        s.reset()
        r = apply_gate([big], _anchored(), s, cfg)  # ceiling back to the floor (100)
        assert r.survivors == ()
        assert any(d.reason == 'budget_exhausted' for d in r.drops)


class CorroborationTests:
    @staticmethod
    def _research():
        return _situation(zone='unanchored', recent_edit_paths=(), code_anchors=(),
                          prompt='what is x')

    def test_single_inferred_signal_suppressed_on_research_turn(self) -> None:
        r = apply_gate([_cand(cid='a', content='one signal')], self._research(),
                       SessionState(), GateConfig(corroboration_min_signals=2))
        assert r.survivors == ()
        assert r.drops[0].reason == 'corroboration_suppressed'

    def test_two_signals_fire_on_research_turn(self) -> None:
        r = apply_gate(
            [_cand(cid='a', content='sig one'), _cand(cid='b', content='sig two')],
            self._research(), SessionState(), GateConfig(corroboration_min_signals=2),
        )
        assert len(r.survivors) == 2

    def test_single_signal_fires_on_anchored_turn(self) -> None:
        r = apply_gate([_cand(cid='a', content='one signal')], _anchored(),
                       SessionState(), GateConfig(corroboration_min_signals=2))
        assert len(r.survivors) == 1

    def test_below_floor_candidate_not_counted_as_signal(self) -> None:
        # A synth inferred candidate is not a corroboration signal — only
        # floor-passing candidates count toward strength (pins the _passes_floor
        # clause in the precount). agent_authored now clears the floor, so the
        # below-floor example here is a synth class.
        canonical = _cand(cid='ok', content='canon signal')
        below = _cand(cid='bad', content='synth signal',
                      epistemic_class=EpistemicClass.GENERATED_SYNTH.value)
        r = apply_gate([canonical, below], self._research(), SessionState(),
                       GateConfig(corroboration_min_signals=2))
        assert r.survivors == ()
        reasons = {d.candidate_id: d.reason for d in r.drops}
        assert reasons['ok'] == 'corroboration_suppressed'
        assert reasons['bad'] == 'below_floor'

    def test_deduped_candidate_does_not_inflate_corroboration(self) -> None:
        # The precount must not count a candidate the loop will dedup as an
        # independent signal — a stale repeat is the same signal, not a second
        # one. With one TRUE novel signal on a research turn, suppress.
        s = SessionState()
        s.mark_shown(_content_hash('stale repeat'))
        novel = _cand(cid='novel', content='new advice')
        repeat = _cand(cid='repeat', content='stale repeat')
        r = apply_gate([novel, repeat], self._research(), s,
                       GateConfig(corroboration_min_signals=2))
        assert r.survivors == ()
        reasons = {d.candidate_id: d.reason for d in r.drops}
        assert reasons['novel'] == 'corroboration_suppressed'
        assert reasons['repeat'] == 'deduped'


class NudgeTests:
    """The generic adoption NUDGE — a third outcome beside FIRE and SKIP."""

    def test_no_nudge_when_disabled_by_default(self) -> None:
        # nudge_cooldown_seconds defaults to 0 -> nudging off entirely.
        r = apply_gate([_cand(score=0.1)], _anchored(), SessionState(), GateConfig())
        assert r.nudge is False

    def test_nudge_when_nothing_fires_and_cooldown_elapsed(self) -> None:
        # A sub-relevance candidate yields no FIRE survivor; with nudging enabled
        # and no prior nudge, the gate authorizes a NUDGE.
        r = apply_gate([_cand(score=0.1)], _anchored(), SessionState(),
                       GateConfig(nudge_cooldown_seconds=3600))
        assert r.survivors == ()
        assert r.nudge is True

    def test_no_nudge_when_a_candidate_fires(self) -> None:
        # When a real FIRE survives, the gate never nudges — the nudge is a
        # fallback for empty turns only.
        r = apply_gate([_cand(score=0.9)], _anchored(), SessionState(),
                       GateConfig(nudge_cooldown_seconds=3600))
        assert len(r.survivors) == 1
        assert r.nudge is False

    def test_nudge_suppressed_within_cooldown(self) -> None:
        from datetime import timedelta

        from daecore.time_utils import utc_now
        now = utc_now()
        s = SessionState()
        s.record_nudge(when=now - timedelta(seconds=60))
        r = apply_gate([_cand(score=0.1)], _anchored(), s,
                       GateConfig(nudge_cooldown_seconds=3600), now=now)
        assert r.nudge is False

    def test_nudge_resumes_after_cooldown(self) -> None:
        from datetime import timedelta

        from daecore.time_utils import utc_now
        now = utc_now()
        s = SessionState()
        s.record_nudge(when=now - timedelta(seconds=4000))
        r = apply_gate([_cand(score=0.1)], _anchored(), s,
                       GateConfig(nudge_cooldown_seconds=3600), now=now)
        assert r.nudge is True

    def test_no_nudge_under_context_pressure(self) -> None:
        sit = _situation(zone='ledger', recent_edit_paths=('x.py',),
                         context_window_tokens=1000, estimated_used_tokens=900)
        r = apply_gate([_cand(score=0.1)], sit, SessionState(),
                       GateConfig(nudge_cooldown_seconds=3600))
        assert r.skipped is True
        assert r.nudge is False


class CommitDeltaTests:
    def test_inferred_survivor_yields_shown_hash(self) -> None:
        r = apply_gate([_cand(cid='a', content='advice text')], _anchored(),
                       SessionState(), GateConfig())
        assert r.shown_hashes == (_content_hash('advice text'),)
        assert r.fired_record_ids == ('a',)

    def test_apply_gate_does_not_mutate_session(self) -> None:
        # Purity contract: apply_gate reads SessionState and never writes it; the
        # engine commits the returned deltas only on actual surface, so a
        # composer-truncated candidate leaves no phantom dedup mark.
        s = SessionState()
        apply_gate([_cand(cid='a', content='advice text')], _anchored(), s, GateConfig())
        assert not s.was_shown(_content_hash('advice text'))
        assert s.tokens_used == 0
        assert s.last_nudge_at is None


class MonitorOnlyGateTests:
    """Generated-memory proactive salience is monitor-only: every
    memory-source candidate is diverted with 'monitor_only_uncalibrated'
    before any other gate — computed and reported, never a survivor, never a
    corroboration signal, never a budget consumer — until the relevance
    calibration on held judgments lands."""

    def test_memory_candidate_never_survives(self) -> None:
        r = apply_gate([_mem_cand(score=0.99)], _anchored(), SessionState(), GateConfig())
        assert r.survivors == ()
        assert r.drops[0].reason == 'monitor_only_uncalibrated'
        assert r.token_cost == 0

    def test_fire_unverified_does_not_bypass_monitor_only(self) -> None:
        # fire_unverified loosens the PEDIGREE floor; monitor-only is a
        # score-calibration boundary and no config may re-enable delivery.
        r = apply_gate([_mem_cand(score=0.99)], _anchored(), SessionState(),
                       GateConfig(fire_unverified=True))
        assert r.survivors == ()
        assert r.drops[0].reason == 'monitor_only_uncalibrated'

    def test_memory_candidates_do_not_corroborate_a_fire(self) -> None:
        # On a research turn, two memory candidates plus one corpus candidate
        # must NOT count as >= 2 signals — the lone corpus signal stays
        # corroboration-suppressed.
        r = apply_gate(
            [_mem_cand('m1', content='mem one'), _mem_cand('m2', content='mem two'),
             _cand('c1', content='lone corpus signal')],
            _situation(zone='unanchored', prompt='what is x'),
            SessionState(), GateConfig(corroboration_min_signals=2),
        )
        assert r.survivors == ()
        reasons = {d.candidate_id: d.reason for d in r.drops}
        assert reasons['m1'] == 'monitor_only_uncalibrated'
        assert reasons['m2'] == 'monitor_only_uncalibrated'
        assert reasons['c1'] == 'corroboration_suppressed'

    def test_corpus_fires_alongside_diverted_memory(self) -> None:
        r = apply_gate(
            [_mem_cand('m1', score=0.99), _cand('c1', content='corpus advice')],
            _anchored(), SessionState(), GateConfig(),
        )
        assert [c.id for c in r.survivors] == ['c1']
        assert ('m1', 'monitor_only_uncalibrated') in [
            (d.candidate_id, d.reason) for d in r.drops
        ]

    def test_rate_limited_skip_still_reports_monitor_drops(self) -> None:
        s = SessionState()
        s.evals_seen, s.last_fire_eval = 3, 0
        r = apply_gate([_mem_cand('m1'), _cand('c1')], _anchored(), s,
                       GateConfig(fire_min_gap_evals=5))
        assert r.skipped and r.skip_reason == 'rate_limited'
        assert ('m1', 'monitor_only_uncalibrated') in [
            (d.candidate_id, d.reason) for d in r.drops
        ]
