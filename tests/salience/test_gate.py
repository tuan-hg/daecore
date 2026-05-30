"""Attention gate — the fail-closed firing barrier (stage 3).

Floor (fail-closed pedigree allowlist), relevance, the cooldown/dedup split,
context-pressure skip, global token budget, and corroboration. Each gate is
exercised in isolation (anchored situations keep the corroboration gate from
interfering with floor/relevance/budget tests) plus the interaction cases the
advisor flagged: dedup must not neuter explicit cooldown; intra-call dedup.
"""
from __future__ import annotations

from datetime import timedelta

from daecore.memory.coordinates import EpistemicClass, ValidationStatus
from daecore.memory.schema import utc_now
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
    matched_trigger=None,
    cooldown_seconds=0,
    max_fires_per_session=0,
    project_id=None,
):
    return SalienceCandidate(
        id=cid,
        content=content,
        score=score,
        source='generated_memory' if matched_trigger is None else 'explicit',
        epistemic_class=epistemic_class,
        validation_status=validation_status,
        action_vector=None,
        evidence=dict(evidence or {}),
        matched_trigger=matched_trigger,
        cooldown_seconds=cooldown_seconds,
        max_fires_per_session=max_fires_per_session,
        project_id=project_id,
    )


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


def _promoted_user():
    """An explicit-rule candidate's pedigree fields (operator-curated, fires)."""
    return dict(
        epistemic_class=EpistemicClass.USER_CONFIRMED.value,
        validation_status=ValidationStatus.EMPIRICALLY_VALIDATED.value,
    )


class PedigreeFloorTests:
    cfg = GateConfig()

    def test_canonical_fires(self) -> None:
        r = apply_gate([_cand(epistemic_class=EpistemicClass.CANONICAL.value)],
                       _anchored(), SessionState(), self.cfg)
        assert len(r.survivors) == 1

    def test_user_confirmed_fires(self) -> None:
        r = apply_gate([_cand(**_promoted_user())], _anchored(), SessionState(), self.cfg)
        assert len(r.survivors) == 1

    def test_agent_authored_never_fires(self) -> None:
        r = apply_gate([_cand(epistemic_class=EpistemicClass.AGENT_AUTHORED.value)],
                       _anchored(), SessionState(), self.cfg)
        assert r.survivors == ()
        assert r.drops[0].reason == 'below_floor'

    def test_synth_and_imported_classes_never_fire(self) -> None:
        for ec in (
            EpistemicClass.GENERATED_SYNTH.value,
            EpistemicClass.ADVISORY_SYNTH.value,
            EpistemicClass.DERIVED_SYNTHESIS.value,
            EpistemicClass.IMPORTED.value,
        ):
            r = apply_gate([_cand(epistemic_class=ec)], _anchored(), SessionState(), self.cfg)
            assert r.survivors == (), f'{ec} must not fire pre-attentively'
            assert r.drops[0].reason == 'below_floor', f'{ec} must be floor-blocked, not silently empty'

    def test_none_class_never_fires(self) -> None:
        r = apply_gate([_cand(epistemic_class=None)], _anchored(), SessionState(), self.cfg)
        assert r.survivors == ()
        assert r.drops[0].reason == 'below_floor'

    def test_explicit_rule_below_floor_never_fires(self) -> None:
        # The floor applies to the explicit/operator-rule path too: a procedural
        # rule with a below-floor class must not fire. This pins the injection
        # barrier on the explicit source independently of the inferred-path tests.
        r = apply_gate(
            [_cand(cid='rule-bad', matched_trigger='t',
                   epistemic_class=EpistemicClass.AGENT_AUTHORED.value)],
            _anchored(), SessionState(), self.cfg,
        )
        assert r.survivors == ()
        assert r.drops[0].reason == 'below_floor'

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

    def test_explicit_rule_bypasses_relevance(self) -> None:
        r = apply_gate(
            [_cand(cid='rule-1', score=0.0, matched_trigger='t', **_promoted_user())],
            _anchored(), SessionState(), GateConfig(relevance_threshold=0.3),
        )
        assert len(r.survivors) == 1
        assert r.fired_rule_ids == ('rule-1',)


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

    def test_explicit_rule_in_cooldown_dropped(self) -> None:
        s = SessionState()
        now = utc_now()
        s.record_fire('rule-1', when=now - timedelta(seconds=10))
        r = apply_gate(
            [_cand(cid='rule-1', matched_trigger='t', cooldown_seconds=60, **_promoted_user())],
            _anchored(), s, GateConfig(), now=now,
        )
        assert r.survivors == ()
        assert r.drops[0].reason == 'cooldown'

    def test_explicit_rule_after_cooldown_fires(self) -> None:
        s = SessionState()
        now = utc_now()
        s.record_fire('rule-1', when=now - timedelta(seconds=120))
        r = apply_gate(
            [_cand(cid='rule-1', matched_trigger='t', cooldown_seconds=60, **_promoted_user())],
            _anchored(), s, GateConfig(), now=now,
        )
        assert len(r.survivors) == 1

    def test_explicit_max_fires_per_session(self) -> None:
        s = SessionState()
        s.record_fire('rule-1')
        s.record_fire('rule-1')
        r = apply_gate(
            [_cand(cid='rule-1', matched_trigger='t', max_fires_per_session=2, **_promoted_user())],
            _anchored(), s, GateConfig(),
        )
        assert r.survivors == ()
        assert r.drops[0].reason == 'max_fires'

    def test_dedup_does_not_neuter_explicit_cooldown(self) -> None:
        # THE SPLIT: two explicit rules with identical content, cooldown 0, fresh
        # session → BOTH fire. Content-hash dedup must not suppress the second.
        c1 = _cand(cid='rule-a', content='same rule text', matched_trigger='t', **_promoted_user())
        c2 = _cand(cid='rule-b', content='same rule text', matched_trigger='t', **_promoted_user())
        r = apply_gate([c1, c2], _anchored(), SessionState(), GateConfig())
        assert len(r.survivors) == 2
        assert set(r.fired_rule_ids) == {'rule-a', 'rule-b'}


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
        # An agent-authored inferred candidate is not a corroboration signal —
        # only floor-passing candidates count toward strength (pins the
        # _passes_floor clause in the precount).
        canonical = _cand(cid='ok', content='canon signal')
        below = _cand(cid='bad', content='synth signal',
                      epistemic_class=EpistemicClass.AGENT_AUTHORED.value)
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

    def test_explicit_rule_exempt_from_corroboration(self) -> None:
        r = apply_gate(
            [_cand(cid='rule-1', matched_trigger='t', content='operator rule', **_promoted_user())],
            self._research(), SessionState(), GateConfig(corroboration_min_signals=2),
        )
        assert len(r.survivors) == 1


class CommitDeltaTests:
    def test_inferred_survivor_yields_shown_hash(self) -> None:
        r = apply_gate([_cand(cid='a', content='advice text')], _anchored(),
                       SessionState(), GateConfig())
        assert r.shown_hashes == (_content_hash('advice text'),)
        assert r.fired_record_ids == ('a',)
        assert r.rule_fires == ()

    def test_explicit_survivor_yields_rule_fire(self) -> None:
        r = apply_gate(
            [_cand(cid='rule-1', matched_trigger='t', project_id='proj', **_promoted_user())],
            _anchored(), SessionState(), GateConfig(),
        )
        assert r.rule_fires == (('rule-1', 'proj'),)
        assert r.fired_rule_ids == ('rule-1',)
        assert r.shown_hashes == ()  # explicit rules never touch content-hash dedup

    def test_apply_gate_does_not_mutate_session(self) -> None:
        # Purity contract: apply_gate reads SessionState and never writes it; the
        # engine commits the returned deltas only on actual surface, so a
        # composer-truncated candidate leaves no phantom fire/cooldown/dedup mark.
        s = SessionState()
        apply_gate([_cand(cid='a', content='advice text')], _anchored(), s, GateConfig())
        assert s.fire_count('a') == 0
        assert not s.was_shown(_content_hash('advice text'))
        assert s.tokens_used == 0
        assert s.last_fired_at == {}
