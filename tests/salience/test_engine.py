"""SalienceEngine - end-to-end firing pipeline.

Composition tests over the runtime order operators see: situation → infer +
explicit-match → gate → compose → commit. Exercises the runtime seams:
the fail-closed floor end-to-end, explicit-rule firing, cross-project refusal,
cooldown/dedup across calls, context-pressure skip, the gate-decides /
engine-commits split, and commit-only-what-renders under compose truncation.
"""
from __future__ import annotations

from datetime import timedelta

from daecore.memory.schema import MemoryRecord, MemoryTier, utc_now
from daecore.salience.engine import SalienceEngine
from daecore.salience.gate import GateConfig, _content_hash
from daecore.salience.situation import SituationVector


def _rec(
    rid,
    content,
    *,
    memory_kind=None,
    trigger=None,
    epistemic_class='canonical',
    validation_status='canonical',
    scope=None,
    action_vector=None,
):
    return MemoryRecord(
        id=rid,
        content=content,
        tier=MemoryTier.LONG,
        memory_kind=memory_kind,
        trigger_condition=trigger,
        epistemic_class=epistemic_class,
        validation_status=validation_status,
        scope=scope,
        action_vector=action_vector,
    )


class _FakeBackend:
    """Injectable RetrievalBackend — items/records (generated memory) + corpus."""

    def __init__(self, *, items=(), records=None, corpus=()):
        self._items = list(items)
        self._records = dict(records or {})
        self._corpus = list(corpus)

    def memory_items(self, query, *, limit):
        return self._items[:limit]

    def load_record(self, memory_id):
        return self._records.get(memory_id)

    def corpus_hits(self, query, *, limit):
        return self._corpus[:limit]


class _RecordingStats:
    """Duck-typed RuleFireStats — captures explicit-fire commits."""

    def __init__(self):
        self.fires = []

    def record_fire(self, rule_id, project_id):
        self.fires.append((rule_id, project_id))


def _situation(
    *,
    session_id='s1',
    zone='ledger',
    prompt='harden the ledger posting',
    recent_edit_paths=('ledger/x.py',),
    context_window_tokens=0,
    estimated_used_tokens=0,
):
    # Anchored by default (recent edit + zone) so corroboration never suppresses
    # single-candidate cases.
    return SituationVector(
        zone=zone,
        prompt=prompt,
        recent_edit_paths=tuple(recent_edit_paths),
        session_id=session_id,
        context_window_tokens=context_window_tokens,
        estimated_used_tokens=estimated_used_tokens,
    )


def _engine(backend, *, scope='proj', rules=(), rule_stats=None, on_fire=None,
            gate_config=None, per_reminder_tokens=None):
    return SalienceEngine(
        backend,
        scope=scope,
        rules_provider=lambda: list(rules),
        rule_stats=rule_stats,
        on_fire=on_fire,
        gate_config=gate_config,
        per_reminder_tokens=per_reminder_tokens,
    )


_PROMOTED = dict(epistemic_class='user_confirmed', validation_status='empirically_validated')


class EngineFiringTests:
    def test_explicit_rule_fires_and_records(self) -> None:
        rule = _rec('rule-1', 'MUST guard the ledger posting rule', memory_kind='procedural',
                    trigger={'zone_match': ['ledger']}, scope='proj', action_vector='require', **_PROMOTED)
        stats = _RecordingStats()
        eng = _engine(_FakeBackend(), rules=[rule], rule_stats=stats)
        res = eng.evaluate(_situation())
        assert res.fired
        assert 'guard the ledger' in res.system_reminder
        assert res.fired_rule_ids == ('rule-1',)
        assert res.fired_record_ids == ()
        assert stats.fires == [('rule-1', 'proj')]

    def test_canonical_inferred_fires(self) -> None:
        rec = _rec('m1', 'canonical inferred guidance for the ledger')
        backend = _FakeBackend(items=[{'memory_id': 'm1', 'composite_score': 0.9}], records={'m1': rec})
        res = _engine(backend).evaluate(_situation())
        assert res.fired
        assert res.fired_record_ids == ('m1',)
        assert res.fired_rule_ids == ()

    def test_near_exhausted_budget_emits_nothing_not_an_overshoot(self) -> None:
        # The gate reserves content-only tokens, but the commit charges the whole
        # rendered reminder (wrapper + prefixes). A budget too small for the
        # rendered reminder must emit nothing rather than commit an over-budget
        # one. The content clears the gate's cheap pre-filter; budget_chars
        # (9*4=36) is under the reserved wrapper, so compose renders empty.
        rec = _rec('m1', 'use decimal')
        backend = _FakeBackend(items=[{'memory_id': 'm1', 'composite_score': 0.9}], records={'m1': rec})
        res = _engine(backend, gate_config=GateConfig(advisory_token_budget=9)).evaluate(_situation())
        assert not res.fired
        assert res.token_cost == 0
        assert 'budget_exhausted' in res.reasons

    def test_below_floor_inferred_never_surfaces(self) -> None:
        below = _rec('m1', 'agent-authored synth advice', epistemic_class='agent_authored',
                     validation_status='unverified')
        backend = _FakeBackend(items=[{'memory_id': 'm1', 'composite_score': 0.95}], records={'m1': below})
        res = _engine(backend).evaluate(_situation())
        assert not res.fired
        assert res.token_cost == 0
        assert 'below_floor' in res.reasons

    def test_corpus_hit_fires_as_canonical(self) -> None:
        # Accepted residual pending the Membrane — corpus fires as canonical.
        backend = _FakeBackend(corpus=[{'chunk_id': 'c1', 'text': 'canonical corpus posting rule', 'score': 0.8}])
        res = _engine(backend).evaluate(_situation())
        assert res.fired
        assert res.fired_record_ids == ('c1',)

    def test_cross_project_rule_refused(self) -> None:
        rule = _rec('rule-x', 'rule from another project', memory_kind='procedural',
                    trigger={'zone_match': ['ledger']}, scope='other-project', **_PROMOTED)
        res = _engine(_FakeBackend(), scope='proj', rules=[rule]).evaluate(_situation())
        assert not res.fired

    def test_cross_project_inferred_refused(self) -> None:
        # The post-merge scope filter (not just the rule-loader) refuses a
        # foreign-scope generated-memory record served by similarity — the
        # production-likely cross-project path (the backend retrieves by
        # similarity, not scope).
        foreign = _rec('m-foreign', 'guidance from another project', scope='other-project')
        backend = _FakeBackend(items=[{'memory_id': 'm-foreign', 'composite_score': 0.9}],
                               records={'m-foreign': foreign})
        res = _engine(backend, scope='proj').evaluate(_situation())
        assert not res.fired

    def test_no_fire_leaves_result_clean(self) -> None:
        below = _rec('m1', 'synth advice', epistemic_class='agent_authored', validation_status='unverified')
        backend = _FakeBackend(items=[{'memory_id': 'm1', 'composite_score': 0.9}], records={'m1': below})
        res = _engine(backend).evaluate(_situation())
        assert not res.fired
        assert res.token_cost == 0
        assert res.fired_rule_ids == () and res.fired_record_ids == ()

    def test_empty_prompt_returns_empty(self) -> None:
        rec = _rec('m1', 'canonical guidance')
        backend = _FakeBackend(items=[{'memory_id': 'm1', 'composite_score': 0.9}], records={'m1': rec})
        res = _engine(backend).evaluate(_situation(prompt=''))
        assert not res.fired

    def test_on_fire_emitter_invoked(self) -> None:
        rec = _rec('m1', 'canonical inferred guidance')
        backend = _FakeBackend(items=[{'memory_id': 'm1', 'composite_score': 0.9}], records={'m1': rec})
        seen = []
        eng = _engine(backend, on_fire=lambda result, situation: seen.append(result))
        eng.evaluate(_situation())
        assert len(seen) == 1 and seen[0].fired


class EngineStateTests:
    def test_explicit_cooldown_across_calls(self) -> None:
        rule = _rec('rule-1', 'guard the ledger', memory_kind='procedural',
                    trigger={'zone_match': ['ledger'], 'cooldown_seconds': 60}, scope='proj', **_PROMOTED)
        eng = _engine(_FakeBackend(), rules=[rule])
        t0 = utc_now()
        assert eng.evaluate(_situation(), now=t0).fired                                  # first fire
        assert not eng.evaluate(_situation(), now=t0 + timedelta(seconds=10)).fired       # in cooldown
        assert eng.evaluate(_situation(), now=t0 + timedelta(seconds=120)).fired          # cooldown elapsed

    def test_inferred_dedup_across_calls(self) -> None:
        rec = _rec('m1', 'canonical guidance shown once')
        backend = _FakeBackend(items=[{'memory_id': 'm1', 'composite_score': 0.9}], records={'m1': rec})
        eng = _engine(backend)
        assert eng.evaluate(_situation()).fired           # first surfaces
        assert not eng.evaluate(_situation()).fired        # same content → deduped this session

    def test_distinct_sessions_isolated(self) -> None:
        rec = _rec('m1', 'canonical guidance')
        backend = _FakeBackend(items=[{'memory_id': 'm1', 'composite_score': 0.9}], records={'m1': rec})
        eng = _engine(backend)
        assert eng.evaluate(_situation(session_id='a')).fired
        assert eng.evaluate(_situation(session_id='b')).fired  # different session, not deduped

    def test_context_pressure_skips(self) -> None:
        rec = _rec('m1', 'canonical guidance')
        backend = _FakeBackend(items=[{'memory_id': 'm1', 'composite_score': 0.9}], records={'m1': rec})
        sit = _situation(context_window_tokens=1000, estimated_used_tokens=700)  # 70% ≥ 60%
        res = _engine(backend).evaluate(sit)
        assert res.skipped is True
        assert res.skip_reason == 'context_pressure_skip'
        assert not res.fired


class EngineCommitTests:
    def test_authoritative_token_cost_matches_reminder(self) -> None:
        rec = _rec('m1', 'canonical guidance for the ledger posting path')
        backend = _FakeBackend(items=[{'memory_id': 'm1', 'composite_score': 0.9}], records={'m1': rec})
        res = _engine(backend).evaluate(_situation())
        assert res.token_cost == max(1, len(res.system_reminder) // 4)

    def test_token_cost_honors_custom_chars_per_token(self) -> None:
        # A custom chars_per_token drives BOTH the compose cap and the charge —
        # one ratio, no budget-vs-charge split.
        rec = _rec('m1', 'canonical guidance for the ledger posting path')
        backend = _FakeBackend(items=[{'memory_id': 'm1', 'composite_score': 0.9}], records={'m1': rec})
        res = _engine(backend, gate_config=GateConfig(chars_per_token=8)).evaluate(_situation())
        assert res.fired
        assert res.token_cost == max(1, len(res.system_reminder) // 8)

    def test_chars_per_token_forwarded_to_compose_cap(self) -> None:
        # The compose CAP (not just the charge) must use the engine's
        # chars_per_token. With per_reminder_tokens=30 + cpt=8 the budget is 240
        # chars, so a 200-char candidate renders IN FULL; if the engine failed to
        # forward cpt, render would fall back to its default 4 (budget 120) and
        # truncate it. This pins the cap-forwarding regression guard.
        content = 'C' * 200
        rec = _rec('m1', content)
        backend = _FakeBackend(items=[{'memory_id': 'm1', 'composite_score': 0.9}], records={'m1': rec})
        res = _engine(backend, gate_config=GateConfig(chars_per_token=8),
                      per_reminder_tokens=30).evaluate(_situation())
        assert res.fired
        assert content in res.system_reminder    # full content → cap used cpt=8 (240 chars)
        assert '…' not in res.system_reminder     # not truncated (would be, at the default ratio 4)

    def test_compose_truncation_commits_only_rendered(self) -> None:
        # Two distinct canonical candidates, tiny per-reminder cap → only the first
        # renders, so only the first is committed as fired (no phantom for the
        # truncated-away second).
        a = _rec('a', 'A' * 300)
        b = _rec('b', 'B' * 300)
        backend = _FakeBackend(
            items=[{'memory_id': 'a', 'composite_score': 0.95}, {'memory_id': 'b', 'composite_score': 0.9}],
            records={'a': a, 'b': b},
        )
        eng = _engine(backend, per_reminder_tokens=30)
        res = eng.evaluate(_situation())  # 30 tok ≈ 120-char body
        assert res.fired
        assert len(res.fired_record_ids) == 1            # only the first rendered
        # Authoritative cost = the single truncated reminder (~43 tok), far below
        # both candidates rendered in full (~166 tok) — proves truncation.
        assert res.token_cost < 100
        # Both sides of the commit contract: the rendered candidate IS marked
        # shown; the truncated-away candidate left NO dedup mark (no phantom).
        session = eng._sessions.get_or_create('s1')
        assert session.was_shown(_content_hash('A' * 300))
        assert not session.was_shown(_content_hash('B' * 300))

    def test_explicit_dedup_split_preserved_end_to_end(self) -> None:
        # Two distinct explicit rules with identical content + cooldown 0 → BOTH
        # fire (content-hash dedup must not neuter the cooldown lane).
        ra = _rec('rule-a', 'same rule text', memory_kind='procedural',
                  trigger={'zone_match': ['ledger']}, scope='proj', **_PROMOTED)
        rb = _rec('rule-b', 'same rule text', memory_kind='procedural',
                  trigger={'zone_match': ['ledger']}, scope='proj', **_PROMOTED)
        res = _engine(_FakeBackend(), rules=[ra, rb]).evaluate(_situation())
        assert set(res.fired_rule_ids) == {'rule-a', 'rule-b'}

    def test_refresh_rules_reloads_registry(self) -> None:
        rules = []
        eng = SalienceEngine(_FakeBackend(), scope='proj', rules_provider=lambda: list(rules))
        assert not eng.evaluate(_situation()).fired  # no rules yet
        rules.append(_rec('rule-1', 'guard the ledger', memory_kind='procedural',
                          trigger={'zone_match': ['ledger']}, scope='proj', **_PROMOTED))
        assert not eng.evaluate(_situation()).fired  # cached empty registry — still no fire
        eng.refresh_rules()
        assert eng.evaluate(_situation()).fired       # reloaded → fires

    def test_unverified_hash_no_drift_between_decide_and_commit(self) -> None:
        # The engine commits dedup via the SAME _content_hash the gate reads, so a
        # second identical eval dedups (proves decide/commit hash parity).
        rec = _rec('m1', '  spaced   guidance  ')
        backend = _FakeBackend(items=[{'memory_id': 'm1', 'composite_score': 0.9}], records={'m1': rec})
        eng = _engine(backend)
        first = eng.evaluate(_situation())
        assert first.fired
        session = eng._sessions.get_or_create('s1')
        assert session.was_shown(_content_hash('  spaced   guidance  '))


class EngineApiTests:
    """The public surface the daemon + reconciler wire against."""

    def test_set_on_fire_rewires_callback(self) -> None:
        rule = _rec('rule-1', 'guard the ledger', memory_kind='procedural',
                    trigger={'zone_match': ['ledger']}, scope='proj', **_PROMOTED)
        eng = _engine(_FakeBackend(), rules=[rule])  # on_fire defaults to None
        fired = []
        eng.set_on_fire(lambda result, situation: fired.append(result))
        res = eng.evaluate(_situation())
        assert res.fired and len(fired) == 1 and fired[0] is res

    def test_set_on_fire_none_silences(self) -> None:
        rule = _rec('rule-1', 'guard the ledger', memory_kind='procedural',
                    trigger={'zone_match': ['ledger']}, scope='proj', **_PROMOTED)
        seen = []
        eng = _engine(_FakeBackend(), rules=[rule], on_fire=lambda r, s: seen.append(r))
        eng.set_on_fire(None)
        assert eng.evaluate(_situation()).fired
        assert seen == []  # rewired to None → no callback fires

    def test_rule_inventory_shape(self) -> None:
        rule = _rec('R1', 'guard the ledger', memory_kind='procedural',
                    trigger={'zone_match': ['ledger']}, scope='proj', **_PROMOTED)
        inv = _engine(_FakeBackend(), scope='proj', rules=[rule]).rule_inventory()
        assert len(inv) == 1
        assert inv[0]['rule_id'] == 'R1' and inv[0]['project_id'] == 'proj'
        assert 'observed_at' in inv[0]

    def test_scope_and_rule_stats_properties(self) -> None:
        stats = _RecordingStats()
        eng = _engine(_FakeBackend(), scope='proj-A', rule_stats=stats)
        assert eng.scope == 'proj-A'
        assert eng.rule_stats is stats


class EngineConcurrencyTests:
    def test_concurrent_same_session_fires_only_once(self) -> None:
        # The daemon serves evaluate off a thread pool. With max_fires_per_session=1
        # and the per-session lock, exactly ONE of N concurrent same-session
        # evaluations commits the fire; the rest observe the committed count and
        # drop. Without the lock this read-gate-commit could double-spend.
        import threading

        rule = _rec('rule-1', 'guard the ledger', memory_kind='procedural',
                    trigger={'zone_match': ['ledger'], 'max_fires_per_session': 1},
                    scope='proj', **_PROMOTED)
        eng = _engine(_FakeBackend(), rules=[rule])
        results: list = []
        results_lock = threading.Lock()
        barrier = threading.Barrier(8)

        def _fire() -> None:
            barrier.wait()  # release all threads together to maximize overlap
            res = eng.evaluate(_situation(session_id='shared'))
            with results_lock:
                results.append(res)

        threads = [threading.Thread(target=_fire) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert sum(1 for r in results if r.fired) == 1
        assert eng._sessions.get_or_create('shared').fire_count('rule-1') == 1
