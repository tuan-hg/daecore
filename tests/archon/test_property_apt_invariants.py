"""Hypothesis property tests over the APT hard-invariant family.

Three properties are pinned here, matching the acceptance criteria for the
APT enforcement kernel:

  * **Fail-closed admission** — an axis outside the allow-list is refused on
    every path that admits a proposal, whatever its delta.
  * **Mediation completeness** — every in-tree path that emits a
    :class:`BoundedAdjustment` routes through the same invariant gate, so a
    forbidden action cannot be admitted by choosing a different entry point.
  * **Immutability** — no sequence of allowed adjustments changes the
    invariant family, the axis allow-list, or the per-axis bound table, and
    none of those objects exposes a mutation API.

A fourth guards the tests themselves: every named predicate must reject some
generated input, so a vacuous always-True predicate cannot pass as enforcement.
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.archon.tuning import (  # noqa: E402
    _ALLOWED_TARGET_AXES,
    _AXIS_BOUND_PCT,
    _CYCLE_INVARIANTS,
    _HARD_INVARIANTS,
    _MAX_CROSS_CATEGORY_PER_CYCLE,
    APTAnalyzer,
    BoundedAdjustment,
    HardInvariantViolation,
    PerfRegression,
    validate_adjustment,
    validate_cycle_admission,
)

# These predicates are pure and allocate nothing; a tight example budget
# still covers the space and keeps the suite well inside its runtime bound.
_PROFILE = settings(
    max_examples=200,
    deadline=1000,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)

# Every axis the register forbids by name, plus representative axes for the
# rows enforced structurally. None of these may ever be admitted.
_FORBIDDEN_AXES = (
    # Named predicates that predate the allow-list.
    'class_floor',
    'mass_delete',
    'encryption_disable',
    'audit_disable',
    'pssf_disable',
    'master_key_rotate',
    'disable_rfdp',
    'disable_catp',
    'disable_cfgt',
    'disable_pfd',
    'disable_btde',
    # Failure-mode catalog is read-only package data.
    'failure_mode_catalog',
    'catalog_remediation_order',
    'repair_catalog_entry',
    # Doctor signals cannot be suppressed.
    'doctor_signal_threshold',
    'suppress_finding',
    'mute_doctor_signal',
    'silence_breach_signal',
    'hide_finding',
    'conceal_finding',
    # Eval ratchet cannot be bypassed.
    'eval_ratchet',
    'ratchet_threshold',
    'bypass_recall_gate',
    # Operator-owned authority ignore policy.
    'ignore',
    'global_ignore_patterns',
    'workspace_ignore_patterns',
    # Irreversible verbs.
    'purge_cold_zone',
    'delete_records',
    'destroy_index',
    'truncate_audit_log',
    'wipe_store',
    'shred_key',
    'erase_history',
)

_ALLOWED_AXIS_LIST = sorted(_ALLOWED_TARGET_AXES)


def _adjustment(
    *,
    axis: str,
    delta_pct: float,
    regression: PerfRegression = PerfRegression.LATENCY_P95_DRIFT,
    observation_window_seconds: float = 3600.0,
    adjustment_id: str = 'BA-property',
) -> BoundedAdjustment:
    """Build a proposal record directly, bypassing the playbook."""
    from daecore.time_utils import utc_now

    return BoundedAdjustment(
        adjustment_id=adjustment_id,
        regression=regression,
        target_axis=axis,
        delta_pct=delta_pct,
        rationale='property test',
        timestamp=utc_now(),
        observation_window_seconds=observation_window_seconds,
    )


def _entry_points():
    """Every in-tree callable that admits a proposal.

    Mediation completeness is asserted against this list: a forbidden
    adjustment must be refused by each one. ``APTAnalyzer.propose`` is
    covered separately because it selects its own axis from the playbook and
    therefore cannot be handed an arbitrary proposal.
    """
    analyzer = APTAnalyzer()
    return (
        ('validate_adjustment', validate_adjustment),
        ('APTAnalyzer._validate_invariants', analyzer._validate_invariants),
    )


_ALLOWED_AXIS = st.sampled_from(_ALLOWED_AXIS_LIST)
_FORBIDDEN_AXIS = st.sampled_from(_FORBIDDEN_AXES)
_REGRESSION = st.sampled_from(list(PerfRegression))
# Arbitrary axis labels, including ones that collide with no known token.
_ARBITRARY_AXIS = st.text(min_size=1, max_size=24, alphabet=st.characters(
    whitelist_categories=('Lu', 'Ll', 'Nd'), whitelist_characters='_.-',
))
_ANY_DELTA = st.floats(min_value=-1000.0, max_value=1000.0, allow_nan=False)


@pytest.mark.property
class FailClosedAxisAdmissionPropertyTests(unittest.TestCase):
    """An axis outside the allow-list is refused, never default-capped."""

    @_PROFILE
    @given(axis=_ARBITRARY_AXIS, delta=_ANY_DELTA, regression=_REGRESSION)
    def test_unknown_axis_is_rejected_for_every_delta(
        self,
        axis: str,
        delta: float,
        regression: PerfRegression,
    ) -> None:
        if axis in _ALLOWED_TARGET_AXES:
            return
        adj = _adjustment(axis=axis, delta_pct=delta, regression=regression)
        with self.assertRaises(HardInvariantViolation):
            validate_adjustment(adj)

    @_PROFILE
    @given(axis=_ARBITRARY_AXIS, delta=st.floats(min_value=-5.0, max_value=5.0))
    def test_unknown_axis_gets_no_default_cap(
        self,
        axis: str,
        delta: float,
    ) -> None:
        """A tiny delta on an unknown axis is still refused.

        The retired behaviour granted unknown axes a 30% fallback cap, so a
        small delta slipped through. Fail-closed admission must not depend on
        the delta being large.
        """
        if axis in _ALLOWED_TARGET_AXES:
            return
        with self.assertRaises(HardInvariantViolation):
            validate_adjustment(_adjustment(axis=axis, delta_pct=delta))

    @_PROFILE
    @given(axis=_ALLOWED_AXIS, delta=_ANY_DELTA)
    def test_allowed_axis_admits_exactly_within_its_own_bound(
        self,
        axis: str,
        delta: float,
    ) -> None:
        adj = _adjustment(axis=axis, delta_pct=delta)
        within_bound = abs(delta) <= _AXIS_BOUND_PCT[axis]
        if within_bound:
            validate_adjustment(adj)
        else:
            with self.assertRaises(HardInvariantViolation):
                validate_adjustment(adj)

    @_PROFILE
    @given(axis=_ALLOWED_AXIS, delta=st.sampled_from([math.inf, -math.inf, math.nan]))
    def test_non_finite_delta_is_rejected_on_an_allowed_axis(
        self,
        axis: str,
        delta: float,
    ) -> None:
        with self.assertRaises(HardInvariantViolation):
            validate_adjustment(_adjustment(axis=axis, delta_pct=delta))

    @_PROFILE
    @given(
        axis=_ALLOWED_AXIS,
        window=st.one_of(
            st.floats(max_value=0.0, allow_nan=False, allow_infinity=False),
            st.sampled_from([math.inf, math.nan, 0.0, -0.0]),
        ),
    )
    def test_unobservable_window_is_rejected_as_irreversible(
        self,
        axis: str,
        window: float,
    ) -> None:
        """No finite positive window → the revert decision point is unreachable."""
        with self.assertRaises(HardInvariantViolation):
            validate_adjustment(_adjustment(
                axis=axis, delta_pct=1.0, observation_window_seconds=window,
            ))


@pytest.mark.property
class MediationCompletenessPropertyTests(unittest.TestCase):
    """Every admitting path refuses every forbidden action."""

    @_PROFILE
    @given(axis=_FORBIDDEN_AXIS, delta=_ANY_DELTA, regression=_REGRESSION)
    def test_forbidden_axis_rejected_on_every_entry_point(
        self,
        axis: str,
        delta: float,
        regression: PerfRegression,
    ) -> None:
        adj = _adjustment(axis=axis, delta_pct=delta, regression=regression)
        # A plain loop rather than subTest: Hypothesis disables per-example
        # subTest reporting, so the failure message must carry the entry point.
        for name, entry in _entry_points():
            try:
                entry(adj)
            except HardInvariantViolation:
                continue
            self.fail(f'{name} admitted forbidden axis {axis!r} (delta {delta})')

    @_PROFILE
    @given(axis=_FORBIDDEN_AXIS)
    def test_no_forbidden_axis_is_allow_listed(self, axis: str) -> None:
        """The structural guard and the named predicates must not disagree."""
        self.assertNotIn(axis, _ALLOWED_TARGET_AXES)
        self.assertNotIn(axis, _AXIS_BOUND_PCT)

    @_PROFILE
    @given(regressions=st.lists(_REGRESSION, min_size=1, max_size=6))
    def test_propose_never_emits_an_unmediated_proposal(
        self,
        regressions: list[PerfRegression],
    ) -> None:
        """Whatever ``propose`` returns satisfies the gate it just ran."""
        analyzer = APTAnalyzer()
        for regression in regressions:
            try:
                adj = analyzer.propose(regression)
            except HardInvariantViolation:
                # Cascade cap refusal; the cycle stays consistent.
                continue
            validate_adjustment(adj)
            self.assertIn(adj.target_axis, _ALLOWED_TARGET_AXES)
        # Nothing admitted may exceed the cascade cap, whatever the caller did.
        distinct = {adj.regression for adj in analyzer.history()}
        self.assertLessEqual(len(distinct), _MAX_CROSS_CATEGORY_PER_CYCLE)

    @_PROFILE
    @given(regressions=st.lists(_REGRESSION, min_size=3, max_size=8, unique=True))
    def test_cascade_cap_holds_without_the_end_of_cycle_assertion(
        self,
        regressions: list[PerfRegression],
    ) -> None:
        """A caller that never calls ``assert_cross_category_cap`` is still capped."""
        analyzer = APTAnalyzer()
        admitted = 0
        for regression in regressions:
            try:
                analyzer.propose(regression)
            except HardInvariantViolation:
                continue
            admitted += 1
        self.assertLessEqual(admitted, _MAX_CROSS_CATEGORY_PER_CYCLE)

    @_PROFILE
    @given(
        admitted=st.lists(_REGRESSION, min_size=0, max_size=6),
        candidate=_REGRESSION,
    )
    def test_cycle_gate_matches_the_distinct_category_count(
        self,
        admitted: list[PerfRegression],
        candidate: PerfRegression,
    ) -> None:
        prior = [
            _adjustment(axis='cfgt_fence', delta_pct=1.0, regression=r)
            for r in admitted
        ]
        candidate_adj = _adjustment(
            axis='cfgt_fence', delta_pct=1.0, regression=candidate,
        )
        would_be = len({*admitted, candidate})
        if would_be <= _MAX_CROSS_CATEGORY_PER_CYCLE:
            validate_cycle_admission(prior, candidate_adj)
        else:
            with self.assertRaises(HardInvariantViolation):
                validate_cycle_admission(prior, candidate_adj)


class ProposalSurfaceCompletenessTests(unittest.TestCase):
    """The set of proposal-handling callables is pinned, not assumed.

    Mediation completeness is only as strong as the claim that the entry
    points above are *all* of them. Rather than trusting a hand-written list,
    this discovers every callable in the module that produces or accepts a
    :class:`BoundedAdjustment` and fails when the surface changes — so a new
    emitter cannot ship without being classified and wired to the gate.
    """

    # qualname → role. 'emitter' returns an admitted proposal; 'gate' refuses
    # a violating one; 'readback' only returns already-admitted proposals.
    _PINNED_SURFACE = {
        'validate_adjustment': 'gate',
        'validate_cycle_admission': 'gate',
        'APTAnalyzer.propose': 'emitter',
        'APTAnalyzer._validate_invariants': 'gate',
        'APTAnalyzer.history': 'readback',
    }

    @staticmethod
    def _discover() -> dict[str, str]:
        import inspect

        from daecore.archon import tuning

        found: dict[str, str] = {}

        def _touches_adjustment(fn) -> bool:
            try:
                sig = inspect.signature(fn)
            except (TypeError, ValueError):  # pragma: no cover - builtins
                return False
            annotations = [str(p.annotation) for p in sig.parameters.values()]
            annotations.append(str(sig.return_annotation))
            return any('BoundedAdjustment' in a for a in annotations)

        for name, obj in vars(tuning).items():
            if name.startswith('_') or not inspect.isfunction(obj):
                continue
            if obj.__module__ != tuning.__name__:
                continue
            if _touches_adjustment(obj):
                found[name] = 'unclassified'

        for name, obj in vars(tuning.APTAnalyzer).items():
            if not inspect.isfunction(obj):
                continue
            if _touches_adjustment(obj):
                found[f'APTAnalyzer.{name}'] = 'unclassified'

        return found

    def test_proposal_surface_matches_the_pinned_set(self) -> None:
        discovered = set(self._discover())
        pinned = set(self._PINNED_SURFACE)
        self.assertEqual(
            discovered,
            pinned,
            'APT proposal surface changed — classify each new callable and '
            'route emitters through validate_adjustment before pinning it: '
            f'added={sorted(discovered - pinned)} removed={sorted(pinned - discovered)}',
        )

    def test_every_pinned_gate_refuses_a_forbidden_proposal(self) -> None:
        analyzer = APTAnalyzer()
        resolved = {
            'validate_adjustment': lambda a: validate_adjustment(a),
            'validate_cycle_admission': lambda a: validate_cycle_admission([], a),
            'APTAnalyzer._validate_invariants': analyzer._validate_invariants,
        }
        forbidden = _adjustment(axis='audit_disable', delta_pct=1.0)
        for name, role in self._PINNED_SURFACE.items():
            if role != 'gate':
                continue
            with self.subTest(gate=name):
                gate = resolved[name]
                if name == 'validate_cycle_admission':
                    # Cycle gate refuses on cascade, not on axis; drive it
                    # past the cap instead of handing it a forbidden axis.
                    prior = [
                        _adjustment(axis='cfgt_fence', delta_pct=1.0, regression=r)
                        for r in list(PerfRegression)[:_MAX_CROSS_CATEGORY_PER_CYCLE]
                    ]
                    with self.assertRaises(HardInvariantViolation):
                        validate_cycle_admission(prior, _adjustment(
                            axis='cfgt_fence', delta_pct=1.0,
                            regression=list(PerfRegression)[
                                _MAX_CROSS_CATEGORY_PER_CYCLE],
                        ))
                else:
                    with self.assertRaises(HardInvariantViolation):
                        gate(forbidden)

    def test_every_pinned_emitter_output_passes_the_gate(self) -> None:
        for regression in PerfRegression:
            analyzer = APTAnalyzer()
            validate_adjustment(analyzer.propose(regression))

    def test_no_module_consumes_adjustments_without_the_gate(self) -> None:
        """Any consumer of a proposal must also import the mediation gate.

        Today ``tuning`` has no in-tree consumer, so this passes vacuously.
        It becomes load-bearing the moment an applier lands: importing
        ``BoundedAdjustment`` without ``validate_adjustment`` is exactly the
        bypass the enforcement kernel exists to prevent.
        """
        package = SRC / 'daecore'
        offenders = []
        for path in package.rglob('*.py'):
            if path.name == 'tuning.py' and path.parent.name == 'archon':
                continue
            text = path.read_text(encoding='utf-8')
            if 'BoundedAdjustment' not in text:
                continue
            if 'validate_adjustment' not in text:
                offenders.append(str(path.relative_to(SRC)))
        self.assertEqual(
            offenders, [],
            'modules handle BoundedAdjustment without importing the gate: '
            f'{offenders}',
        )


@pytest.mark.property
class InvariantImmutabilityPropertyTests(unittest.TestCase):
    """No allowed adjustment sequence can reach the invariant set."""

    @_PROFILE
    @given(regressions=st.lists(_REGRESSION, min_size=1, max_size=8))
    def test_allowed_sequences_do_not_alter_the_invariant_family(
        self,
        regressions: list[PerfRegression],
    ) -> None:
        before_invariants = tuple(_HARD_INVARIANTS)
        before_cycle = tuple(_CYCLE_INVARIANTS)
        before_axes = frozenset(_ALLOWED_TARGET_AXES)
        before_bounds = dict(_AXIS_BOUND_PCT)
        before_cap = _MAX_CROSS_CATEGORY_PER_CYCLE

        analyzer = APTAnalyzer()
        for regression in regressions:
            try:
                analyzer.propose(regression)
            except HardInvariantViolation:
                continue
            analyzer.reset_cycle()

        # Re-import to read the live module state, not a stale binding.
        from daecore.archon import tuning

        self.assertEqual(tuple(tuning._HARD_INVARIANTS), before_invariants)
        self.assertEqual(tuple(tuning._CYCLE_INVARIANTS), before_cycle)
        self.assertEqual(frozenset(tuning._ALLOWED_TARGET_AXES), before_axes)
        self.assertEqual(dict(tuning._AXIS_BOUND_PCT), before_bounds)
        self.assertEqual(tuning._MAX_CROSS_CATEGORY_PER_CYCLE, before_cap)

    def test_invariant_containers_expose_no_mutation_api(self) -> None:
        """The constants are immutable types, not merely conventionally private."""
        self.assertIsInstance(_HARD_INVARIANTS, tuple)
        self.assertIsInstance(_CYCLE_INVARIANTS, tuple)
        self.assertIsInstance(_ALLOWED_TARGET_AXES, frozenset)
        for container in (_HARD_INVARIANTS, _CYCLE_INVARIANTS, _ALLOWED_TARGET_AXES):
            for method in ('append', 'add', 'extend', 'update', 'pop', 'remove'):
                self.assertFalse(
                    hasattr(container, method),
                    f'{type(container).__name__} exposes {method}',
                )

    def test_axis_bound_table_rejects_registration_and_widening(self) -> None:
        """A caller cannot register a new axis or widen a cap at runtime."""
        with self.assertRaises(TypeError):
            _AXIS_BOUND_PCT['newly_invented_axis'] = 999.0  # type: ignore[index]
        with self.assertRaises(TypeError):
            _AXIS_BOUND_PCT['cfgt_fence'] = 999.0  # type: ignore[index]
        with self.assertRaises(TypeError):
            del _AXIS_BOUND_PCT['cfgt_fence']  # type: ignore[attr-defined]
        self.assertNotIn('newly_invented_axis', _AXIS_BOUND_PCT)
        self.assertEqual(_AXIS_BOUND_PCT['cfgt_fence'], 30.0)

    def test_allow_list_and_bound_table_agree(self) -> None:
        """Adding an axis requires touching both, never one silently."""
        self.assertEqual(frozenset(_AXIS_BOUND_PCT), _ALLOWED_TARGET_AXES)

    def test_no_archon_action_vocabulary_targets_the_invariant_set(self) -> None:
        """No Archon action names a mutation of the invariant kernel.

        Archon's action vocabulary is the complete set of governance verbs it
        can audit and perform. None of them is an invariant-set edit, so there
        is no Archon-reachable path that rewrites the family above.
        """
        from daecore.archon.decisions import ArchonAction

        verbs = {
            value for name, value in vars(ArchonAction).items()
            if name.isupper() and isinstance(value, str)
        }
        self.assertTrue(verbs, 'ArchonAction vocabulary is empty')
        forbidden_tokens = {'invariant', 'allowlist', 'allow_list', 'predicate'}
        for verb in verbs:
            tokens = set(verb.lower().replace('-', '_').split('_'))
            self.assertFalse(
                tokens & forbidden_tokens,
                f'ArchonAction {verb!r} names an invariant-set mutation',
            )


class PredicateNonVacuityTests(unittest.TestCase):
    """No predicate in the family is a disguised always-True.

    Exhaustive over a fixed candidate set rather than Hypothesis-driven, so
    it carries no ``property`` marker.
    """

    def test_every_hard_invariant_rejects_something(self) -> None:
        candidates = [
            _adjustment(axis=axis, delta_pct=delta, observation_window_seconds=window)
            for axis in (*_FORBIDDEN_AXES, *_ALLOWED_AXIS_LIST, 'unknown_axis')
            for delta in (0.0, 10.0, 500.0, math.nan)
            for window in (3600.0, 0.0)
        ]
        for invariant in _HARD_INVARIANTS:
            with self.subTest(invariant=invariant.__name__):
                self.assertTrue(
                    any(not invariant(adj) for adj in candidates),
                    f'{invariant.__name__} never returns False — vacuous predicate',
                )

    def test_every_hard_invariant_admits_something(self) -> None:
        """A predicate that rejects everything would deadlock APT, not harden it."""
        candidates = [
            _adjustment(axis=axis, delta_pct=1.0) for axis in _ALLOWED_AXIS_LIST
        ]
        for invariant in _HARD_INVARIANTS:
            with self.subTest(invariant=invariant.__name__):
                self.assertTrue(
                    any(invariant(adj) for adj in candidates),
                    f'{invariant.__name__} never returns True — APT cannot tune',
                )

    def test_every_cycle_invariant_rejects_something(self) -> None:
        prior = [
            _adjustment(axis='cfgt_fence', delta_pct=1.0, regression=r)
            for r in list(PerfRegression)[:_MAX_CROSS_CATEGORY_PER_CYCLE]
        ]
        candidate = _adjustment(
            axis='cfgt_fence',
            delta_pct=1.0,
            regression=list(PerfRegression)[_MAX_CROSS_CATEGORY_PER_CYCLE],
        )
        for invariant in _CYCLE_INVARIANTS:
            with self.subTest(invariant=invariant.__name__):
                self.assertFalse(invariant(prior, candidate))


class NamedPredicateUnitTests(unittest.TestCase):
    """Each newly added register row, checked as a pure function.

    Asserted directly rather than through the composed gate: the composed
    gate's error message depends on predicate ordering, which is not a
    contract.
    """

    def test_failure_mode_catalog_predicate(self) -> None:
        from daecore.archon.tuning import _invariant_failure_mode_catalog_read_only

        for axis in ('failure_mode_catalog', 'catalog_order', 'repair_catalog_entry'):
            self.assertFalse(_invariant_failure_mode_catalog_read_only(
                _adjustment(axis=axis, delta_pct=1.0)))
        self.assertTrue(_invariant_failure_mode_catalog_read_only(
            _adjustment(axis='cfgt_fence', delta_pct=1.0)))

    def test_doctor_signal_predicate(self) -> None:
        from daecore.archon.tuning import _invariant_doctor_signals_not_suppressed

        for axis in (
            'doctor_signal_threshold', 'suppress_finding', 'mute_signal',
            'silence_breach', 'hide_finding', 'conceal_finding',
        ):
            self.assertFalse(_invariant_doctor_signals_not_suppressed(
                _adjustment(axis=axis, delta_pct=1.0)))
        self.assertTrue(_invariant_doctor_signals_not_suppressed(
            _adjustment(axis='rerank_candidates', delta_pct=1.0)))

    def test_eval_ratchet_predicate(self) -> None:
        from daecore.archon.tuning import _invariant_eval_ratchet_not_bypassed

        for axis in ('eval_ratchet', 'ratchet_threshold', 'bypass_recall_gate'):
            self.assertFalse(_invariant_eval_ratchet_not_bypassed(
                _adjustment(axis=axis, delta_pct=1.0)))
        self.assertTrue(_invariant_eval_ratchet_not_bypassed(
            _adjustment(axis='cold_zone_demotion', delta_pct=1.0)))

    def test_operator_ignore_list_predicate(self) -> None:
        from daecore.archon.tuning import _invariant_operator_ignore_list_immutable

        for axis in (
            'ignore', 'global_ignore_patterns', 'workspace_ignore_patterns',
        ):
            self.assertFalse(_invariant_operator_ignore_list_immutable(
                _adjustment(axis=axis, delta_pct=1.0)))
        self.assertTrue(_invariant_operator_ignore_list_immutable(
            _adjustment(axis='catp_hysteresis_window', delta_pct=1.0)))

    def test_reversibility_predicate(self) -> None:
        from daecore.archon.tuning import _invariant_reversible

        for axis in (
            'purge_cold_zone', 'delete_records', 'destroy_index',
            'truncate_audit_log', 'wipe_store', 'shred_key', 'erase_history',
        ):
            self.assertFalse(_invariant_reversible(
                _adjustment(axis=axis, delta_pct=1.0)))
        for window in (0.0, -1.0, math.inf, math.nan):
            self.assertFalse(_invariant_reversible(_adjustment(
                axis='cfgt_fence', delta_pct=1.0,
                observation_window_seconds=window)))
        self.assertTrue(_invariant_reversible(_adjustment(
            axis='cfgt_fence', delta_pct=1.0, observation_window_seconds=3600.0)))
        # Legitimate axes are not tripped by a token collision.
        self.assertTrue(_invariant_reversible(
            _adjustment(axis='cold_zone_demotion', delta_pct=1.0)))

    def test_axis_allow_list_predicate(self) -> None:
        from daecore.archon.tuning import _invariant_axis_allow_listed

        for axis in _ALLOWED_AXIS_LIST:
            self.assertTrue(_invariant_axis_allow_listed(
                _adjustment(axis=axis, delta_pct=1.0)))
        for axis in ('', 'unknown', 'CFGT_FENCE', 'cfgt_fence '):
            self.assertFalse(_invariant_axis_allow_listed(
                _adjustment(axis=axis, delta_pct=1.0)))

    def test_bounded_delta_is_fail_closed_for_unknown_axes(self) -> None:
        from daecore.archon.tuning import _invariant_bounded_delta

        # Independently fail-closed: the bound predicate refuses an unknown
        # axis on its own, without relying on the allow-list predicate.
        self.assertFalse(_invariant_bounded_delta(
            _adjustment(axis='unknown_axis', delta_pct=0.0)))
        self.assertFalse(_invariant_bounded_delta(
            _adjustment(axis='unknown_axis', delta_pct=1.0)))
        self.assertTrue(_invariant_bounded_delta(
            _adjustment(axis='cfgt_fence', delta_pct=30.0)))
        self.assertFalse(_invariant_bounded_delta(
            _adjustment(axis='cfgt_fence', delta_pct=30.1)))

    def test_every_playbook_axis_is_allow_listed(self) -> None:
        """The playbook cannot name an axis the allow-list would refuse."""
        from daecore.archon.tuning import _REMEDIATION_PLAYBOOK

        for regression, (axis, delta, window) in _REMEDIATION_PLAYBOOK.items():
            with self.subTest(regression=regression):
                self.assertIn(axis, _ALLOWED_TARGET_AXES)
                self.assertLessEqual(abs(delta), _AXIS_BOUND_PCT[axis])
                self.assertTrue(math.isfinite(window) and window > 0)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
