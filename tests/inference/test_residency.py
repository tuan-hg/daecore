"""Pure residency-decision tests: literal inputs, hand-computed oracles.

Every expected ``(mode, rule)`` below is computed BY HAND from the pinned
footprints/reserves/thresholds, never re-derived from the implementation, so a
logic inversion in ``decide`` cannot make a test pass. Boundary members are kept
explicit (exactly-at-fit, one-unit-below, quantization straddle) and failure
messages name the rule id so a regression pins the branch that moved.

Pinned anchors used across the oracles (MiB):
    EMBEDDER_WORKING=1536  CLASSIFIER_WORKING=1434  CLASSIFIER_IDLE=571
    coresident_need = 1536 + 571 = 2107
    sequential_need = max(1536, 1434) = 1536
    QUANTUM=256   CORESIDENT_MIN_TOTAL=12288 (12 GiB)   UNKNOWN_FREE_MIN_TOTAL=16384 (16 GiB)
    RAM need: CORESIDENT=2970  SEQUENTIAL=1536  SEQUENTIAL_CPU_CLASSIFIER=1536  OFFLINE=0
"""
from __future__ import annotations

import json
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.inference import residency as residency_module  # noqa: E402
from daecore.inference.accelerator import MemorySnapshot  # noqa: E402
from daecore.inference.residency import (  # noqa: E402
    BuildClass,
    ResidencyDecision,
    ResidencyEscalationRequired,
    ResidencyMode,
    ResidencyProfile,
    decide,
    load_residency_profile,
    resolve_reserves,
    save_residency_profile,
)


def snap(
    *,
    vfree=None,
    vtotal=None,
    ram_avail=None,
    ram_total=None,
    vsrc="pynvml",
    rsrc="psutil",
) -> MemorySnapshot:
    """Build a MemorySnapshot with only the fields a case cares about.

    ``ram_avail=None`` deliberately disables the RAM leg so VRAM-branch tests
    isolate the VRAM logic; RAM-leg tests supply it explicitly.
    """
    return MemorySnapshot(
        vram_total_mb=vtotal,
        vram_free_mb=vfree,
        vram_source=vsrc if vfree is not None or vtotal is not None else "none",
        ram_total_mb=ram_total,
        ram_available_mb=ram_avail,
        ram_source=rsrc if ram_avail is not None else "none",
    )


# ---------------------------------------------------------------------------
# CORESIDENT + quantization straddle
# ---------------------------------------------------------------------------

def test_coresident_roomy_clear_fit():
    """Behavior: ample free VRAM on a roomy (>=12 GiB) host keeps both models
    resident. Defect caught: a flipped coresident inequality or a wrong roomy
    gate. Existing suite misses it: no residency decision test exists at all.
    Mutation that kills it: change ``coresident_need <= budget`` to ``<`` at the
    clear-fit point (still passes) — no; instead flip the gate to SEQUENTIAL."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=8192, vtotal=24576),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is ResidencyMode.CORESIDENT, dec.rule
    assert dec.rule == "coresident-roomy", dec.rule
    assert dec.quantized_free_mb == 8192.0
    assert dec.profile_used is False
    assert dec.override is None


def test_coresident_exactly_at_quantized_fit():
    """Boundary: free quantizes to 3328; 3328-1024=2304 >= coresident_need 2107
    -> CORESIDENT. One quantum band lower flips it (next test). Mutation killed:
    reserve applied with the wrong sign, or coresident_need mis-set."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=3328, vtotal=24576),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is ResidencyMode.CORESIDENT, dec.rule
    assert dec.rule == "coresident-roomy", dec.rule
    assert dec.quantized_free_mb == 3328.0


def test_quantize_down_one_below_flips_coresident_to_sequential():
    """Behavior: free VRAM is quantized DOWN to 256-MiB steps before the fit
    check, so jitter cannot promote a borderline host to coresident. free=3327
    -> qfree=3072 (NOT 3328); 3072-1024=2048 < 2107 -> SEQUENTIAL. Defect caught:
    dropping quantization (raw 3327-1024=2303 >= 2107 would say CORESIDENT) or
    quantizing UP (ceil -> 3328 -> CORESIDENT). Either mutation flips this to
    CORESIDENT and fails. The existing suite has no quantization coverage for
    residency."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=3327, vtotal=24576),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is ResidencyMode.SEQUENTIAL, dec.rule
    assert dec.rule == "sequential-fit", dec.rule
    assert dec.quantized_free_mb == 3072.0


# ---------------------------------------------------------------------------
# Profile widens on constrained/unknown-total hosts, never narrows
# ---------------------------------------------------------------------------

def test_constrained_total_without_profile_is_sequential_not_coresident():
    """Behavior: on an 8-GiB host free momentarily fits coresident_need, but a
    small total is not trusted for coresidency without a measured profile, so
    the decision is SEQUENTIAL. Mutation killed: dropping the total gate (would
    say CORESIDENT). Existing suite: none."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=8192, vtotal=8192),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
        profile=None,
    )
    assert dec.mode is ResidencyMode.SEQUENTIAL, dec.rule
    assert dec.rule == "sequential-fit", dec.rule
    assert dec.profile_used is False


def test_proven_profile_widens_constrained_host_to_coresident():
    """Behavior: a measured coresident-proven profile ENABLES coresidency on a
    constrained host that would otherwise be SEQUENTIAL. profile_used records
    the widening. Mutation killed: ignoring the profile, or setting
    profile_used False. Existing suite: none."""
    profile = ResidencyProfile(
        version=1, perf_sig="rtx", coresident_proven=True, measured_at=1.0,
    )
    dec = decide(
        BuildClass.FULL,
        snap(vfree=8192, vtotal=8192),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
        profile=profile,
    )
    assert dec.mode is ResidencyMode.CORESIDENT, dec.rule
    assert dec.rule == "coresident-profile", dec.rule
    assert dec.profile_used is True


def test_unproven_profile_does_not_widen_constrained_host():
    """Behavior: a profile with coresident_proven=False cannot enable coresidency
    (a profile only widens). Mutation killed: treating any profile as proof."""
    profile = ResidencyProfile(
        version=1, perf_sig="rtx", coresident_proven=False, measured_at=1.0,
    )
    dec = decide(
        BuildClass.FULL,
        snap(vfree=8192, vtotal=8192),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
        profile=profile,
    )
    assert dec.mode is ResidencyMode.SEQUENTIAL, dec.rule
    assert dec.rule == "sequential-fit", dec.rule
    assert dec.profile_used is False


def test_unproven_profile_never_narrows_roomy_host():
    """Behavior: profile widens, NEVER narrows. On a roomy (24 GiB) host an
    unproven profile must NOT downgrade coresidency. Mutation killed: consulting
    profile as a required condition on roomy hosts (would drop to SEQUENTIAL)."""
    profile = ResidencyProfile(
        version=1, perf_sig="rtx", coresident_proven=False, measured_at=1.0,
    )
    dec = decide(
        BuildClass.FULL,
        snap(vfree=8192, vtotal=24576),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
        profile=profile,
    )
    assert dec.mode is ResidencyMode.CORESIDENT, dec.rule
    assert dec.rule == "coresident-roomy", dec.rule
    assert dec.profile_used is False


# ---------------------------------------------------------------------------
# SEQUENTIAL fit boundary (embedder/sequential need = 1536)
# ---------------------------------------------------------------------------

def test_sequential_exactly_at_fit():
    """Boundary: qfree=2560, 2560-1024=1536 == sequential_need -> SEQUENTIAL
    (<= is inclusive). total=8192 so coresidency is off the table. Mutation
    killed: a strict ``<`` fit test would drop this to offline."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=2560, vtotal=8192),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is ResidencyMode.SEQUENTIAL, dec.rule
    assert dec.rule == "sequential-fit", dec.rule


def test_one_below_sequential_fit_exhausts_vram_for_full():
    """Boundary: free=2559 -> qfree=2304, budget=1280 < embedder 1536 -> no model
    fits -> OFFLINE for an escalation-eligible class. Mutation killed: a missing
    quantize-down (raw 2559-1024=1535 still < 1536, same outcome) is NOT what
    this pins; it pins that once the embedder cannot fit, FULL escalates to
    offline rather than pretending sequential fits."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=2559, vtotal=8192),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is ResidencyMode.OFFLINE_REQUIRED, dec.rule
    assert dec.rule == "offline-vram-exhausted", dec.rule


# ---------------------------------------------------------------------------
# DELTA never escalates to OFFLINE_REQUIRED (auto)
# ---------------------------------------------------------------------------

def test_delta_never_offline_on_vram_exhaustion():
    """Behavior: the identical VRAM-exhausted snapshot that sends FULL offline
    keeps DELTA on the least-restrictive non-offline mode (classifier on CPU).
    Mutation killed: letting DELTA fall through to OFFLINE like the eligible
    classes. Existing suite: none."""
    exhausted = snap(vfree=2559, vtotal=8192)
    full = decide(BuildClass.FULL, exhausted, vram_reserve_mb=1024.0, ram_reserve_mb=2048.0)
    delta = decide(BuildClass.DELTA, exhausted, vram_reserve_mb=1024.0, ram_reserve_mb=2048.0)
    assert full.mode is ResidencyMode.OFFLINE_REQUIRED, full.rule
    assert delta.mode is ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER, delta.rule
    assert delta.rule == "delta-cpu-classifier-vram", delta.rule


# ---------------------------------------------------------------------------
# Unknown free VRAM x {8, 16, 24 GiB, unknown} totals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "total,build_class,expected_mode,expected_rule",
    [
        # total unknown -> constrained
        pytest.param(None, BuildClass.FULL, ResidencyMode.OFFLINE_REQUIRED,
                     "offline-unknown-free-constrained", id="unknown-total-full"),
        pytest.param(None, BuildClass.DELTA, ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER,
                     "delta-cpu-classifier-unknown-free", id="unknown-total-delta"),
        # 8 GiB -> constrained
        pytest.param(8192, BuildClass.FULL, ResidencyMode.OFFLINE_REQUIRED,
                     "offline-unknown-free-constrained", id="8g-full"),
        pytest.param(8192, BuildClass.DELTA, ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER,
                     "delta-cpu-classifier-unknown-free", id="8g-delta"),
        # 16 GiB exactly -> ample (>= is inclusive)
        pytest.param(16384, BuildClass.FULL, ResidencyMode.SEQUENTIAL,
                     "sequential-unknown-free-large-total", id="16g-full"),
        pytest.param(16384, BuildClass.DELTA, ResidencyMode.SEQUENTIAL,
                     "sequential-unknown-free-large-total", id="16g-delta"),
        # 24 GiB -> ample
        pytest.param(24576, BuildClass.REEMBED, ResidencyMode.SEQUENTIAL,
                     "sequential-unknown-free-large-total", id="24g-reembed"),
    ],
)
def test_unknown_free_decisions(total, build_class, expected_mode, expected_rule):
    """Behavior: with free VRAM unknown, a >=16 GiB total is trusted for
    SEQUENTIAL; a constrained/unknown total sends eligible classes offline and
    DELTA to CPU-classifier. The 16 GiB member is the exact >= boundary: a ``>``
    mutation drops 16g-full to offline. RAM leg disabled (ram_avail=None) so the
    VRAM branch is isolated. Existing suite: none."""
    dec = decide(
        build_class,
        snap(vfree=None, vtotal=total),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is expected_mode, f"{expected_rule}: got {dec.mode}/{dec.rule}"
    assert dec.rule == expected_rule, f"expected {expected_rule!r}, got {dec.rule!r}"
    assert dec.quantized_free_mb is None


def test_16gib_boundary_is_inclusive_but_one_below_is_constrained():
    """Boundary sharpener: 16383 MiB total (one below 16 GiB) is constrained, so
    FULL goes offline; 16384 is ample. Pins the >= vs > mutation directly."""
    below = decide(BuildClass.FULL, snap(vfree=None, vtotal=16383),
                   vram_reserve_mb=1024.0, ram_reserve_mb=2048.0)
    at = decide(BuildClass.FULL, snap(vfree=None, vtotal=16384),
                vram_reserve_mb=1024.0, ram_reserve_mb=2048.0)
    assert below.mode is ResidencyMode.OFFLINE_REQUIRED, below.rule
    assert at.mode is ResidencyMode.SEQUENTIAL, at.rule


# ---------------------------------------------------------------------------
# Override recording (forces mode, overcommits, bypasses RAM leg)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "override,expected_mode,expected_rule",
    [
        ("coresident", ResidencyMode.CORESIDENT, "override-coresident"),
        ("sequential", ResidencyMode.SEQUENTIAL, "override-sequential"),
        ("cpu", ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER, "override-cpu"),
        ("offline", ResidencyMode.OFFLINE_REQUIRED, "override-offline"),
    ],
)
def test_override_forces_mode_over_offline_snapshot(override, expected_mode, expected_rule):
    """Behavior: an operator override forces the mapped mode regardless of the
    snapshot (here an offline-worthy exhausted one) and records both the token
    and rule. Mutation killed: honoring the snapshot instead of the override, or
    dropping the override field. Existing suite: none."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=256, vtotal=8192, ram_avail=256, ram_total=8192),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
        override=override,
    )
    assert dec.mode is expected_mode, f"{expected_rule}: got {dec.mode}/{dec.rule}"
    assert dec.rule == expected_rule, dec.rule
    assert dec.override == override


def test_override_offline_forces_delta_offline_overcommit_semantics():
    """Behavior: DELTA-never-offline is an AUTO rule only; an explicit
    override='offline' forces OFFLINE even for DELTA (overcommit is the operator's
    call). Mutation killed: applying the DELTA guard to the override path."""
    dec = decide(
        BuildClass.DELTA,
        snap(vfree=8192, vtotal=24576),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
        override="offline",
    )
    assert dec.mode is ResidencyMode.OFFLINE_REQUIRED, dec.rule
    assert dec.rule == "override-offline", dec.rule
    assert dec.override == "offline"


def test_override_coresident_bypasses_insufficient_ram_leg():
    """Behavior: override wins even when RAM is far too small for coresidency —
    override is documented as able to overcommit, so the RAM leg is skipped.
    Mutation killed: running the RAM leg after an override (would step it down to
    SEQUENTIAL)."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=8192, vtotal=24576, ram_avail=256, ram_total=8192),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
        override="coresident",
    )
    assert dec.mode is ResidencyMode.CORESIDENT, dec.rule
    assert dec.rule == "override-coresident", dec.rule


@pytest.mark.parametrize("override", [None, "auto", "AUTO", "", "nonsense"])
def test_auto_and_unknown_overrides_decide_normally(override):
    """Behavior: None/auto/empty/unknown override tokens fall through to the auto
    decision and record override=None. Mutation killed: treating 'auto' as a
    forced mode, or raising on an unknown token."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=8192, vtotal=24576),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
        override=override,
    )
    assert dec.mode is ResidencyMode.CORESIDENT, dec.rule
    assert dec.rule == "coresident-roomy", dec.rule
    assert dec.override is None


# ---------------------------------------------------------------------------
# RAM leg: descend the ladder until the declared need actually fits
# ---------------------------------------------------------------------------

def test_ram_leg_exactly_at_need_does_not_escalate():
    """Boundary: CORESIDENT RAM need=2970; ram_available-ram_reserve = 5018-2048
    = 2970 == need -> sufficient (>=), stays CORESIDENT. Mutation killed: a strict
    ``>`` RAM check would wrongly escalate at the exact boundary."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=8192, vtotal=24576, ram_avail=5018, ram_total=32768),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is ResidencyMode.CORESIDENT, dec.rule
    assert dec.rule == "coresident-roomy", dec.rule


def test_ram_leg_one_below_need_lands_on_first_fitting_mode():
    """Boundary + first-fit: 5017-2048=2969 < CORESIDENT need 2970 -> descend;
    SEQUENTIAL (need 1536 <= 2969) is the first rung that fits, so the descent
    stops there and does NOT over-descend to CPU-classifier/offline. Defect
    caught: a descent that walks past a fitting rung (over-restriction), or no
    escalation at all. Mutation killed: dropping or inverting the per-rung fit
    check (would run to the ladder end or stay CORESIDENT)."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=8192, vtotal=24576, ram_avail=5017, ram_total=32768),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is ResidencyMode.SEQUENTIAL, dec.rule
    assert dec.rule == "ram-escalation-sequential", dec.rule


def test_ram_leg_zero_budget_sends_eligible_build_offline():
    """The adversarial finding's exact reproduction. Behavior: FULL with a
    sequential VRAM pick (free=2560) but ram_available 2048 == ram_reserve 2048
    (usable budget 0) must resolve OFFLINE_REQUIRED — no non-offline mode's
    declared need (minimum 1536) fits a zero budget. Defect caught: the
    one-step RAM leg admitted `sequential-cpu-classifier` here (need 1536,
    budget 0), a build declared runnable that its own budget says cannot run,
    free to OOM instead of deferring to offline maintenance. The prior suite
    missed it because its oracle pinned the single-step outcome as intended.
    Mutation killed: restoring the exactly-one-step escalation."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=2560, vtotal=8192, ram_avail=2048, ram_total=8192),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is ResidencyMode.OFFLINE_REQUIRED, dec.rule
    assert dec.rule == "ram-escalation-offline", dec.rule


def test_ram_leg_multi_step_descent_skips_every_unfitting_intermediate():
    """Behavior: from a CORESIDENT pick with budget 3500-2048=1452 the descent
    must pass over both sequential modes (each needs 1536) and land offline.
    Defect caught: a single-step escalation admits SEQUENTIAL with an unmet
    need. Existing tests missed it: every prior escalation case landed one rung
    away, so one-step and descend-until-fit agreed. Mutation killed: returning
    after the first step regardless of destination fit."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=8192, vtotal=24576, ram_avail=3500, ram_total=8192),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is ResidencyMode.OFFLINE_REQUIRED, dec.rule
    assert dec.rule == "ram-escalation-offline", dec.rule


@pytest.mark.parametrize(
    "ram_avail,expected_mode,expected_rule",
    [
        pytest.param(3584, ResidencyMode.SEQUENTIAL,
                     "ram-escalation-sequential",
                     id="budget-1536-exactly-fits-sequential"),
        pytest.param(3583, ResidencyMode.OFFLINE_REQUIRED,
                     "ram-escalation-offline",
                     id="budget-1535-one-below-sequential-modes"),
    ],
)
def test_ram_leg_descent_boundaries_from_coresident(ram_avail, expected_mode, expected_rule):
    """Boundary anchors along the descent, all from a CORESIDENT VRAM pick on a
    roomy 24 GiB host. budget = ram_avail - 2048; needs: SEQUENTIAL=1536,
    CPU-classifier=1536. A budget exactly equal to a rung's need fits it (>= is
    inclusive); one MiB below drops offline. Defect caught: an off-by-one or
    strict ``<`` in the per-rung fit comparison. Mutation killed: ``>`` instead
    of ``>=`` flips both exact-fit members; a restored single step flips the
    two lowest members back to SEQUENTIAL."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=8192, vtotal=24576, ram_avail=ram_avail, ram_total=8192),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is expected_mode, f"{expected_rule}: got {dec.mode}/{dec.rule}"
    assert dec.rule == expected_rule, dec.rule


def test_ram_leg_does_not_treat_cpu_execution_as_host_memory_relief():
    """CPU classifier relieves VRAM, not the embedder's host working set."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=2560, vtotal=8192, ram_avail=3500, ram_total=8192),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is ResidencyMode.OFFLINE_REQUIRED, dec.rule
    assert dec.rule == "ram-escalation-offline", dec.rule


@pytest.mark.parametrize(
    "vfree,vtotal,ram_avail",
    [
        pytest.param(8192, 24576, 2048, id="coresident-start-zero-budget"),
        pytest.param(8192, 24576, 100, id="coresident-start-negative-budget"),
        pytest.param(8192, 24576, 0, id="coresident-start-floor-of-probe"),
        pytest.param(2560, 8192, 2048, id="sequential-start-zero-budget"),
    ],
)
def test_ram_leg_delta_never_offline_floors_at_cpu_classifier(vfree, vtotal, ram_avail):
    """Behavior: DELTA under ANY RAM pressure — zero or negative budget, from
    any VRAM pick — never returns OFFLINE_REQUIRED; it floors at
    SEQUENTIAL_CPU_CLASSIFIER (the least-RAM non-offline mode) under the
    distinct pressure rule that records the shortfall. Defect caught: the
    one-step leg admitted SEQUENTIAL (need 1536, budget <= 0) from a coresident
    start; a naive descend-until-fit without the DELTA guard would send DELTA
    offline. Mutation killed: dropping the DELTA guard (OFFLINE), or restoring
    single-step (SEQUENTIAL from the coresident starts)."""
    dec = decide(
        BuildClass.DELTA,
        snap(vfree=vfree, vtotal=vtotal, ram_avail=ram_avail, ram_total=8192),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER, dec.rule
    assert dec.rule == "ram-pressure-delta-floor", dec.rule


def test_ram_leg_delta_floor_pressure_rule_replaces_vram_rule():
    """Telemetry honesty at the DELTA floor: free unknown + 8 GiB total already
    picks CPU-classifier for DELTA (delta-cpu-classifier-unknown-free); with
    budget 0 < floor need 1536 the mode cannot change (offline is barred), but
    the decision must NOT present itself as an ordinary VRAM placement — the
    rule flips to the pressure id so the under-budget admission is visible to
    telemetry, while the payload keeps the raw numbers. Defect caught: keeping
    the VRAM rule hides the shortfall (the DELTA-side twin of the finding).
    Mutation killed: returning ``(mode, rule)`` unchanged when the floor does
    not fit, or stepping DELTA offline."""
    dec = decide(
        BuildClass.DELTA,
        snap(vfree=None, vtotal=8192, ram_avail=2048, ram_total=8192),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER, dec.rule
    assert dec.rule == "ram-pressure-delta-floor", dec.rule


def test_ram_leg_delta_records_pressure_when_no_nonoffline_mode_fits():
    """DELTA stays live, but its telemetry must admit the RAM shortfall."""
    dec = decide(
        BuildClass.DELTA,
        snap(vfree=8192, vtotal=24576, ram_avail=3500, ram_total=8192),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER, dec.rule
    assert dec.rule == "ram-pressure-delta-floor", dec.rule


def test_ram_leg_admission_invariant_across_budget_sweep():
    """Property: every auto-path decision with known RAM satisfies one of —
    (a) the chosen mode's declared host-RAM need fits the usable budget;
    (b) the mode is OFFLINE_REQUIRED (deferral claims no build-time RAM);
    (c) it is the DELTA floor stamped with the pressure rule, and then the
        need genuinely exceeds the budget (no false pressure).
    DELTA additionally never resolves OFFLINE_REQUIRED anywhere in the sweep.
    Needs are hand-pinned literals, never read from the implementation. Swept
    over FULL and DELTA, three VRAM postures, and budgets from -2048 upward
    past every rung boundary. Defect caught: ANY partial-descent regression —
    a one-step escalation admits an unfitting mode at many sweep points (e.g.
    FULL roomy ram_avail=2048 -> SEQUENTIAL, need 1536 > budget 0), which
    point cases alone would only catch where they happen to sit. Mutation
    killed: restoring single-step; skipping rungs; ``>`` for ``>=``; emitting
    pressure on a fitting budget."""
    need = {
        ResidencyMode.CORESIDENT: 2970.0,
        ResidencyMode.SEQUENTIAL: 1536.0,
        ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER: 1536.0,
        ResidencyMode.OFFLINE_REQUIRED: 0.0,
    }
    boundary_members = (2048, 3583, 3584, 5017, 5018)
    for build_class in (BuildClass.FULL, BuildClass.DELTA):
        for vfree, vtotal in ((8192, 24576), (2560, 8192), (None, 8192)):
            for ram_avail in (*range(0, 5601, 7), *boundary_members):
                dec = decide(
                    build_class,
                    snap(vfree=vfree, vtotal=vtotal, ram_avail=ram_avail, ram_total=8192),
                    vram_reserve_mb=1024.0,
                    ram_reserve_mb=2048.0,
                )
                budget = ram_avail - 2048.0
                ctx = (
                    f"{build_class.value} vfree={vfree} ram_avail={ram_avail} "
                    f"budget={budget} -> {dec.mode.value}/{dec.rule}"
                )
                if build_class is BuildClass.DELTA:
                    assert dec.mode is not ResidencyMode.OFFLINE_REQUIRED, ctx
                if dec.rule == "ram-pressure-delta-floor":
                    assert build_class is BuildClass.DELTA, ctx
                    assert dec.mode is ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER, ctx
                    assert need[dec.mode] > budget, ctx
                elif dec.mode is not ResidencyMode.OFFLINE_REQUIRED:
                    assert need[dec.mode] <= budget, ctx


def test_ram_leg_skipped_when_ram_unknown():
    """Behavior: an unknown RAM reading (psutil absent) must not escalate — the
    guard only fires on a real shortfall. Mutation killed: treating None RAM as
    zero available (would escalate every decision)."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=8192, vtotal=24576, ram_avail=None),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is ResidencyMode.CORESIDENT, dec.rule
    assert dec.rule == "coresident-roomy", dec.rule


def test_cpu_embedder_admission_uses_host_ram_and_ignores_free_vram():
    """CPU-only ONNX cannot be admitted from an unrelated GPU reading."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=8192, vtotal=8192, ram_avail=8192, ram_total=16384),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
        embedder_target="cpu",
    )

    assert dec.mode is ResidencyMode.SEQUENTIAL
    assert dec.rule == "cpu-sequential-fit"
    assert dec.embedder_target == "cpu"
    assert dec.to_payload()["embedder_target"] == "cpu"


def test_cpu_embedder_uses_a_reduced_batch_rung_before_refusing():
    dec = decide(
        BuildClass.COLD,
        snap(vfree=8192, vtotal=8192, ram_avail=5500, ram_total=16384),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
        embedder_target="cpu",
    )

    assert dec.mode is ResidencyMode.SEQUENTIAL
    assert dec.rule == residency_module.CPU_CONSTRAINED_RULE


def test_embedder_target_is_derived_from_requested_execution_providers():
    assert residency_module.embedder_target_for_providers(
        ["CPUExecutionProvider"]
    ) == "cpu"
    assert residency_module.embedder_target_for_providers(
        ["AzureExecutionProvider", "CPUExecutionProvider"]
    ) == "cpu"
    assert residency_module.embedder_target_for_providers(
        ["WebGpuExecutionProvider", "CPUExecutionProvider"]
    ) == "accelerator"
    assert residency_module.embedder_target_for_providers(
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
    ) == "accelerator"


def test_cpu_embedder_refuses_before_loading_when_host_budget_is_too_small():
    dec = decide(
        BuildClass.COLD,
        snap(vfree=8192, vtotal=8192, ram_avail=4000, ram_total=16384),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
        embedder_target="cpu",
    )

    assert dec.mode is ResidencyMode.OFFLINE_REQUIRED
    assert dec.rule == "cpu-host-memory-insufficient"


# ---------------------------------------------------------------------------
# resolve_reserves: env-aware defaults
# ---------------------------------------------------------------------------

def test_resolve_reserves_auto_uses_ten_percent_floor_on_large_total():
    """Behavior: VRAM reserve auto = max(1024, 10% of total). 24576*0.10=2457.6
    wins over the 1024 floor; RAM reserve default 2048. Mutation killed: using a
    flat 1024 (would return 1024 not 2457.6) or the wrong percentage."""
    vram, ram = resolve_reserves(snap(vfree=8192, vtotal=24576))
    assert vram == pytest.approx(2457.6)
    assert ram == pytest.approx(2048.0)


def test_resolve_reserves_auto_floor_dominates_on_small_total():
    """Behavior: on 8 GiB, 10% (819.2) < 1024 floor, so the floor wins. Mutation
    killed: dropping the max() floor (would return 819.2)."""
    vram, ram = resolve_reserves(snap(vfree=4096, vtotal=8192))
    assert vram == pytest.approx(1024.0)
    assert ram == pytest.approx(2048.0)


def test_resolve_reserves_unknown_total_uses_floor():
    """Behavior: total unknown -> cannot take 10%, fall back to the 1024 floor.
    Mutation killed: a None-total crash or a 0 reserve."""
    vram, ram = resolve_reserves(snap(vfree=None, vtotal=None))
    assert vram == pytest.approx(1024.0)
    assert ram == pytest.approx(2048.0)


def test_resolve_reserves_env_override_wins_even_below_default(monkeypatch):
    """Behavior: an explicit DAECORE_VRAM_RESERVE_MB/RAM pin wins unconditionally,
    even below the auto floor; 0 means auto. Mutation killed: clamping the
    override to the floor, or ignoring the env entirely."""
    monkeypatch.setenv("DAECORE_VRAM_RESERVE_MB", "512")
    monkeypatch.setenv("DAECORE_RAM_RESERVE_MB", "4096")
    vram, ram = resolve_reserves(snap(vfree=8192, vtotal=24576))
    assert vram == pytest.approx(512.0)
    assert ram == pytest.approx(4096.0)


def test_resolve_reserves_zero_env_is_auto(monkeypatch):
    """Behavior: 0 is the documented 'auto' sentinel, not a literal zero reserve.
    Mutation killed: treating 0 as a real reserve of 0 MiB."""
    monkeypatch.setenv("DAECORE_VRAM_RESERVE_MB", "0")
    monkeypatch.setenv("DAECORE_RAM_RESERVE_MB", "0")
    vram, ram = resolve_reserves(snap(vfree=8192, vtotal=24576))
    assert vram == pytest.approx(2457.6)
    assert ram == pytest.approx(2048.0)


# ---------------------------------------------------------------------------
# Profile round-trip + corrupt-file tolerance
# ---------------------------------------------------------------------------

def test_profile_round_trip(tmp_path):
    """Behavior: save then load reproduces the profile exactly (atomic write).
    Mutation killed: a lossy field or a non-atomic writer that leaves a .tmp."""
    path = tmp_path / "residency-profile.json"
    profile = ResidencyProfile(
        version=1, perf_sig="rtx3060ti-8g", coresident_proven=True, measured_at=1234.5,
    )
    save_residency_profile(path, profile)
    loaded = load_residency_profile(path)
    assert loaded == profile
    # Atomic writer must not leave temp siblings behind.
    assert list(tmp_path.glob("*.tmp*")) == []


def test_profile_save_uses_the_shared_retrying_atomic_writer(tmp_path, monkeypatch):
    path = tmp_path / "residency-profile.json"
    profile = ResidencyProfile(
        version=1, perf_sig="host", coresident_proven=True, measured_at=1.0,
    )
    observed = {}

    def _write(dest, payload):
        observed["dest"] = dest
        observed["payload"] = payload
        return False

    monkeypatch.setattr("daecore._atomic_file.atomic_write_bytes", _write)

    assert save_residency_profile(path, profile) is False
    assert observed["dest"] == path
    assert json.loads(observed["payload"])["perf_sig"] == "host"


def test_load_missing_profile_is_none(tmp_path):
    """Behavior: a missing profile file is a clean None, never an error.
    Mutation killed: raising FileNotFoundError instead of returning None."""
    assert load_residency_profile(tmp_path / "nope.json") is None


@pytest.mark.parametrize(
    "body",
    [
        "{ not json",                                   # malformed
        "[]",                                            # wrong top type
        '{"version": 1}',                                # missing keys
        '{"version": "x", "perf_sig": "s", "coresident_proven": true, "measured_at": 1.0}',  # bad int
    ],
)
def test_load_corrupt_profile_is_none(tmp_path, body):
    """Behavior: any corrupt/incomplete profile is tolerated as None (a stale or
    truncated file must never crash a build decision). Mutation killed: an
    unguarded json.loads / int() that would raise. Existing suite: none."""
    path = tmp_path / "corrupt.json"
    path.write_text(body, encoding="utf-8")
    assert load_residency_profile(path) is None


def test_load_profile_with_unsupported_version_is_none(tmp_path):
    """Behavior: a well-formed profile stamped with a version this reader does
    not support is ignored (None), not misread under today's field meaning. A
    schema bump must never let a stale record widen a build decision. Mutation
    killed: dropping the version gate (the record would load and be consulted).
    """
    path = tmp_path / "future.json"
    path.write_text(
        '{"version": 2, "perf_sig": "rtx", "coresident_proven": true, "measured_at": 1.0}',
        encoding="utf-8",
    )
    assert load_residency_profile(path) is None


# ---------------------------------------------------------------------------
# to_payload JSON-safety
# ---------------------------------------------------------------------------

def test_to_payload_is_json_safe_and_carries_the_evidence():
    """Behavior: to_payload() emits a JSON-serializable dict with enums as their
    string values and every observed/reserve/quantized field present, so
    telemetry can log a decision verbatim. Mutation killed: leaking a raw Enum
    (json.dumps still works for str-enum, so assert the value is the plain string)
    or dropping a field."""
    import json

    dec = decide(
        BuildClass.FULL,
        snap(vfree=8192, vtotal=24576, ram_avail=16000, ram_total=32768),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    payload = dec.to_payload()
    text = json.dumps(payload)  # must not raise
    assert payload["mode"] == "coresident"
    assert payload["build_class"] == "full"
    assert payload["rule"] == "coresident-roomy"
    assert payload["quantized_free_mb"] == 8192.0
    assert payload["vram_reserve_mb"] == 1024.0
    assert payload["ram_reserve_mb"] == 2048.0
    assert payload["override"] is None
    assert type(payload["mode"]) is str  # not an Enum instance
    assert "coresident" in text


# ---------------------------------------------------------------------------
# ResidencyEscalationRequired (structured escalation error)
# ---------------------------------------------------------------------------

def test_escalation_error_exposes_decision_and_neutral_message():
    """Behavior: a caller that catches ResidencyEscalationRequired must read back
    the OFFLINE_REQUIRED decision and its rule, and str(err) must be one neutral
    sentence with no raw telemetry or paths. Mutation killed: dropping the
    .decision attribute, raising a bare RuntimeError (no .decision), or building
    the message from hardware numbers. Existing suite: the error type is new."""
    dec = decide(
        BuildClass.COLD,
        snap(vfree=None, vtotal=8192),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert dec.mode is ResidencyMode.OFFLINE_REQUIRED, dec.rule

    err = ResidencyEscalationRequired(dec)
    assert isinstance(err, RuntimeError)
    assert err.decision is dec
    assert err.decision.mode is ResidencyMode.OFFLINE_REQUIRED
    assert err.decision.rule == "offline-unknown-free-constrained"

    message = str(err)
    assert message == dec.reason
    assert message and message[0].isupper()
    # Neutral operator-facing text: no raw hardware telemetry, no path separators.
    assert not any(ch.isdigit() for ch in message), message
    assert "/" not in message and "\\" not in message, message


def test_escalation_error_can_be_raised_and_caught():
    """Behavior: the error round-trips through raise/except with the decision
    intact — the downstream contract. Mutation killed: an __init__ that fails to
    store the decision would surface here as an AttributeError on catch."""
    dec = decide(
        BuildClass.CLASSIFIER_HEAVY,
        snap(vfree=None, vtotal=None),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    with pytest.raises(ResidencyEscalationRequired) as caught:
        raise ResidencyEscalationRequired(dec)
    assert caught.value.decision.mode is ResidencyMode.OFFLINE_REQUIRED
    assert caught.value.decision.rule


# ---------------------------------------------------------------------------
# Enum public-name/value contract (downstream imports depend on these)
# ---------------------------------------------------------------------------

def test_build_class_and_mode_public_values():
    """Behavior: pin the exact enum member names and string values downstream
    agents import. Mutation killed: renaming a member or changing a wire value
    silently breaks consumers/telemetry."""
    assert [m.name for m in BuildClass] == [
        "DELTA", "FULL", "COLD", "REEMBED", "CLASSIFIER_HEAVY",
    ]
    assert [m.name for m in ResidencyMode] == [
        "CORESIDENT", "SEQUENTIAL", "SEQUENTIAL_CPU_CLASSIFIER", "OFFLINE_REQUIRED",
    ]
    assert BuildClass.DELTA.value == "delta"
    assert ResidencyMode.SEQUENTIAL_CPU_CLASSIFIER.value == "sequential-cpu-classifier"


def test_decide_returns_frozen_decision():
    """Behavior: ResidencyDecision is immutable (a decision is evidence, not a
    mutable scratchpad). Mutation killed: dropping frozen=True."""
    dec = decide(
        BuildClass.FULL,
        snap(vfree=8192, vtotal=24576),
        vram_reserve_mb=1024.0,
        ram_reserve_mb=2048.0,
    )
    assert isinstance(dec, ResidencyDecision)
    with pytest.raises(FrozenInstanceError):
        dec.mode = ResidencyMode.OFFLINE_REQUIRED  # type: ignore[misc]


# ---------------------------------------------------------------------------
# envconf registration (doctor's unknown-env check depends on this)
# ---------------------------------------------------------------------------

def test_residency_env_vars_are_registered():
    """Behavior: the new residency env vars must be in the envconf registry with
    the right type/default/owner, or doctor warns 'unknown DAECORE_* var' and
    consumers cannot read them typed. Mutation killed: forgetting to register a
    var, or a wrong type/default."""
    from daecore import envconf

    spec = envconf.REGISTRY["DAECORE_RESIDENCY"]
    assert spec.type_ is str and spec.default == "auto"
    assert spec.owner is envconf.OwnerCategory.SEARCH

    for name in ("DAECORE_VRAM_RESERVE_MB", "DAECORE_RAM_RESERVE_MB"):
        spec = envconf.REGISTRY[name]
        assert spec.type_ is int and spec.default == 0, name
        assert spec.owner is envconf.OwnerCategory.SEARCH, name
