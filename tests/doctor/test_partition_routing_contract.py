"""Contract tests for CHECK_REGISTRY → three-state partition routing.

Defect class: exhaustive bucket-pinning.

``tests/doctor/test_three_state.py::PartitionContractTests
::test_every_check_registry_name_is_classified`` checks that every
registry name lands in *exactly one* bucket, but that assertion is
structurally tautological: the partition's FAIL catch-all
(``upstream.append(f)``) guarantees single-bucket placement for any
name, regardless of routing correctness.  A breach or hardware check
that is missing from its named set silently falls to the upstream
catch-all and the existing test stays green.

``test_production_signal_names_route_to_expected_bucket`` in the same
file exercises only an 8-name sample.

This file closes the gap with:
1. A hand-authored ``EXPECTED_BUCKET`` mapping every CHECK_REGISTRY
   name to its *intended* bucket — independent of the partition sets so
   a routing table omission causes a real failure.
2. A forcing-function assertion that new registry entries cannot be
   silently inherited by the catch-all without an explicit mapping.
3. A cross-registry invariant: every check that routes to
   ``breach_signals`` or ``operator_hardware_action`` has
   ``SafetyTier.UNFIXABLE`` in the remediation registry — ``--fix``
   has no safe automated path for hardware/breach findings.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


# Hand-authored expected-bucket map.  Every entry is an independent
# statement of intent derived from the check's semantics, NOT from
# membership in _BREACH_SIGNALS / _OPERATOR_HARDWARE_SIGNALS —
# computing the expectation from those same sets would be circular
# and would defeat the purpose of this contract.
#
# Bucket attribute names mirror ThreeStateView field names:
#   'upstream_patch_required' — Daecore update fixes it
#   'operator_hardware_action' — needs hardware/keychain/env operator action
#   'breach_signals' — tamper-evidence; operator must run `breach acknowledge`
#   'internal_handling' — Archon self-healing or INFO signal
#
# MAINTENANCE: when CHECK_REGISTRY gains a new entry, the test
# ``test_every_registry_name_has_an_expected_bucket`` will fail with
# the missing name — add it here with the correct bucket.
EXPECTED_BUCKET: dict[str, str] = {
    # --- bootstrap / runtime ---
    'python':               'upstream_patch_required',
    'runtime-install':      'upstream_patch_required',
    'sqlite-vec':           'upstream_patch_required',
    'uninstall-recovery':   'upstream_patch_required',
    'runtime-current':      'upstream_patch_required',
    'maintenance-fence':    'internal_handling',
    # --- filesystem isolation ---
    'fs-virtualization':    'operator_hardware_action',
    # --- daemon / MCP wiring ---
    'daemon-pidfile':       'upstream_patch_required',
    'daemon-health':        'upstream_patch_required',
    'mcp-json-paths':       'upstream_patch_required',
    'mcp-json-template-hash': 'upstream_patch_required',
    'codex-cli-config-home':  'upstream_patch_required',
    # --- config / env ---
    'config':               'upstream_patch_required',
    'env-shadow':           'upstream_patch_required',
    # --- model cache ---
    'embedder':             'upstream_patch_required',
    'reranker':             'upstream_patch_required',
    'classifier':           'upstream_patch_required',
    'admission-prototypes': 'upstream_patch_required',
    'gpu':                  'upstream_patch_required',
    # --- index / query ---
    'index':                'upstream_patch_required',
    # Generational index health. Real statuses are OK/WARN/FAIL/SKIP; the
    # loud states (an unresolvable pointer, a generation that failed
    # verification, an interrupted publication) are all healed by the operator
    # running `daecore refresh`. There is no operator-runs-a-CLI bucket and
    # none of these names sits in a partition name set, so the synthetic FAIL
    # this contract constructs falls to the upstream catch-all — the same
    # shape as `index` / `schema` above.
    'generation-pointer':     'upstream_patch_required',
    'generation-artifacts':   'upstream_patch_required',
    'generation-integrity':   'upstream_patch_required',
    'generation-publication': 'upstream_patch_required',
    'schema':               'upstream_patch_required',
    'embed-geometry':       'upstream_patch_required',
    'source-quality':       'upstream_patch_required',
    'live-reindex':         'upstream_patch_required',
    'source-globs':         'upstream_patch_required',
    # discovery-cascade-notice emits status='INFO' in production (never WARN/
    # FAIL — see its docstring in daecore.doctor.checks), which is
    # status-routed to internal_handling by partition_findings' own
    # `if f.status == 'INFO'` branch BEFORE the name sets are consulted, same
    # mechanism as workspace-registry above. The synthetic FAIL finding
    # this contract constructs below exercises only the NAME route (this
    # check is not in any of _BREACH_SIGNALS / _OPERATOR_HARDWARE_SIGNALS /
    # _INTERNAL_HANDLING_SIGNALS), which correctly falls to the upstream
    # catch-all — same shape as salience-relay / content-rekey-pending below.
    'discovery-cascade-notice': 'upstream_patch_required',
    # Advisory throughput watchdog (real statuses WARN/OK/SKIP, never FAIL).
    # Not in any name set — the synthetic FAIL finding exercises the NAME
    # route, which correctly falls to the upstream catch-all, same shape as
    # discovery-cascade-notice above.
    'ingest-perf':          'upstream_patch_required',
    # Advisory residency-observability checks (real statuses OK/WARN/SKIP, never
    # FAIL). Not in any name set, so a synthetic FAIL falls to the upstream
    # catch-all — same shape as ingest-perf above.
    'residency-decision':   'upstream_patch_required',
    'residency-skip':       'upstream_patch_required',
    'sample-query':         'upstream_patch_required',
    'memory-store':         'upstream_patch_required',
    # --- setup checks ---
    'setup-split-scope':    'upstream_patch_required',
    'setup-sentinel-orphans': 'upstream_patch_required',
    'setup-context-binding': 'upstream_patch_required',
    'setup-schema-version': 'upstream_patch_required',
    # --- internal / Archon-handled signals ---
    'bi_temporal_skew_detected': 'internal_handling',
    # --- path / observability ---
    'daecore-on-path':      'upstream_patch_required',
    'event-log-errors':     'upstream_patch_required',
    'workspace-registry':   'internal_handling',
    'scanner-flagged':      'upstream_patch_required',
    'env-vars':             'upstream_patch_required',
    'mcp-rate-limit':       'upstream_patch_required',
    # --- encrypted canonical storage (operator/breach) ---
    'keychain-unreachable-at-startup': 'operator_hardware_action',
    'project-key-decrypt-fail':        'operator_hardware_action',
    'page-checksum-mismatch':          'breach_signals',
    'tpm-unavailable-after-opt-in':    'operator_hardware_action',
    'machine-derived-tier-refused':    'operator_hardware_action',
    # --- migration ---
    'migration-verify-fail':  'upstream_patch_required',
    # --- read-audit ---
    'read-audit-rate':        'upstream_patch_required',
    # --- salience (operator config toggle) ---
    'salience-fire-unverified': 'upstream_patch_required',
    # --- ACTIVATION-tier checks ---
    # These emit status='ACTIVATION' (status-routed to the activation band) in
    # production. The contract test below constructs status='FAIL' synthetics,
    # which fall to the upstream catch-all. The ACTIVATION-status routing is
    # pinned separately in test_three_state.py / test_activation_band.
    'salience-relay':       'upstream_patch_required',
    # reconciler-readback is name-routed to internal_handling so its only non-
    # loud emission — an advisory WARN (DRIFT_DETECTED / malformed snapshot) —
    # stays out of the three-state exit gate. Its loud BREACH_SIGNAL /
    # REPAIR_BLOCKED_EXTERNAL emission is status='ACTIVATION', routed to the
    # activation band before the name sets are consulted (the synthetic FAIL
    # below exercises only the name route).
    'reconciler-readback':  'internal_handling',
    # content-rekey-pending / content-rekey-integrity emit status='ACTIVATION'
    # (loud, status-routed to the activation band before the name sets are
    # consulted). Their only non-loud emissions are OK / SKIP / WARN, none of
    # which the synthetic FAIL below exercises; the synthetic FAIL falls to the
    # upstream catch-all, exactly like salience-relay. There is no
    # operator-runs-a-CLI bucket, so upstream is the correct (and only
    # consistent) declared destination for the FAIL render path.
    'content-rekey-pending': 'upstream_patch_required',
    'content-rekey-integrity': 'upstream_patch_required',
    # plaintext-at-rest emits ACTIVATION (loud, status-routed to the activation
    # band) when the encrypted store has plaintext index/WAL residue, else OK /
    # SKIP; the synthetic FAIL below exercises only the name route and falls to
    # the upstream catch-all, exactly like the content-rekey checks above.
    'plaintext-at-rest':    'upstream_patch_required',
    # projection-outbox-lag emits ACTIVATION when durable obligations stop
    # converging; its synthetic FAIL path uses the upstream catch-all.
    'projection-outbox-lag': 'upstream_patch_required',
    'setup-template-drift': 'upstream_patch_required',
    # update-available emits INFO / OK / SKIP in production (never FAIL) — the
    # synthetic FAIL this contract constructs exercises only the NAME route,
    # which (not being in any name set) correctly falls to the upstream
    # catch-all, same shape as discovery-cascade-notice above.
    'update-available':     'upstream_patch_required',
    # seed-drift emits WARN / OK / SKIP; its fix is the operator running
    # `daecore update`, so like update-available it has no name-set home and
    # the synthetic FAIL falls to the upstream catch-all.
    'seed-drift':           'upstream_patch_required',
    # reconcile-drift emits WARN / OK / SKIP; its fix is the operator running
    # `daecore reconcile`, so like seed-drift it has no name-set home and the
    # synthetic FAIL falls to the upstream catch-all.
    'reconcile-drift':      'upstream_patch_required',
}


@pytest.mark.contract
class PartitionRoutingExhaustiveTests(unittest.TestCase):
    """Every CHECK_REGISTRY name must route to its intended bucket.

    Unlike the existing tautology test (which only checks landing in
    *some* bucket — always true due to the catch-all), this test pins
    *which* bucket is intended for each name independently of the
    partition sets.
    """

    def _make_fail_finding(self, name: str):
        from daecore.doctor.signals import DoctorFinding
        return DoctorFinding(name=name, status='FAIL', message=f'contract synthetic: {name}')

    def test_every_registry_name_has_an_expected_bucket(self) -> None:
        """Forcing function: new CHECK_REGISTRY entries must be mapped here.

        Without this, a new check silently inherits the upstream
        catch-all and nobody is forced to declare its intent.
        """
        from daecore.doctor.checks import CHECK_REGISTRY

        registry_names = {name for name, _fn, _arg in CHECK_REGISTRY}
        mapped_names = set(EXPECTED_BUCKET)
        missing = registry_names - mapped_names
        self.assertEqual(
            missing, set(),
            f'New CHECK_REGISTRY entry(s) have no expected-bucket mapping; '
            f'add them to EXPECTED_BUCKET in this file: {sorted(missing)}',
        )

    def test_no_phantom_entries_in_expected_bucket(self) -> None:
        """EXPECTED_BUCKET must not reference names absent from the registry.

        Stale entries are maintenance debt — they suggest a check was
        removed or renamed without updating this contract.
        """
        from daecore.doctor.checks import CHECK_REGISTRY

        registry_names = {name for name, _fn, _arg in CHECK_REGISTRY}
        phantom = set(EXPECTED_BUCKET) - registry_names
        self.assertEqual(
            phantom, set(),
            f'EXPECTED_BUCKET contains names not in CHECK_REGISTRY '
            f'(removed or renamed?): {sorted(phantom)}',
        )

    def test_breach_names_route_to_breach_bucket(self) -> None:
        """Names declared as breach signals must land in breach_signals."""
        from daecore.doctor.three_state import partition_findings

        breach_names = [n for n, b in EXPECTED_BUCKET.items() if b == 'breach_signals']
        self.assertTrue(breach_names, 'EXPECTED_BUCKET has no breach_signals entries')
        for name in breach_names:
            finding = self._make_fail_finding(name)
            view = partition_findings([finding])
            self.assertEqual(
                len(view.breach_signals), 1,
                f'{name!r} expected breach_signals; upstream={len(view.upstream_patch_required)} '
                f'hw={len(view.operator_hardware_action)} internal={len(view.internal_handling)}',
            )
            self.assertEqual(len(view.upstream_patch_required), 0, name)
            self.assertEqual(len(view.operator_hardware_action), 0, name)

    def test_operator_hardware_names_route_to_hardware_bucket(self) -> None:
        """Names declared as hardware escalations must land in operator_hardware_action."""
        from daecore.doctor.three_state import partition_findings

        hw_names = [n for n, b in EXPECTED_BUCKET.items() if b == 'operator_hardware_action']
        self.assertTrue(hw_names, 'EXPECTED_BUCKET has no operator_hardware_action entries')
        for name in hw_names:
            finding = self._make_fail_finding(name)
            view = partition_findings([finding])
            self.assertEqual(
                len(view.operator_hardware_action), 1,
                f'{name!r} expected operator_hardware_action; got breach={len(view.breach_signals)} '
                f'upstream={len(view.upstream_patch_required)}',
            )
            self.assertEqual(len(view.breach_signals), 0, name)
            self.assertEqual(len(view.upstream_patch_required), 0, name)

    def test_internal_names_route_to_internal_bucket(self) -> None:
        """Names declared as internal-handling must land in internal_handling."""
        from daecore.doctor.three_state import partition_findings

        internal_names = [n for n, b in EXPECTED_BUCKET.items() if b == 'internal_handling']
        self.assertTrue(internal_names, 'EXPECTED_BUCKET has no internal_handling entries')
        for name in internal_names:
            finding = self._make_fail_finding(name)
            view = partition_findings([finding])
            self.assertEqual(
                len(view.internal_handling), 1,
                f'{name!r} expected internal_handling; got breach={len(view.breach_signals)} '
                f'upstream={len(view.upstream_patch_required)} hw={len(view.operator_hardware_action)}',
            )
            self.assertEqual(len(view.breach_signals), 0, name)
            self.assertEqual(len(view.upstream_patch_required), 0, name)

    def test_upstream_names_route_to_upstream_bucket(self) -> None:
        """Names declared as upstream-patch must reach the upstream catch-all.

        This is the most critical bucket-shape test: the catch-all is
        the *silent* default, so any name mis-assigned here was never
        explicitly placed in a named set.  The hand-authored map makes
        the assignment explicit and visible in review.
        """
        from daecore.doctor.three_state import partition_findings

        upstream_names = [n for n, b in EXPECTED_BUCKET.items() if b == 'upstream_patch_required']
        self.assertTrue(upstream_names, 'EXPECTED_BUCKET has no upstream_patch_required entries')
        for name in upstream_names:
            finding = self._make_fail_finding(name)
            view = partition_findings([finding])
            self.assertEqual(
                len(view.upstream_patch_required), 1,
                f'{name!r} expected upstream_patch_required; got breach={len(view.breach_signals)} '
                f'hw={len(view.operator_hardware_action)} internal={len(view.internal_handling)}',
            )
            self.assertEqual(len(view.breach_signals), 0, name)
            self.assertEqual(len(view.operator_hardware_action), 0, name)

    def test_every_registry_name_routes_to_its_declared_bucket(self) -> None:
        """Full exhaustive pass: enumerate all and assert exact bucket membership.

        This is the composite assertion — every check name from the live
        CHECK_REGISTRY must match its hand-authored EXPECTED_BUCKET entry.
        Running after the forcing-function test ensures EXPECTED_BUCKET
        is already complete; this test adds no new names of its own.
        """
        from daecore.doctor.checks import CHECK_REGISTRY
        from daecore.doctor.three_state import partition_findings

        for name, _fn, _arg in CHECK_REGISTRY:
            intended = EXPECTED_BUCKET.get(name)
            if intended is None:
                self.fail(
                    f'{name!r} is in CHECK_REGISTRY but not in EXPECTED_BUCKET; '
                    f'the forcing-function test should have caught this',
                )
            finding = self._make_fail_finding(name)
            view = partition_findings([finding])
            bucket = getattr(view, intended)
            self.assertEqual(
                len(bucket), 1,
                f'{name!r} should route to {intended!r}; full view: {view!r}',
            )
            # Every other bucket must be empty.
            for attr in (
                'breach_signals',
                'operator_hardware_action',
                'internal_handling',
                'upstream_patch_required',
            ):
                if attr != intended:
                    self.assertEqual(
                        len(getattr(view, attr)), 0,
                        f'{name!r} leaked into {attr!r} (expected only {intended!r})',
                    )


@pytest.mark.contract
class PartitionRemediationInvariantTests(unittest.TestCase):
    """Cross-registry invariant: breach + hardware checks must be UNFIXABLE.

    Operator-hardware and breach findings require human action against
    keystore / TPM / store integrity surfaces; ``--fix`` has no safe
    automated path for them.  This is a documented design constraint
    (remediation descriptions contain "BREACH signal — stop writes",
    "require operator intervention", etc.).  Pinning it here prevents
    a future remediation author from inadvertently promoting a hardware
    or breach finding to AUTO or PROMPT tier.
    """

    def _hardware_and_breach_names(self) -> list[str]:
        return [
            name
            for name, bucket in EXPECTED_BUCKET.items()
            if bucket in ('operator_hardware_action', 'breach_signals')
        ]

    def test_breach_and_hardware_checks_are_unfixable_in_remediation(self) -> None:
        from daecore.doctor.remediation import REMEDIATION_REGISTRY, SafetyTier

        names = self._hardware_and_breach_names()
        self.assertTrue(names, 'No breach/hardware names — EXPECTED_BUCKET may be wrong')
        for name in names:
            entry = REMEDIATION_REGISTRY.get(name)
            self.assertIsNotNone(
                entry,
                f'{name!r} routes to breach/hardware bucket but has no remediation entry',
            )
            self.assertEqual(
                entry.tier, SafetyTier.UNFIXABLE,
                f'{name!r} routes to breach/hardware bucket but remediation tier is '
                f'{entry.tier!r}; hardware/breach checks must be UNFIXABLE — '
                f'--fix has no safe automated path for them',
            )

    def test_breach_and_hardware_descriptions_contain_operator_action_language(self) -> None:
        """Each hardware/breach entry must describe an operator action, not a CLI command.

        AUTO-fixable language ('will be fixed', 'runs automatically')
        in a hardware/breach description suggests a mis-classified tier.
        """
        from daecore.doctor.remediation import REMEDIATION_REGISTRY

        OPERATOR_TOKENS = frozenset({
            'run ', 'install ', 'set ', 'review ', 'inspect ',
            'reconnect ', 'operator', 'restore', 'stop writes',
        })

        names = self._hardware_and_breach_names()
        for name in names:
            entry = REMEDIATION_REGISTRY.get(name)
            if entry is None:
                continue
            desc_lower = entry.description.lower()
            self.assertTrue(
                any(tok in desc_lower for tok in OPERATOR_TOKENS),
                f'{name!r} remediation description lacks operator-action language: '
                f'{entry.description!r}',
            )


if __name__ == '__main__':
    unittest.main()
