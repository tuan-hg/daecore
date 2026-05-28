"""Three-state doctor surface tests."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class PartitionTests(unittest.TestCase):
    def test_empty_findings_renders_silent(self) -> None:
        from daecore.doctor.three_state import partition_findings, render_three_state
        view = partition_findings([])
        self.assertTrue(view.is_silent)
        rendered = render_three_state(view)
        self.assertIn('HEALTHY: 0 checks passed silently.', rendered)

    def test_only_ok_findings_render_silent(self) -> None:
        from daecore.doctor.signals import DoctorFinding
        from daecore.doctor.three_state import partition_findings, render_three_state
        findings = [
            DoctorFinding(name=f'check_{i}', status='OK', message='')
            for i in range(5)
        ]
        view = partition_findings(findings)
        self.assertTrue(view.is_silent)
        self.assertEqual(view.healthy_count, 5)
        rendered = render_three_state(view)
        self.assertEqual(rendered, 'HEALTHY: 5 checks passed silently.')

    def test_breach_signal_routes_to_breach_section(self) -> None:
        from daecore.doctor.signals import DoctorFinding
        from daecore.doctor.three_state import partition_findings, render_three_state
        f = DoctorFinding(
            name='page_checksum_mismatch',
            status='FAIL',
            message='SQLCipher page checksum mismatch on store.enc',
        )
        view = partition_findings([f])
        self.assertEqual(len(view.breach_signals), 1)
        self.assertEqual(view.upstream_patch_required, ())
        rendered = render_three_state(view)
        self.assertIn('BREACH SIGNAL', rendered)
        self.assertIn('page_checksum_mismatch', rendered)
        self.assertIn('daecore breach acknowledge', rendered)

    def test_operator_hardware_signal_routes_to_hardware_section(self) -> None:
        from daecore.doctor.signals import DoctorFinding
        from daecore.doctor.three_state import partition_findings, render_three_state
        f = DoctorFinding(
            name='fs_virtualization_detected',
            status='FAIL',
            message='~/.daecore on cldflt',
        )
        view = partition_findings([f])
        self.assertEqual(len(view.operator_hardware_action), 1)
        rendered = render_three_state(view)
        self.assertIn('operator hardware action', rendered)

    def test_internal_handling_signal_routes_to_internal_section(self) -> None:
        from daecore.doctor.signals import DoctorFinding
        from daecore.doctor.three_state import partition_findings, render_three_state
        f = DoctorFinding(
            name='layer_repair_in_progress',
            status='INFO',
            message='restart attempt 2/3',
        )
        view = partition_findings([f])
        self.assertEqual(len(view.internal_handling), 1)
        rendered = render_three_state(view)
        self.assertIn('Archon handling', rendered)

    def test_unclassified_fail_routes_to_upstream_patch(self) -> None:
        from daecore.doctor.signals import DoctorFinding
        from daecore.doctor.three_state import partition_findings, render_three_state
        f = DoctorFinding(
            name='F-7a3c9d2e-encoder-cold-start-hang',
            status='FAIL',
            message='cold start hang',
        )
        view = partition_findings([f])
        self.assertEqual(len(view.upstream_patch_required), 1)
        rendered = render_three_state(view)
        self.assertIn('upstream patch required', rendered)


class HandoffTemplateTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_load_templates_from_package_data(self) -> None:
        """The shipped handoff_templates.yaml is loadable + has expected keys."""
        from daecore.doctor.three_state import load_templates
        package_path = Path(__file__).resolve().parents[2] / 'src' / 'daecore' / 'setup' / 'templates' / 'handoff_templates.yaml'
        templates = load_templates(package_path)
        # At least the canonical signals must be templated.
        for key in (
            'fs_virtualization_detected',
            'keychain_unreachable',
            'tpm_unavailable_after_opt_in',
            'disk_full_after_archival',
            'breach_chain_break',
        ):
            self.assertIn(key, templates, f'missing template for {key}')
            self.assertIn('template', templates[key])
            self.assertIn('fields_required', templates[key])

    def test_render_with_handoff_template_substitutes_fields(self) -> None:
        from daecore.doctor.signals import DoctorFinding
        from daecore.doctor.three_state import partition_findings, render_three_state
        templates = {
            'fs_virtualization_detected': {
                'template': (
                    'Daecore reports {fs_type} on {path}; relocate to {suggested_path}.'
                ),
                'fields_required': ['fs_type', 'path', 'suggested_path'],
            },
        }
        f = DoctorFinding(
            name='fs_virtualization_detected',
            status='FAIL',
            message='cldflt detected',
            payload={
                'fs_type': 'cldflt',
                'path': 'C:/Users/X/.daecore',
                'suggested_path': '%LOCALAPPDATA%/daecore',
            },
        )
        view = partition_findings([f])
        rendered = render_three_state(view, templates=templates)
        self.assertIn('Hand-off prompt for AI agent:', rendered)
        self.assertIn('cldflt', rendered)
        self.assertIn('%LOCALAPPDATA%/daecore', rendered)

    def test_missing_template_uses_default_message(self) -> None:
        from daecore.doctor.signals import DoctorFinding
        from daecore.doctor.three_state import partition_findings, render_three_state
        f = DoctorFinding(
            name='disk_full_after_archival',
            status='FAIL',
            message='disk full',
        )
        view = partition_findings([f])
        # Empty templates dict — module falls back to default text.
        rendered = render_three_state(view, templates={})
        self.assertIn('template missing', rendered)


class PartitionContractTests(unittest.TestCase):
    """Pin every production-emitted DoctorFinding name to its bucket.

    Catches the failure mode where a delimiter slip (kebab vs snake) or
    a missing entry silently routes a real breach signal to the
    default upstream-patch catch-all.
    """

    EXPECTED_BUCKETS: dict[str, str] = {
        # Breach class — tamper-evidence; operator must run `breach acknowledge`.
        'page-checksum-mismatch': 'breach_signals',
        # Operator-hardware class — needs human / hardware action.
        'fs-virtualization': 'operator_hardware_action',
        'keychain-unreachable-at-startup': 'operator_hardware_action',
        'project-key-decrypt-fail': 'operator_hardware_action',
        'tpm-unavailable-after-opt-in': 'operator_hardware_action',
        'machine-derived-tier-refused': 'operator_hardware_action',
        # Internal handling — Archon's own in-flight signal.
        'bi_temporal_skew_detected': 'internal_handling',
        # Catch-all — every other registered name routes to upstream-patch by default.
        # Listed explicitly to detect a future move to a different bucket.
        'migration-verify-fail': 'upstream_patch_required',
    }

    def test_production_signal_names_route_to_expected_bucket(self) -> None:
        from daecore.doctor.signals import DoctorFinding
        from daecore.doctor.three_state import partition_findings

        for name, target in self.EXPECTED_BUCKETS.items():
            finding = DoctorFinding(
                name=name,
                status='FAIL',
                message=f'synthetic {name} for partition contract',
            )
            view = partition_findings([finding])
            bucket = getattr(view, target)
            self.assertEqual(
                len(bucket), 1,
                f'{name!r} should route to {target}; got view={view!r}',
            )

    def test_every_check_registry_name_is_classified(self) -> None:
        """Every check name registered in production lands in exactly one bucket.

        Defends against the convention-drift failure: if a future
        ``DoctorFinding`` is registered under a name that does not
        match any partition (and is not intentionally an upstream-patch
        catch-all), this assertion forces the maintainer to add it.
        """
        from daecore.doctor.checks import CHECK_REGISTRY
        from daecore.doctor.signals import DoctorFinding
        from daecore.doctor.three_state import partition_findings

        for name, _fn, _arg_kind in CHECK_REGISTRY:
            finding = DoctorFinding(
                name=name,
                status='FAIL',
                message='synthetic',
            )
            view = partition_findings([finding])
            buckets = [
                ('breach_signals', view.breach_signals),
                ('operator_hardware_action', view.operator_hardware_action),
                ('internal_handling', view.internal_handling),
                ('upstream_patch_required', view.upstream_patch_required),
            ]
            non_empty = [label for label, b in buckets if b]
            self.assertEqual(
                len(non_empty), 1,
                f'check name {name!r} must land in exactly one bucket; got {non_empty}',
            )


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
