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
        self.assertIn('daecore archon acknowledge', rendered)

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

    def test_unclassified_warn_is_advisory_never_the_exit_1_bucket(self) -> None:
        """WARN is advisory by contract everywhere doctor emits it, and the
        flat and --json render paths already exit 0 on it. An unclassified
        WARN falling into `upstream_patch_required` — one of the three-state
        exit-1 bands, rendered under an 'update fixes it' action — made the
        three render paths disagree about the same finding. The concrete
        casualty was `corpus-classifier-stamps`: a permanent advisory whose
        real action is `daecore refresh --all`, failing every doctor run on
        any install with a staged classifier and a pre-classifier index."""
        from daecore.doctor.signals import DoctorFinding
        from daecore.doctor.three_state import partition_findings

        for name in ('corpus-classifier-stamps', 'reconcile-drift', 'seed-drift'):
            view = partition_findings([
                DoctorFinding(name=name, status='WARN', message='advisory'),
            ])
            self.assertEqual(len(view.upstream_patch_required), 0, name)
            self.assertEqual(len(view.internal_handling), 1, name)
            # The exit-1 predicate cmd_doctor computes is over these bands:
            self.assertFalse(
                view.activation or view.breach_signals
                or view.upstream_patch_required or view.operator_hardware_action,
                name,
            )


class ActivationBandTests(unittest.TestCase):
    """The ACTIVATION band: status-routed, loud, rendered at the TOP."""

    def test_activation_status_routes_to_activation_bucket_by_status(self) -> None:
        # Routing keys off STATUS, not name: a check name that would otherwise
        # land in upstream still lands in activation when its status is ACTIVATION.
        from daecore.doctor.signals import DoctorFinding
        from daecore.doctor.three_state import partition_findings
        f = DoctorFinding(name='classifier', status='ACTIVATION', message='not staged; run warm')
        view = partition_findings([f])
        self.assertEqual(len(view.activation), 1)
        self.assertEqual(view.upstream_patch_required, ())
        self.assertEqual(view.breach_signals, ())
        self.assertEqual(view.operator_hardware_action, ())
        self.assertEqual(view.internal_handling, ())

    def test_activation_makes_view_non_silent(self) -> None:
        from daecore.doctor.signals import DoctorFinding
        from daecore.doctor.three_state import partition_findings
        view = partition_findings([
            DoctorFinding(name='salience-relay', status='ACTIVATION', message='relay not wired'),
        ])
        self.assertFalse(view.is_silent)
        self.assertEqual(view.total_problems, 1)

    def test_activation_renders_at_top_before_other_bands(self) -> None:
        from daecore.doctor.signals import DoctorFinding
        from daecore.doctor.three_state import partition_findings, render_three_state
        findings = [
            DoctorFinding(name='page_checksum_mismatch', status='FAIL', message='checksum bad'),
            DoctorFinding(name='salience-relay', status='ACTIVATION', message='relay not wired; run install'),
        ]
        rendered = render_three_state(partition_findings(findings))
        self.assertIn('ACTIVATION', rendered)
        self.assertIn('salience-relay', rendered)
        # ACTIVATION band must precede the BREACH band.
        self.assertLess(rendered.index('ACTIVATION'), rendered.index('BREACH SIGNAL'))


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


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
