"""Shape pins for :class:`DoctorFinding`.

The legacy ``(name, status, message)`` 3-tuple return contract used by
every ``_check_*`` function was replaced with a frozen
:class:`DoctorFinding` dataclass that carries an optional structured
``payload`` field. Downstream reconciliation reads the payload directly
without regex-parsing the English message; that promise only holds if the
dataclass is genuinely immutable, the report serializer preserves the
payload shape, and ``safe_run_check`` still wraps exceptions into the new
shape.

This file pins those contracts so a future refactor cannot silently
re-introduce tuple iteration, drop payload serialization, or break the
``safe_run_check`` exception envelope.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.doctor.checks import (  # noqa: E402
    report,
    safe_run_check,
    status_summary,
)
from daecore.doctor.signals import (  # noqa: E402
    DoctorFinding,
    EncStoreFailure,
)


class DoctorFindingShapeTests(unittest.TestCase):
    def test_finding_is_immutable(self) -> None:
        """``frozen=True`` means attribute assignment must raise."""
        finding = DoctorFinding('python', 'OK', '3.12.5')
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.status = 'FAIL'  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.message = 'mutated'  # type: ignore[misc]

    def test_finding_rejects_tuple_iteration(self) -> None:
        """The legacy ``name, status, msg = finding`` shape must fail.

        Downstream reconcilers must read ``.name``/``.status``/
        ``.message``/``.payload``. Silent tuple iteration would let stale
        call-sites keep working with the wrong contract.
        """
        finding = DoctorFinding('python', 'OK', '3.12.5')
        with self.assertRaises(TypeError):
            name, status, msg = finding  # type: ignore[misc]
            _ = (name, status, msg)

    def test_finding_payload_defaults_to_none(self) -> None:
        finding = DoctorFinding('python', 'OK', '3.12.5')
        self.assertIsNone(finding.payload)

    def test_finding_accepts_structured_payload(self) -> None:
        payload = EncStoreFailure(
            failure_mode='page_checksum_mismatch',
            project_id='proj-a',
            affected_projects=('proj-a',),
            detail='breach',
        )
        finding = DoctorFinding(
            'page-checksum-mismatch',
            'FAIL',
            'BREACH: 1 store failed',
            payload=payload,
        )
        self.assertIs(finding.payload, payload)


class EncStoreFailurePayloadTests(unittest.TestCase):
    def test_round_trips_through_dataclasses_asdict(self) -> None:
        payload = EncStoreFailure(
            failure_mode='page_checksum_mismatch',
            project_id='proj-a',
            affected_projects=('proj-a', 'proj-b'),
            detail='2 stores failed',
        )
        as_dict = dataclasses.asdict(payload)
        # affected_projects is a tuple; dataclasses.asdict surfaces it as
        # an iterable (tuple becomes list when nested in serialization
        # contexts via json.dumps). asdict preserves tuple type itself.
        self.assertEqual(as_dict['failure_mode'], 'page_checksum_mismatch')
        self.assertEqual(as_dict['project_id'], 'proj-a')
        self.assertEqual(as_dict['detail'], '2 stores failed')
        # JSON round-trip — must be serializable end-to-end.
        encoded = json.dumps(as_dict, default=list)
        decoded = json.loads(encoded)
        self.assertEqual(decoded['failure_mode'], 'page_checksum_mismatch')
        self.assertEqual(decoded['affected_projects'], ['proj-a', 'proj-b'])

    def test_payload_is_immutable(self) -> None:
        payload = EncStoreFailure(failure_mode='x')
        with self.assertRaises(dataclasses.FrozenInstanceError):
            payload.detail = 'mutated'  # type: ignore[misc]


class ReportSerializerTests(unittest.TestCase):
    def test_report_omits_payload_when_none(self) -> None:
        """Findings without a payload must not surface ``"payload": null``."""
        checks = [DoctorFinding('python', 'OK', '3.12.5')]
        rendered = report(checks, memory_stats={})
        row = rendered['checks'][0]
        self.assertEqual(row['name'], 'python')
        self.assertEqual(row['status'], 'OK')
        self.assertEqual(row['message'], '3.12.5')
        self.assertNotIn('payload', row)

    def test_report_serializes_encstore_payload_to_json_compatible_dict(self) -> None:
        payload = EncStoreFailure(
            failure_mode='page_checksum_mismatch',
            project_id='proj-a',
            affected_projects=('proj-a',),
            detail='1 store breached',
        )
        finding = DoctorFinding(
            'page-checksum-mismatch',
            'FAIL',
            'BREACH: 1 store',
            payload=payload,
        )
        rendered = report([finding], memory_stats={})
        row = rendered['checks'][0]
        self.assertIn('payload', row)
        self.assertIsInstance(row['payload'], dict)
        self.assertEqual(row['payload']['failure_mode'], 'page_checksum_mismatch')
        self.assertEqual(row['payload']['project_id'], 'proj-a')
        # Whole report must be JSON-encodable so /health renderers do not
        # blow up on the structured payload.
        json.dumps(rendered, default=list)

    def test_status_summary_reads_finding_attributes(self) -> None:
        checks = [
            DoctorFinding('a', 'OK', 'fine'),
            DoctorFinding('b', 'WARN', 'meh'),
            DoctorFinding('c', 'FAIL', 'broken'),
            DoctorFinding('d', 'SKIP', 'skipped'),
            DoctorFinding('e', 'ACTIVATION', 'inactive feature'), DoctorFinding('f', 'INFO', 'useful context'),
        ]
        summary = status_summary(checks)
        self.assertEqual(
            summary, {'ok': 1, 'warn': 1, 'fail': 1, 'skip': 1, 'info': 1, 'activation': 1},
        )


class SafeRunCheckWrapsExceptionsTests(unittest.TestCase):
    def test_safe_run_check_wraps_exception_into_finding(self) -> None:
        def _check_explosive():
            raise RuntimeError('boom')
        finding = safe_run_check(_check_explosive)
        self.assertIsInstance(finding, DoctorFinding)
        self.assertEqual(finding.name, 'explosive')
        self.assertEqual(finding.status, 'FAIL')
        self.assertIn('RuntimeError', finding.message)
        self.assertIn('boom', finding.message)
        self.assertIsNone(finding.payload)

    def test_safe_run_check_passes_through_success_finding(self) -> None:
        sentinel = DoctorFinding('args', 'OK', '1+2')

        def _check_args(a, b):
            return sentinel
        out = safe_run_check(_check_args, 1, 2)
        self.assertIs(out, sentinel)


if __name__ == '__main__':  # pragma: no cover — direct-run convenience
    unittest.main()
