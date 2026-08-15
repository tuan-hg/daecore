"""Contract pins for immutable repair-probe findings."""
from __future__ import annotations

import dataclasses
import unittest

from daecore.assurance.repair.probes.findings import ProbeFinding


class ProbeFindingShapeTests(unittest.TestCase):
    def test_finding_is_immutable(self) -> None:
        finding = ProbeFinding("python", "OK", "3.12.5")
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.status = "FAIL"  # type: ignore[misc]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            finding.message = "mutated"  # type: ignore[misc]

    def test_finding_rejects_tuple_iteration(self) -> None:
        finding = ProbeFinding("python", "OK", "3.12.5")
        with self.assertRaises(TypeError):
            name, status, message = finding  # type: ignore[misc]
            _ = (name, status, message)

    def test_finding_payload_defaults_to_none(self) -> None:
        finding = ProbeFinding("python", "OK", "3.12.5")
        self.assertIsNone(finding.payload)
