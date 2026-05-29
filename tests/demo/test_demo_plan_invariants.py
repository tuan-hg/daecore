"""Contract tests for the scripted demo plan.

Defect classes:
  CORPUS COMPLETENESS — build_demo_plan must emit exactly 30 records, 3 per
    content_type across all 10 types, with unique well-formed ids and non-empty
    bodies (the recall step needs a non-trivial top-K).
  STEP ORDERING       — the plan exposes the 7 demo steps in their fixed order.
  PLAN-TIME PURITY    — building a plan must not touch the filesystem: the
    sandbox home is created later by the runner, never by build_demo_plan, so no
    test path can leak into the operator's real ~/.daecore.
"""
from __future__ import annotations

import re
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.demo import DemoPlan, build_demo_plan  # noqa: E402
from daecore.demo.scripted_flow import CONTENT_TYPES, DEMO_STEPS  # noqa: E402

_ID_RE = re.compile(r'^demo-[a-z]+-\d{2}$')


@pytest.mark.contract
class DemoPlanContractTests(unittest.TestCase):
    def _plan(self) -> DemoPlan:
        return build_demo_plan(Path(tempfile.gettempdir()) / 'daecore-demo-probe')

    def test_exactly_30_records_three_per_content_type(self) -> None:
        plan = self._plan()
        self.assertEqual(len(plan.seed_records), 30)
        by_type = Counter(r['content_type'] for r in plan.seed_records)
        self.assertEqual(set(by_type), set(CONTENT_TYPES))
        self.assertTrue(all(count == 3 for count in by_type.values()))

    def test_record_ids_unique_and_well_formed(self) -> None:
        plan = self._plan()
        ids = [r['id'] for r in plan.seed_records]
        self.assertEqual(len(ids), len(set(ids)))
        for record in plan.seed_records:
            self.assertRegex(record['id'], _ID_RE)
            self.assertIn(record['content_type'], CONTENT_TYPES)
            self.assertTrue(record['content'].strip(), 'record body must be non-empty')
            self.assertEqual(record['source'], 'demo-seed')

    def test_steps_are_the_seven_in_fixed_order(self) -> None:
        plan = self._plan()
        self.assertEqual(tuple(plan.steps), DEMO_STEPS)
        self.assertEqual(len(DEMO_STEPS), 7)

    def test_build_is_deterministic(self) -> None:
        first = build_demo_plan(Path('demo-home'))
        second = build_demo_plan(Path('demo-home'))
        self.assertEqual(first.seed_records, second.seed_records)
        self.assertEqual(first.steps, second.steps)

    def test_duration_minutes_passthrough_and_default(self) -> None:
        self.assertEqual(build_demo_plan(Path('h'), duration_minutes=42).duration_minutes, 42)
        self.assertEqual(build_demo_plan(Path('h')).duration_minutes, 10)

    def test_building_a_plan_does_not_create_the_home_dir(self) -> None:
        # build_demo_plan is pure plan-time; the runner creates the sandbox
        # home, not this function, so a non-existent home stays absent.
        with tempfile.TemporaryDirectory(prefix='daecore-demo-') as tmp:
            home = Path(tmp) / 'never-created'
            self.assertFalse(home.exists())
            plan = build_demo_plan(home)
            self.assertFalse(home.exists())
            self.assertEqual(plan.home, home)


if __name__ == '__main__':
    unittest.main()
