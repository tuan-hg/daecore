"""Unit tests for the per-package coverage-gate internals.

`tools/test/check_baseline.py` is the rebalancing safety net: it enforces a
per-package line/branch floor so a consolidation can't drop edge-case coverage
in one gated package behind a gain in another. These tests pin the two pieces
that fail silently if they regress:

  - PACKAGE ATTRIBUTION — each coverage file maps to exactly one gated package
    on a path boundary, so ``store`` never absorbs a ``storage`` file.
  - METRIC MATH — rate-from-counts (incl. the empty-package = 1.0 convention)
    and the display aggregate.

Loaded by file path because the gate lives under tools/test/, not on the
package import path.
"""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_MOD_NAME = '_check_baseline_under_test'
_SPEC = importlib.util.spec_from_file_location(
    _MOD_NAME, ROOT / 'tools' / 'test' / 'check_baseline.py',
)
check_baseline = importlib.util.module_from_spec(_SPEC)
# Register before exec: dataclass(slots=True) resolves cls.__module__ via
# sys.modules during class creation and fails if the module is absent.
sys.modules[_MOD_NAME] = check_baseline
_SPEC.loader.exec_module(check_baseline)


@pytest.mark.contract
class PackageAttributionTests(unittest.TestCase):
    def test_storage_file_is_not_absorbed_by_store(self) -> None:
        # The substring trap: a naive `'store' in filename` would also match
        # storage. Boundary matching keeps them distinct.
        self.assertEqual(
            check_baseline._package_for('src/daecore/storage/meta_store.py'),
            'src/daecore/storage',
        )

    def test_store_file_attributed_to_store(self) -> None:
        # Windows backslashes must normalize.
        self.assertEqual(
            check_baseline._package_for('src\\daecore\\store\\index.py'),
            'src/daecore/store',
        )

    def test_absolute_path_prefix_is_tolerated(self) -> None:
        self.assertEqual(
            check_baseline._package_for('C:/build/src/daecore/doctor/three_state.py'),
            'src/daecore/doctor',
        )

    def test_ungated_package_returns_none(self) -> None:
        # `ui` is intentionally not in the gated set.
        self.assertIsNone(check_baseline._package_for('src/daecore/ui/app.py'))


class MetricMathTests(unittest.TestCase):
    def test_rate_from_counts(self) -> None:
        m = check_baseline._metrics_from_counts(8, 10, 3, 4)
        self.assertEqual(m.line_rate, 0.8)
        self.assertEqual(m.branch_rate, 0.75)
        self.assertEqual((m.covered_lines, m.total_lines), (8, 10))

    def test_empty_package_is_full_coverage(self) -> None:
        # No measured lines/branches → 1.0, never a divide-by-zero or 0.0 floor.
        m = check_baseline._metrics_from_counts(0, 0, 0, 0)
        self.assertEqual(m.line_rate, 1.0)
        self.assertEqual(m.branch_rate, 1.0)

    def test_aggregate_sums_counts_not_rates(self) -> None:
        # Unequal totals so sum-of-counts diverges from a naive mean-of-rates:
        # lines 10/110 = 0.0909 vs mean (0.9 + 0.01)/2 = 0.455; branches 9/42
        # = 0.2143 vs mean (0.5 + 0.2)/2 = 0.35. The rate assertions fail if
        # _aggregate averages rates instead of summing counts.
        agg = check_baseline._aggregate({
            'a': check_baseline._metrics_from_counts(9, 10, 1, 2),
            'b': check_baseline._metrics_from_counts(1, 100, 8, 40),
        })
        self.assertEqual((agg.covered_lines, agg.total_lines), (10, 110))
        self.assertEqual(agg.line_rate, 10 / 110)
        self.assertEqual((agg.covered_branches, agg.total_branches), (9, 42))
        self.assertEqual(agg.branch_rate, 9 / 42)


if __name__ == '__main__':
    unittest.main()
