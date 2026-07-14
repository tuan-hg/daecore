"""Smoke test — the e2e daemon harness boots and tears down cleanly."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.archon.reconcilers import EXPECTED_RECONCILER_IDS  # noqa: E402
from tests._helpers.e2e_daemon import spawn_daemon  # noqa: E402


@pytest.mark.e2e
class HarnessSmokeTests(unittest.TestCase):
    def test_spawn_yields_running_daemon_with_bus_and_registry(self) -> None:
        with spawn_daemon() as daemon:
            self.assertIsNotNone(daemon.registry, 'registry must be allocated')
            self.assertIsNotNone(daemon.bus(), 'bus must be attached')
            self.assertEqual(len(daemon.registry.reconciler_ids()), len(EXPECTED_RECONCILER_IDS))

    def test_reconciler_cycle_advances_recent_evaluations(self) -> None:
        with spawn_daemon() as daemon:
            daemon.wait_for_cycle(n=1)
            self.assertGreaterEqual(
                len(daemon.recent_evaluations()),
                len(daemon.registry.reconciler_ids()),
            )

    def test_snapshot_file_is_written_under_harness_home(self) -> None:
        with spawn_daemon() as daemon:
            daemon.wait_for_cycle(n=1)
            snapshot = daemon.read_snapshot()
            self.assertIsNotNone(snapshot, 'snapshot must land within one cycle')
            self.assertIn('reconcilers', snapshot)

    def test_home_isolation_holds(self) -> None:
        """Harness must not touch the operator's real ``~/.daecore``."""
        with spawn_daemon() as daemon:
            daemon.wait_for_cycle(n=2)
            # Anything the loop wrote landed under daemon.home, not the
            # real user home. Verified via paths.home patch — re-import
            # to confirm the patch is still active in this scope.
            from daecore.paths import home as resolved_home
            self.assertEqual(resolved_home(), daemon.home)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
