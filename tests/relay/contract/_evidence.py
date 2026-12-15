"""Record only complete, installed comparisons for the three-platform build."""
from __future__ import annotations

import platform
from pathlib import Path

import pytest

from tests.relay._support import ROOT


class InstalledResults:
    def __init__(self, destination: Path):
        self.destination = destination
        self.installation = None
        self.cases = {}
        self.deselected = False

    def pytest_deselected(self, items):
        self.deselected |= bool(items)

    def pytest_runtest_logreport(self, report):
        outcome = 'xfail' if hasattr(report, 'wasxfail') else report.outcome
        self.cases.setdefault(report.nodeid, []).append([report.when, outcome])

    def pytest_sessionfinish(self, session, exitstatus):
        if exitstatus != pytest.ExitCode.OK:
            return
        if self.deselected or self.installation is None:
            raise pytest.UsageError('installation evidence requires a full run with the installed candidate')
        # Record only after a second disk check on the exact environment that ran
        # the comparison. Tests that damage a copy have their own environments.
        self.installation.command()
        wheel = self.installation.wheel
        with pytest.MonkeyPatch.context() as patch:
            patch.syspath_prepend(str(ROOT / 'scripts'))
            import relay_matrix

            result = {
                'system': platform.system(), 'wheel': wheel.path.name, 'sha256': wheel.sha256,
                'installed': relay_matrix.runtime_digest(wheel.members), 'core': relay_matrix.installed_core(),
                'collected': sorted(item.nodeid for item in session.items), 'cases': self.cases,
            }
            try:
                relay_matrix.check_cases(result)
            except ValueError as exc:
                raise pytest.UsageError(str(exc)) from exc
            relay_matrix.write_json(self.destination, result)
