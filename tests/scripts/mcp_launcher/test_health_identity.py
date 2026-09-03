"""Health identity and protocol checks the launcher applies before trusting a daemon."""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest import mock

from tests.scripts.mcp_launcher._support import load_launcher_isolated


class HealthIdentityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import tempfile
        cls.launcher = load_launcher_isolated(
            Path(tempfile.mkdtemp()), module_name="mcp_launcher_health_test",
        )

    def test_health_requires_one_positive_integer_process_id(self):
        for pid in (None, True, 0, -1, '4321'):
            with self.subTest(pid=pid):
                self.assertFalse(self.launcher._health_claims_daecore({
                    'pid': pid,
                    'version': '0.2.0',
                    'drain': {'state': 'active'},
                }))

    def test_protocol_identity_rejects_a_boolean_version(self):
        with mock.patch.object(
            self.launcher, '_current_protocol_version', return_value=1,
        ):
            self.assertFalse(self.launcher._protocol_version_matches(True))


if __name__ == '__main__':
    unittest.main()
