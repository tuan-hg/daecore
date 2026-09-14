"""Tests for ``daecore.paths.home``.

``home()`` is the canonical resolver — every other module reads
``DAECORE_HOME`` through it. The tests pin down the resolution order
(env override → tilde expansion → fallback) and the whitespace
fall-through, which the pre-extraction implementations got wrong
inconsistently.
"""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.paths import home  # noqa: E402


class PathsHomeTests(unittest.TestCase):
    def test_default_when_env_unset(self):
        # Pop only DAECORE_HOME — `clear=True` would also drop USERPROFILE on
        # Windows, breaking Path.home() itself.
        env = {k: v for k, v in os.environ.items() if k != "DAECORE_HOME"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(home(), Path.home() / ".daecore")

    def test_env_override(self):
        override = Path.home().parent / 'explicit-home'
        with mock.patch.dict(os.environ, {"DAECORE_HOME": str(override)}, clear=False):
            resolved = home()
            self.assertEqual(resolved, override.resolve())

    def test_empty_env_falls_through_to_default(self):
        with mock.patch.dict(os.environ, {"DAECORE_HOME": ""}, clear=False):
            self.assertEqual(home(), Path.home() / ".daecore")

    def test_whitespace_only_env_falls_through(self):
        with mock.patch.dict(os.environ, {"DAECORE_HOME": "   "}, clear=False):
            self.assertEqual(home(), Path.home() / ".daecore")

    def test_tilde_expansion(self):
        with mock.patch.dict(os.environ, {"DAECORE_HOME": "~/custom-dae"}, clear=False):
            resolved = home()
            self.assertEqual(resolved, (Path.home() / "custom-dae").resolve())


if __name__ == "__main__":
    unittest.main()
