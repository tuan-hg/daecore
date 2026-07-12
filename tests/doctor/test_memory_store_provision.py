"""Doctor coverage for ``_memory_stats`` provisioning safety.

``_memory_stats(config)`` is a read-only diagnostic: it must never provision
a project store as a side effect of being asked "what's in the store?". The
home-scoped presence guard (``_store_presence``) can read 'present' while the
``DAECORE_PROJECT_ID``-routed project is a different, unprovisioned project —
``MemoryStore(config)`` in create-mode would happily provision that ghost
project. This module pins the ``create=False`` + ``StoreNotProvisionedError``
fix, mirroring the same ``create=False`` usage already established for
reconcile planning (``daecore.cli.reconcile_commands``).

Every test uses ``tempfile.mkdtemp(prefix='daecore-ecs-test-')`` so the
operator's live ``~/.daecore`` is never touched, and resolves the encrypted
home purely via ``config.memory_root`` (no ``DAECORE_HOME`` env var is set),
matching the convention in ``tests/memory/test_store_auto_routing.py``.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class MemoryStatsGhostProjectTests(unittest.TestCase):
    """A store under the home but a different ``DAECORE_PROJECT_ID``-routed
    project must never be silently provisioned by a doctor read."""

    def setUp(self) -> None:
        self._home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self._memory_dir = self._home / 'memory'
        self._memory_dir.mkdir(parents=True, exist_ok=True)
        self._config = types.SimpleNamespace(
            memory_root=self._memory_dir, repo_root=self._home,
        )
        self.addCleanup(self._cleanup)

        # ECS marker present -- encryption is required, exactly like the
        # marker-present auto-routing tests in test_store_auto_routing.py.
        from daecore.memory.store import ECS_MARKER_FILENAME
        (self._home / ECS_MARKER_FILENAME).touch()

        # A provisioned 'alpha' project satisfies the home-scoped presence
        # guard so _memory_stats proceeds past the absent-store early return.
        alpha_dir = self._home / 'projects' / 'alpha'
        alpha_dir.mkdir(parents=True, exist_ok=True)
        (alpha_dir / 'store.enc').write_bytes(b'')

        # A resolvable keystore verdict -- unfixed code needs a REAL key to
        # actually provision the ghost project, so the test discriminates on
        # the create flag rather than on an incidental keystore failure.
        from daecore.security import sqlcipher_keystore as _keystore
        self._keystore = _keystore
        self._orig_resolve = _keystore.resolve_key
        sentinel_master = b'\x09' * 32

        def fake_resolve(**kwargs):
            return _keystore.KeystoreVerdict(
                backend=_keystore.KeystoreBackend.TPM, key=sentinel_master,
            )
        _keystore.resolve_key = fake_resolve

    def _cleanup(self) -> None:
        self._keystore.resolve_key = self._orig_resolve
        shutil.rmtree(self._home, ignore_errors=True)

    def test_memory_stats_never_provisions_routed_ghost_project(self) -> None:
        beta_store = self._home / 'projects' / 'beta' / 'store.enc'
        self.assertFalse(beta_store.exists())

        with patch.dict(os.environ, {'DAECORE_PROJECT_ID': 'beta'}):
            from daecore.doctor.checks.memory_store import _memory_stats
            stats = _memory_stats(self._config)

        self.assertFalse(
            beta_store.exists(),
            'a doctor read must never provision the routed project store '
            'as a side effect',
        )
        # Zero-state shape -- identical to the home-wide-absent early return.
        self.assertEqual(stats['status'], 'OK')
        self.assertIsNone(stats['path'])
        self.assertFalse(stats['exists'])
        self.assertEqual(stats['records'], 0)
        self.assertEqual(stats['events'], 0)
        self.assertEqual(stats['edges'], 0)
        self.assertEqual(stats['issues'], [])


if __name__ == '__main__':
    unittest.main()
