"""MemoryStore.__init__ encrypted-store auto-routing.

Verifies that bare ``MemoryStore(config)`` calls consult
``<home>/.daecore_ecs_enabled`` and auto-route to SqlcipherBackend when
the marker is present, while remaining identical to the pre-encryption
baseline when the marker is absent.

Also covers the ``_resolve_project_dir_for_auto_route`` ambiguity guard:
when >1 per-project ``store.enc`` exists and no explicit project id is
supplied, the helper raises
``EcsRequiredButUnavailableError`` rather than silently routing to the
first alphabetical project.

Every test uses ``tempfile.mkdtemp(prefix='daecore-ecs-test-')`` so the
operator's live ``~/.daecore`` is never touched.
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

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    )


class StoreAutoRoutingTests(unittest.TestCase):
    """Auto-routing invariants for the encrypted-store marker pattern."""

    def setUp(self) -> None:
        # Every test mkdtemps its own DAECORE_HOME and never touches the
        # operator's live ~/.daecore. The marker lookup anchors to <home>
        # derived from config.memory_root.parent, so the config is shaped
        # with memory_root=<tmp>/memory.
        self._home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self._memory_dir = self._home / 'memory'
        self._memory_dir.mkdir(parents=True, exist_ok=True)
        self._config = types.SimpleNamespace(
            memory_root=self._memory_dir, repo_root=self._home,
        )
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        shutil.rmtree(self._home, ignore_errors=True)

    def test_legacy_no_marker_routes_to_jsonl_when_encryption_not_enabled(self) -> None:
        """Marker absent + no encryption flag → legacy tests stay on JSONL."""
        from daecore.memory.store import (
            ECS_MARKER_FILENAME,
            MemoryStore,
        )

        # Sanity: marker is NOT present.
        self.assertFalse(
            (self._home / ECS_MARKER_FILENAME).exists(),
            'precondition: marker must not exist on a fresh home',
        )

        store = MemoryStore(self._config)
        self.assertEqual(
            store.backend_kind, 'jsonl',
            'bare MemoryStore(config) on a marker-less home must route to '
            'JsonlBackend; auto-routing would break the 2226-test baseline.',
        )
        # Backend class identity confirms — defends against future
        # backend_kind label drift.
        from daecore.memory.jsonl_backend import JsonlBackend
        self.assertIsInstance(store.backend, JsonlBackend)

    def test_fresh_default_encryption_home_routes_to_sqlcipher(self) -> None:
        """Fresh config-default encrypted home writes store.enc, not JSONL."""
        self._config.security = types.SimpleNamespace(encrypt_at_rest=True)
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.memory.store import ECS_MARKER_FILENAME, MemoryStore

        self.assertFalse((self._home / ECS_MARKER_FILENAME).exists())

        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        sentinel_master = b'\x08' * 32

        def fake_resolve(**kwargs):
            return KeystoreVerdict(
                backend=KeystoreBackend.TPM, key=sentinel_master,
            )

        original = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            store = MemoryStore(self._config)
            _remember_typed(store, 'fresh encrypted default probe', ['observation'])
        finally:
            _keystore.resolve_key = original

        self.assertEqual(store.backend_kind, 'sqlcipher')
        self.assertIsInstance(store.backend, SqlcipherBackend)
        self.assertTrue(
            (self._home / 'projects' / 'default' / 'store.enc').is_file(),
        )
        self.assertFalse(
            (self._memory_dir / 'records.jsonl').exists(),
            'fresh encryption-enabled homes must not create plaintext residue',
        )

    def test_marker_present_auto_routes_to_sqlcipher(self) -> None:
        """Marker present + resolvable keystore → SqlcipherBackend auto-routes.

        After migration, the marker exists and every bare
        ``MemoryStore(config)`` call site picks up the encrypted backend
        without source modification.
        """
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.memory.store import (
            ECS_MARKER_FILENAME,
            MemoryStore,
        )

        # Write the marker — mere presence is the signal per the
        # plan's marker-design rule.
        marker = self._home / ECS_MARKER_FILENAME
        marker.touch()

        # Patch the keystore resolver so the test does not depend on a
        # real OS keychain — return a fixed 32-byte verdict that the
        # HKDF derivation will reduce to a stable project key.
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        sentinel_master = b'\x07' * 32

        def fake_resolve(**kwargs):
            return KeystoreVerdict(
                backend=KeystoreBackend.TPM, key=sentinel_master,
            )

        original = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            store = MemoryStore(self._config)
        finally:
            _keystore.resolve_key = original

        self.assertEqual(
            store.backend_kind, 'sqlcipher',
            'marker-present home with resolvable keystore must auto-route '
            'to SqlcipherBackend.',
        )
        self.assertIsInstance(store.backend, SqlcipherBackend)


class ResolveProjectDirAutoRoutingTests(unittest.TestCase):
    """_resolve_project_dir_for_auto_route ambiguity guard.

    Tests exercise the helper directly to avoid the keystore + SqlcipherBackend
    machinery needed for full MemoryStore construction with multiple stores.
    """

    def setUp(self) -> None:
        self._home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self._memory_dir = self._home / 'memory'
        self._memory_dir.mkdir(parents=True, exist_ok=True)
        self._config = types.SimpleNamespace(
            memory_root=self._memory_dir, repo_root=self._home,
        )
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        shutil.rmtree(self._home, ignore_errors=True)

    def _make_store_enc(self, project_id: str) -> Path:
        """Create a <home>/projects/<id>/store.enc stub for testing."""
        project_dir = self._home / 'projects' / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / 'store.enc').touch()
        return project_dir

    def test_multi_project_auto_route_raises_without_explicit_project_id(self) -> None:
        """Two store.enc files + no explicit id → EcsRequiredButUnavailableError."""
        from daecore.memory.store import (
            EcsRequiredButUnavailableError,
            _resolve_project_dir_for_auto_route,
        )
        self._make_store_enc('alpha')
        self._make_store_enc('beta')

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('DAECORE_PROJECT_ID', None)
            with self.assertRaises(EcsRequiredButUnavailableError) as ctx:
                _resolve_project_dir_for_auto_route(self._home, self._config)

        self.assertIn(
            'DAECORE_PROJECT_ID', str(ctx.exception),
            'error message must name DAECORE_PROJECT_ID so the operator '
            'knows how to resolve the ambiguity',
        )

    def test_multi_project_auto_route_uses_config_project_id(self) -> None:
        """Two store.enc files + config.project_id='beta' → routes to beta."""
        from daecore.memory.store import _resolve_project_dir_for_auto_route

        self._make_store_enc('alpha')
        beta_dir = self._make_store_enc('beta')

        config = types.SimpleNamespace(
            memory_root=self._memory_dir,
            repo_root=self._home,
            project_id='beta',
        )

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('DAECORE_PROJECT_ID', None)
            result = _resolve_project_dir_for_auto_route(self._home, config)

        self.assertEqual(result, beta_dir)

    def test_multi_project_auto_route_uses_env_project_id(self) -> None:
        """Two store.enc files + DAECORE_PROJECT_ID=alpha → routes to alpha."""
        from daecore.memory.store import _resolve_project_dir_for_auto_route

        alpha_dir = self._make_store_enc('alpha')
        self._make_store_enc('beta')

        with patch.dict(os.environ, {'DAECORE_PROJECT_ID': 'alpha'}):
            result = _resolve_project_dir_for_auto_route(self._home, self._config)

        self.assertEqual(result, alpha_dir)

    def test_single_project_auto_route_still_works(self) -> None:
        """Regression: exactly one store.enc → auto-routes without error."""
        from daecore.memory.store import _resolve_project_dir_for_auto_route

        only_dir = self._make_store_enc('solo')

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('DAECORE_PROJECT_ID', None)
            result = _resolve_project_dir_for_auto_route(self._home, self._config)

        self.assertEqual(result, only_dir)

    def test_explicit_project_id_for_nonexistent_project_uses_lazy_target(self) -> None:
        """Explicit id with no matching dir on disk → lazy target path returned."""
        from daecore.memory.store import _resolve_project_dir_for_auto_route

        # No projects dir at all — nothing on disk.
        config = types.SimpleNamespace(
            memory_root=self._memory_dir,
            repo_root=self._home,
            project_id='ghost',
        )

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('DAECORE_PROJECT_ID', None)
            result = _resolve_project_dir_for_auto_route(self._home, config)

        expected = self._home / 'projects' / 'ghost'
        self.assertEqual(result, expected)
        # Lazy target — the directory need not exist yet.
        self.assertFalse(result.exists())


if __name__ == '__main__':
    unittest.main()


class BareDeclaredTypesProvenanceTests(unittest.TestCase):
    """A bare ``types=`` without posteriors never routes but IS provenance.

    Classify-only writes ignore caller-declared facets for routing; the
    label must survive in ``declared_types`` (provenance) instead of being
    silently dropped -- the legacy-WAL drain path forwards exactly this
    shape.
    """

    def setUp(self) -> None:
        self._home = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self._memory_dir = self._home / 'memory'
        self._memory_dir.mkdir(parents=True, exist_ok=True)
        self._config = types.SimpleNamespace(
            memory_root=self._memory_dir, repo_root=self._home,
        )
        self.addCleanup(
            lambda: shutil.rmtree(self._home, ignore_errors=True))

    def test_bare_types_land_in_declared_types_not_routing(self) -> None:
        from daecore.memory.store import MemoryStore

        store = MemoryStore(self._config)
        with patch(
            'daecore.memory.engine._get_write_classifier', return_value=None,
        ):
            rec = store.remember('a free-form body', types=['trap'])
        self.assertEqual(rec.types, ['observation'])
        self.assertEqual(rec.declared_types, ['trap'])

    def test_explicit_declared_types_win_over_bare_types(self) -> None:
        from daecore.memory.store import MemoryStore

        store = MemoryStore(self._config)
        with patch(
            'daecore.memory.engine._get_write_classifier', return_value=None,
        ):
            rec = store.remember(
                'a free-form body', types=['trap'],
                declared_types=['legacy-label'],
            )
        self.assertEqual(rec.declared_types, ['legacy-label'])
