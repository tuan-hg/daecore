"""MemoryStore construction invariants for the mandatory encrypted store.

The canonical store is always SQLCipher — there is no plaintext fallback and
no routing marker. These tests pin the construction contract: fresh homes
provision ``store.enc`` with no plaintext residue, read-only construction
never provisions, and key resolution is forced GET-ONLY whenever a store
already exists (minting a replacement key over an existing store would render
it permanently unreadable).

Also covers the global-memory location rule: other project-scoped stores and
the retired ``DAECORE_PROJECT_ID`` environment variable cannot partition or
redirect generated memory.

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

import pytest

from tests._helpers.evidence_ids import mem_ref

pytestmark = pytest.mark.usefixtures('canonical_store_authority')

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

_TEST_FACETS = ('trap', 'decision', 'constraint', 'mechanism', 'procedure')

def _remember_typed(store, content, types, **kw):
    """Write a record with EXACTLY `types` as its facet set, deterministically."""
    posteriors = {f: (0.95 if f in types else 0.02) for f in _TEST_FACETS}
    return store.remember(
        content, content_types=list(types), facet_posteriors=posteriors,
        classifier_version='test-clf', tau_version='test-tau', **kw,
    ).record


class StoreConstructionTests(unittest.TestCase):
    """Construction invariants for the mandatory encrypted canonical store."""

    def setUp(self) -> None:
        # Every test mkdtemps its own DAECORE_HOME and never touches the
        # operator's live ~/.daecore. Location resolution anchors to <home>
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

    def _create_encrypted_store(self, master_key: bytes) -> None:
        from daecore.security.keys import derive_project_key
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_schema import init_encrypted_schema

        project_dir = self._home / 'projects' / 'default'
        project_dir.mkdir(parents=True, exist_ok=True)
        key = derive_project_key(master_key, 'default')
        conn = open_encrypted_db(project_dir / 'store.enc', key)
        try:
            init_encrypted_schema(conn)
        finally:
            conn.close()

    def test_fresh_home_provisions_encrypted_store(self) -> None:
        """Fresh home: bare MemoryStore(config) provisions store.enc, mints
        normally (create=True rides through), and leaves no plaintext residue."""
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.memory.store import MemoryStore
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        sentinel_master = b'\x08' * 32
        captured: dict = {}

        def fake_resolve(**kwargs):
            captured.update(kwargs)
            if kwargs.get('create') is False:
                return KeystoreVerdict(
                    backend=KeystoreBackend.UNAVAILABLE, key=None,
                )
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

        try:
            self.assertIsInstance(store.backend, SqlcipherBackend)
            self.assertTrue(
                (self._home / 'projects' / 'default' / 'store.enc').is_file(),
            )
            self.assertFalse(
                (self._memory_dir / 'records.jsonl').exists(),
                'fresh encrypted homes must not create plaintext residue',
            )
            self.assertIs(
                captured.get('create'), True,
                'a genuinely fresh home (no existing store.enc) must still '
                'mint normally',
            )
            self.assertIs(captured.get('existing_store'), False)
        finally:
            store.backend.close()

    def test_preprovisioned_master_is_reused_before_store_creation(self) -> None:
        """A sealed master key can predate the first memory store file."""
        from daecore.memory.store import _resolve_memory_store_key
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        calls = []

        def fake_resolve(**kwargs):
            calls.append(kwargs)
            return KeystoreVerdict(
                backend=KeystoreBackend.TPM,
                key=b'\x17' * 32,
            )

        original = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            store_dir, key = _resolve_memory_store_key(self._config)
        finally:
            _keystore.resolve_key = original

        self.assertEqual(store_dir, self._home / 'projects' / 'default')
        self.assertEqual(len(key), 32)
        self.assertEqual([call['create'] for call in calls], [False])
        self.assertIs(calls[0]['existing_store'], False)
        self.assertFalse((store_dir / 'store.enc').exists())

    def test_machine_derived_probe_does_not_bypass_key_provisioning(self) -> None:
        """A computed weak key is not evidence of persisted key material."""
        from daecore.memory.store import _resolve_memory_store_key
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        calls = []

        def fake_resolve(**kwargs):
            calls.append(kwargs)
            if kwargs['create'] is False:
                return KeystoreVerdict(
                    backend=KeystoreBackend.MACHINE_DERIVED,
                    key=b'\x18' * 32,
                )
            return KeystoreVerdict(
                backend=KeystoreBackend.TPM,
                key=b'\x19' * 32,
            )

        original = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            store_dir, key = _resolve_memory_store_key(self._config)
        finally:
            _keystore.resolve_key = original

        self.assertEqual(store_dir, self._home / 'projects' / 'default')
        self.assertEqual(len(key), 32)
        self.assertEqual([call['create'] for call in calls], [False, True])
        self.assertFalse((store_dir / 'store.enc').exists())

    def test_create_false_raises_for_unprovisioned_global_store(self) -> None:
        """Read-only construction never provisions the global store."""
        from daecore.memory.store import (
            MemoryStore,
            StoreNotProvisionedError,
        )
        with self.assertRaises(StoreNotProvisionedError):
            MemoryStore(self._config, create=False)
        # Nothing provisioned as a side effect (no key sealed, no store).
        self.assertFalse(
            (self._home / 'projects' / 'default' / 'store.enc').exists()
        )

    def test_create_false_forwards_get_only_to_keystore_for_existing_store(self) -> None:
        """An EXISTING-store read under create=False must resolve the key
        GET-ONLY. `create=False` has to be forwarded to `keystore.resolve_key`
        so a higher-priority tier that only became available AFTER the store was
        sealed (e.g. TPM appearing on a store first keyed via the OS keychain)
        cannot MINT a fresh key, win the tier order, and lock the store out. The
        store-absent short-circuit does not cover this: here the store exists, so
        resolution actually runs and the create flag must ride through."""
        from daecore.memory.store import _resolve_memory_store_key
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        # Provision the one global memory store so the create=False
        # store-absent short-circuit does not fire.
        project_dir = self._home / 'projects' / 'default'
        project_dir.mkdir(parents=True, exist_ok=True)
        (project_dir / 'store.enc').touch()

        captured: dict = {}

        def fake_resolve(**kwargs):
            captured.update(kwargs)
            return KeystoreVerdict(
                backend=KeystoreBackend.OS_KEYCHAIN, key=b'\x05' * 32,
            )

        from daecore.security import sqlcipher_keystore as _keystore
        original = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            result = _resolve_memory_store_key(self._config, create=False)
        finally:
            _keystore.resolve_key = original

        self.assertIsNotNone(result, 'existing store must resolve, not bail')
        self.assertIs(
            captured.get('create'), False,
            'create=False must be forwarded to keystore.resolve_key so an '
            'existing-store read is get-only and never mints a replacement key',
        )
        self.assertIs(
            captured.get('existing_store'), True,
            'an existing routed store must be identified to the keychain tier',
        )

    def test_default_create_true_forces_get_only_over_existing_store(self) -> None:
        """F1 regression: a bare MemoryStore(config) (create=True default)
        over an EXISTING store.enc must never mint a replacement key, even
        in the scenario where the resolver would otherwise mint (namespaced
        + legacy both miss). Forwarding the caller's create=True unchanged
        here would let a higher-priority tier that only became available
        AFTER the store was sealed MINT a fresh key, win the tier order,
        and render the existing store.enc PERMANENTLY unreadable. The fix
        forces get-only whenever the store already exists, regardless of
        what the caller passed -- so construction must fail closed
        (EcsRequiredButUnavailableError) rather than mint."""
        from daecore.memory.store import (
            EcsRequiredButUnavailableError,
            MemoryStore,
        )
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        master_key = b'\x30' * 32
        self._create_encrypted_store(master_key)

        captured: dict = {}

        def fake_resolve(**kwargs):
            captured.update(kwargs)
            # A genuinely get-only resolution finding nothing (namespaced
            # and legacy keychain entries both miss) -- the realistic
            # outcome of a get-only resolve on a host where the fix did
            # NOT force create=False would instead be a MINT.
            return KeystoreVerdict(backend=KeystoreBackend.UNAVAILABLE, key=None)

        original = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            with self.assertRaises(EcsRequiredButUnavailableError):
                MemoryStore(self._config)
        finally:
            _keystore.resolve_key = original

        self.assertIs(
            captured.get('create'), False,
            'a default MemoryStore(config) (create=True) over an EXISTING '
            'store must force create=False through to resolve_key -- '
            'minting a fresh key over an existing store would render it '
            'permanently unreadable',
        )
        self.assertIs(captured.get('existing_store'), True)

    def test_default_create_true_over_existing_store_reaches_real_resolver_get_only(
        self,
    ) -> None:
        """Same regression, exercised through the REAL sqlcipher_keystore.
        resolve_key (not mocked at the store.py boundary): both the TPM and
        OS-keychain tiers are stubbed to fall through (no real keychain /
        DPAPI touched), so resolve_key would normally escalate to the
        MACHINE_DERIVED tier and then refuse (encryption required, weak
        tier not allowed without the explicit opt-out env var) -- this
        proves the create=False force threads all the way through the real
        resolver's tier chain, not just a store.py-level mock."""
        from daecore.memory.store import (
            EcsRequiredButUnavailableError,
            MemoryStore,
        )
        from daecore.security import sqlcipher_keystore as sk

        master_key = b'\x41' * 32
        self._create_encrypted_store(master_key)

        keychain_calls: list = []

        def _tpm_none(**kwargs):
            return None

        def _keychain_none(**kwargs):
            keychain_calls.append(kwargs)
            return None

        # The suite exports the weak-tier opt-out globally; this test pins the
        # STRICT default, so clear it for the resolver call.
        import os
        from unittest.mock import patch as _patch

        strict_env = {
            k: v for k, v in os.environ.items()
            if k != 'DAECORE_ENCRYPT_AT_REST_ALLOW_WEAK'
        }
        with _patch.dict(os.environ, strict_env, clear=True), \
                patch.object(sk, '_try_tpm_backend', _tpm_none), \
                patch.object(sk, '_try_os_keychain_backend', _keychain_none):
            with self.assertRaises(EcsRequiredButUnavailableError):
                MemoryStore(self._config)

        self.assertTrue(keychain_calls, 'the OS keychain tier must be consulted')
        self.assertIs(
            keychain_calls[-1].get('create'), False,
            'a default MemoryStore(config) (create=True) over an EXISTING '
            'store must reach the real resolver with create=False',
        )


class GlobalMemoryStoreRoutingTests(unittest.TestCase):
    """Generated memory always resolves to one installation-global store."""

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

    def test_other_project_stores_never_make_memory_routing_ambiguous(self) -> None:
        from daecore.memory.location import resolve_memory_store_location

        self._make_store_enc('alpha')
        self._make_store_enc('beta')

        self.assertEqual(
            resolve_memory_store_location(self._config).store_dir,
            self._home / 'projects' / 'default',
        )

    def test_environment_project_id_cannot_partition_memory(self) -> None:
        from daecore.memory.location import resolve_memory_store_location

        self._make_store_enc('alpha')
        self._make_store_enc('beta')

        with patch.dict(os.environ, {'DAECORE_PROJECT_ID': 'alpha'}):
            result = resolve_memory_store_location(self._config).store_dir

        self.assertEqual(
            result,
            self._home / 'projects' / 'default',
        )

    def test_global_memory_store_uses_one_lazy_target(self) -> None:
        from daecore.memory.location import resolve_memory_store_location

        expected = self._home / 'projects' / 'default'
        self.assertEqual(
            resolve_memory_store_location(self._config).store_dir, expected,
        )
        # Lazy target — the directory need not exist yet.
        self.assertFalse(expected.exists())

    def test_resolved_home_and_config_share_the_same_store_layout(self) -> None:
        from daecore.memory.location import (
            memory_store_location_for_home,
            resolve_memory_store_location,
        )

        from_home = memory_store_location_for_home(self._home)
        from_config = resolve_memory_store_location(self._config)
        self.assertEqual(from_home.home, from_config.home)
        self.assertEqual(from_home.store_dir, from_config.store_dir)
        self.assertIsNone(from_home.repo_root)


class MemoryStoreRecoveryReadOnlyTests(unittest.TestCase):
    """MemoryStore(recovery_ro=True): F5 primitive.

    Read-only construction over a home the active filesystem guard would
    otherwise refuse, without ever minting a key or writing to the
    keychain. Every test uses a mkdtemp home; the real ``~/.daecore`` and
    the real OS keychain are never touched.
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

    def _seed_encrypted_store(self, master_key: bytes) -> None:
        from daecore.security.keys import derive_project_key
        from daecore.storage.encrypted import open_encrypted_db
        from daecore.storage.encrypted_schema import init_encrypted_schema

        project_dir = self._home / 'projects' / 'default'
        project_dir.mkdir(parents=True, exist_ok=True)
        key = derive_project_key(master_key, 'default')
        conn = open_encrypted_db(project_dir / 'store.enc', key)
        try:
            init_encrypted_schema(conn)
        finally:
            conn.close()

    def test_recovery_ro_skips_active_guard_and_opens_read_only(self) -> None:
        """A home the active guard refuses still opens under recovery_ro
        (bypassing the guard, mode='recovery-ro'); a write attempt through
        the resulting connection is refused."""
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.memory.store import MemoryStore
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )
        from daecore.storage import encrypted as _encrypted
        from daecore.storage import fs_safety

        master_key = b'\x50' * 32
        self._seed_encrypted_store(master_key)

        def fake_resolve(**kwargs):
            return KeystoreVerdict(backend=KeystoreBackend.TPM, key=master_key)

        def _refuse(*_args, **_kwargs):
            raise fs_safety.StoreFsUnsafeError('synthetic: unsafe for active use')

        original_resolve = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            with patch.object(fs_safety, 'ensure_active_store_fs', _refuse):
                # Active (default) construction is refused by the guard.
                with self.assertRaises(fs_safety.StoreFsUnsafeError):
                    MemoryStore(self._config)
                # recovery_ro bypasses the guard and opens read-only.
                store = MemoryStore(self._config, recovery_ro=True)
        finally:
            _keystore.resolve_key = original_resolve

        try:
            self.assertIsInstance(store.backend, SqlcipherBackend)
            self.assertEqual(store.backend._mode, 'recovery-ro')
            with self.assertRaises(_encrypted._sqlcipher.DatabaseError):
                store.backend.enqueue_projection(mem_ref('recovery_probe'))
        finally:
            store.backend.close()

    def test_recovery_ro_never_mints_over_absent_store(self) -> None:
        """recovery_ro over a project with no store.enc yet must fail
        closed before ever consulting the keystore -- never mint."""
        from daecore.memory.store import (
            MemoryStore,
            StoreNotProvisionedError,
        )
        from daecore.security import sqlcipher_keystore as _keystore

        calls: list = []

        def fake_resolve(**kwargs):
            calls.append(kwargs)
            raise AssertionError('resolve_key must not be called in this scenario')

        original = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            with self.assertRaises(StoreNotProvisionedError):
                MemoryStore(self._config, recovery_ro=True)
        finally:
            _keystore.resolve_key = original
        self.assertEqual(
            calls, [],
            'recovery_ro over an absent store must never consult the keystore',
        )

    def test_safe_home_default_recovery_ro_false_behavior_unchanged(self) -> None:
        """Default (recovery_ro=False) construction on a SAFE home is
        unaffected: active mode, normal writes succeed."""
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.memory.store import MemoryStore
        from daecore.security import sqlcipher_keystore as _keystore
        from daecore.security.sqlcipher_keystore import (
            KeystoreBackend,
            KeystoreVerdict,
        )

        master_key = b'\x51' * 32
        self._seed_encrypted_store(master_key)

        def fake_resolve(**kwargs):
            return KeystoreVerdict(backend=KeystoreBackend.TPM, key=master_key)

        original = _keystore.resolve_key
        _keystore.resolve_key = fake_resolve
        try:
            store = MemoryStore(self._config)
        finally:
            _keystore.resolve_key = original
        try:
            self.assertIsInstance(store.backend, SqlcipherBackend)
            self.assertEqual(store.backend._mode, 'active')
            _remember_typed(
                store, 'safe-home unchanged behavior probe', ['observation'],
            )
        finally:
            store.backend.close()


class BareDeclaredTypesProvenanceTests(unittest.TestCase):
    """A bare ``content_types=`` without posteriors never routes but is provenance.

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
            rec = store.remember('a free-form body', content_types=['trap']).record
        self.assertEqual(rec.content_types, ['observation'])
        self.assertEqual(rec.declared_types, ['trap'])

    def test_explicit_declared_types_win_over_bare_types(self) -> None:
        from daecore.memory.store import MemoryStore

        store = MemoryStore(self._config)
        with patch(
            'daecore.memory.engine._get_write_classifier', return_value=None,
        ):
            rec = store.remember(
                'a free-form body', content_types=['trap'],
                declared_types=['legacy-label'],
            ).record
        self.assertEqual(rec.declared_types, ['legacy-label'])


if __name__ == '__main__':
    unittest.main()
