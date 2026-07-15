"""Attribution backfill against the ENCRYPTED SqlcipherBackend.

Isolated in its own file because the native crypto backend cannot share a
whole-directory pytest run with the ONNX classifier.

This is the LIVE path, and the raw-scope read has a genuinely different branch
here: the retired value survives as an explicit `scope` COLUMN rather than a
JSONL key. A bug in this branch would make the migration a SILENT no-op — the
census would report nothing to do and the operator would believe the store was
already clean — so it is proven directly rather than inferred from the JSONL peer.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import types
import unittest
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.memory import MemoryStore  # noqa: E402
from daecore.memory.migrations.scope_attribution import (  # noqa: E402
    MIGRATION_META_KEY,
    ScopeAttributionError,
    scope_attribution,
)
from daecore.memory.schema import (  # noqa: E402
    LegacyScopeUnmigratedError,
    MemoryRecord,
    MemoryState,
    MemoryTier,
)
from daecore.workspace.registry import (  # noqa: E402
    WorkspaceEntry,
    register_workspace,
)


def _record(content, *, rid, workspace_id=None):
    created = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)
    return MemoryRecord(
        id=rid,
        content=content,
        tier=MemoryTier.LONG,
        state=MemoryState.ACTIVE,
        source='test',
        types=['observation'],
        workspace_id=workspace_id,
        created_at=created,
        updated_at=created,
        content_type='observation',
        epistemic_class='agent_authored',
        validation_status='unverified',
    )


class ScopeAttributionEncryptedBackendTests(unittest.TestCase):
    def setUp(self):
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-attr-enc-'))
        self.addCleanup(shutil.rmtree, self._tmp, ignore_errors=True)
        self._prev_home = os.environ.get('DAECORE_HOME')
        os.environ['DAECORE_HOME'] = str(self._tmp / 'home')
        self.addCleanup(self._restore_home)

        self.alpha_root = self._tmp / 'alpha'
        self.alpha_root.mkdir(parents=True, exist_ok=True)
        register_workspace(WorkspaceEntry(
            workspace_id='ws-alpha',
            display_name='alpha',
            root_path=str(self.alpha_root),
            git_remote='github.com/acme/alpha',
            added_at='2026-05-01T00:00:00Z',
        ))
        config = types.SimpleNamespace(memory_root=self._tmp / 'memory')
        self.store = MemoryStore(
            config, backend='sqlcipher', encryption_key=b'k' * 32,
        )
        self.addCleanup(self.store.backend.close)

    def _restore_home(self):
        if self._prev_home is None:
            os.environ.pop('DAECORE_HOME', None)
        else:
            os.environ['DAECORE_HOME'] = self._prev_home

    def _seed(self, records):
        with self.store._locked():
            existing = self.store._backend._read_records()
            for record in records:
                existing[record.id] = record
            self.store._backend._write_records(existing)

    def _inject_scopes(self, scopes: dict[str, str]) -> None:
        """Forge the retired `scope` COLUMN value the old runtime persisted.

        No supported write path can produce it now (to_dict dropped the field),
        so the legacy shape is written straight to the column.
        """
        conn = self.store._backend._connection()
        for rid, value in scopes.items():
            conn.execute('UPDATE records SET scope = ? WHERE id = ?', (value, rid))
        conn.commit()

    def _scope_column(self, rid: str):
        row = self.store._backend._connection().execute(
            'SELECT scope FROM records WHERE id = ?', (rid,),
        ).fetchone()
        return row['scope']

    def test_census_reads_the_raw_scope_column(self):
        # The load-bearing assertion for the live run: from_dict drops `scope`,
        # so a census built on it would see nothing here.
        self._seed([_record('enc body one', rid='mem_enc_a')])
        self._inject_scopes({'mem_enc_a': 'https://github.com/acme/alpha.git'})
        # Sanity: the record reads as unattributed through the live schema.
        self.assertIsNone(self.store.get('mem_enc_a').workspace_id)

        result = scope_attribution(self.store)
        self.assertEqual(len(result['census']), 1)
        self.assertEqual(result['census'][0]['workspace_id'], 'ws-alpha')
        self.assertEqual(result['census'][0]['count'], 1)

    def test_apply_attributes_and_nulls_the_scope_column(self):
        self._seed([_record('enc body two', rid='mem_enc_b')])
        self._inject_scopes({'mem_enc_b': 'https://github.com/acme/alpha.git'})

        result = scope_attribution(self.store, apply=True)
        self.assertTrue(result['applied'])
        self.assertEqual(result['records_attributed'], 1)
        self.assertEqual(self.store.get('mem_enc_b').workspace_id, 'ws-alpha')
        # The retired column is cleared by the rewrite, not left as residue.
        self.assertIsNone(self._scope_column('mem_enc_b'))

    def test_apply_nulls_scope_on_already_attributed_records_too(self):
        # Stripping is universal; the attribution decision is per-record.
        self._seed([_record('enc body three', rid='mem_enc_c', workspace_id='ws-alpha')])
        self._inject_scopes({'mem_enc_c': 'stale-slug'})

        scope_attribution(self.store, apply=True, unattribute_unmapped=True)
        self.assertEqual(self.store.get('mem_enc_c').workspace_id, 'ws-alpha')
        self.assertIsNone(self._scope_column('mem_enc_c'))

    def test_apply_refuses_while_unmapped_values_remain(self):
        self._seed([_record('enc body four', rid='mem_enc_d')])
        self._inject_scopes({'mem_enc_d': 'agentaugment'})

        with self.assertRaises(ScopeAttributionError):
            scope_attribution(self.store, apply=True)
        # Refused apply left the legacy column intact.
        self.assertEqual(self._scope_column('mem_enc_d'), 'agentaugment')

    def test_marker_makes_a_rerun_a_reported_noop(self):
        # The encrypted backend HAS a meta table, so the marker short-circuits.
        self._seed([_record('enc body five', rid='mem_enc_e')])
        self._inject_scopes({'mem_enc_e': 'https://github.com/acme/alpha.git'})

        first = scope_attribution(self.store, apply=True)
        self.assertTrue(first['applied'])
        self.assertIsNotNone(self.store._backend.get_meta(MIGRATION_META_KEY))

        second = scope_attribution(self.store, apply=True)
        self.assertTrue(second['already_migrated'])
        self.assertFalse(second['applied'])
        # The first run's work stands.
        self.assertEqual(self.store.get('mem_enc_e').workspace_id, 'ws-alpha')

    def test_operator_map_resolves_freetext_on_encrypted_store(self):
        self._seed([_record('enc body six', rid='mem_enc_f')])
        self._inject_scopes({'mem_enc_f': 'agentaugment'})

        result = scope_attribution(
            self.store, apply=True, mapping={'agentaugment': 'ws-alpha'},
        )
        self.assertEqual(result['records_attributed'], 1)
        self.assertEqual(self.store.get('mem_enc_f').workspace_id, 'ws-alpha')
        self.assertIsNone(self._scope_column('mem_enc_f'))

    def _fresh_store(self):
        # The clean-verdict cache is per backend instance and the fixture's
        # seeding already censused ITS instance before injection — a fresh
        # instance re-censuses the raw column, exactly like a new process
        # opening a legacy store.
        config = types.SimpleNamespace(memory_root=self._tmp / 'memory')
        fresh = MemoryStore(config, backend='sqlcipher', encryption_key=b'k' * 32)
        self.addCleanup(fresh.backend.close)
        return fresh

    def test_write_refused_then_lifted_by_the_backfill(self):
        # The live failure mode this guards: every engine write is a
        # full-table rewrite, so ONE post-upgrade remember would NULL the
        # scope column store-wide before the backfill maps it.
        self._seed([_record('enc gated body', rid='mem_enc_gate')])
        self._inject_scopes({'mem_enc_gate': 'https://github.com/acme/alpha.git'})
        store = self._fresh_store()

        with self.assertRaises(LegacyScopeUnmigratedError):
            store.remember('a brand new encrypted insight')
        # The refused write destroyed nothing.
        self.assertEqual(
            self._scope_column('mem_enc_gate'),
            'https://github.com/acme/alpha.git',
        )

        scope_attribution(store, apply=True)

        # The dirty verdict is never cached: the same instance accepts writes
        # the moment the backfill lands.
        stored = store.remember('accepted after the backfill')
        self.assertIsNotNone(store.get(stored.id))

    def test_meta_marker_short_circuits_the_gate_for_new_instances(self):
        self._seed([_record('enc marker body', rid='mem_enc_marker')])
        self._inject_scopes({'mem_enc_marker': 'https://github.com/acme/alpha.git'})
        scope_attribution(self.store, apply=True)

        stored = self._fresh_store().remember('post-migration write')
        self.assertIsNotNone(stored)


if __name__ == '__main__':
    unittest.main()
