"""Scope -> workspace attribution backfill (JSONL backend).

The encrypted-backend peer lives in test_scope_attribution_sqlcipher.py — the
native crypto backend cannot share a whole-directory pytest run with the ONNX
classifier, and the raw-scope read has a genuinely different branch there.

Every fixture here FORGES the legacy on-disk shape: the live schema retired the
`scope` field, so no supported write path can produce it. Injecting it onto the
raw JSONL line is the only way to reproduce what the migration exists to read.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from datetime import UTC, datetime
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from daecore.memory import MemoryStore  # noqa: E402
from daecore.memory.migrations.scope_attribution import (  # noqa: E402
    LEGACY_ALTERNATE_SCOPES_KEY,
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


def _record(content, *, rid, workspace_id=None, metadata=None):
    created = datetime(2026, 5, 1, 12, 0, 0, tzinfo=UTC)
    return MemoryRecord(
        id=rid,
        content=content,
        tier=MemoryTier.LONG,
        state=MemoryState.ACTIVE,
        source='test',
        types=['observation'],
        workspace_id=workspace_id,
        metadata=dict(metadata or {}),
        created_at=created,
        updated_at=created,
        content_type='observation',
        epistemic_class='agent_authored',
        validation_status='unverified',
    )


def _inject_raw_scopes(store, scopes: dict[str, str]) -> None:
    """Forge the retired `scope` value on whichever backend the store resolved.

    No supported write path can produce it (to_dict dropped the field), so the
    legacy shape is written straight to the persisted column / line.
    """
    backend = store._backend
    connect = getattr(backend, '_connection', None)
    if callable(connect):
        conn = connect()
        for rid, value in scopes.items():
            conn.execute('UPDATE records SET scope = ? WHERE id = ?', (value, rid))
        conn.commit()
        return
    path = Path(store.memory_dir) / 'records.jsonl'
    out = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if payload['id'] in scopes:
            payload['scope'] = scopes[payload['id']]
        out.append(json.dumps(payload))
    path.write_text('\n'.join(out) + '\n', encoding='utf-8')


class _AttributionTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-attr-'))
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
            # The registry stores an ALREADY-normalized remote.
            git_remote='github.com/acme/alpha',
            added_at='2026-05-01T00:00:00Z',
        ))
        config = types.SimpleNamespace(
            memory_root=self._tmp / 'memory', repo_root=self._tmp,
        )
        self.store = MemoryStore(config)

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

    def _records_path(self) -> Path:
        return Path(self.store.memory_dir) / 'records.jsonl'

    def _inject_scopes(self, scopes: dict[str, str]) -> None:
        _inject_raw_scopes(self.store, scopes)

    def _raw_payloads(self) -> dict[str, dict]:
        out = {}
        for line in self._records_path().read_text(encoding='utf-8').splitlines():
            if line.strip():
                payload = json.loads(line)
                out[payload['id']] = payload
        return out


class ScopeAttributionCensusTests(_AttributionTestBase):
    def test_git_remote_scope_auto_resolves_to_workspace(self):
        # The retired `_detect_scope` emitted raw remote URLs; every clone form
        # of the registered remote must land on its workspace.
        self._seed([_record('body one', rid='mem_a')])
        self._inject_scopes({'mem_a': 'https://github.com/acme/alpha.git'})

        result = scope_attribution(self.store)
        self.assertEqual(len(result['census']), 1)
        row = result['census'][0]
        self.assertEqual(row['status'], 'workspace')
        self.assertEqual(row['workspace_id'], 'ws-alpha')
        self.assertEqual(row['workspace_label'], 'alpha')
        self.assertEqual(row['count'], 1)
        self.assertFalse(result['applied'])

    def test_scp_style_remote_scope_resolves_to_same_workspace(self):
        # git@host:org/repo and https://host/org/repo are ONE workspace.
        self._seed([_record('body scp', rid='mem_scp')])
        self._inject_scopes({'mem_scp': 'git@github.com:acme/alpha.git'})

        result = scope_attribution(self.store)
        self.assertEqual(result['census'][0]['workspace_id'], 'ws-alpha')

    def test_absolute_path_scope_resolves_by_root_containment(self):
        # The other machine-derived form: an absolute repo path.
        self._seed([_record('body two', rid='mem_b')])
        self._inject_scopes({'mem_b': str(self.alpha_root)})

        result = scope_attribution(self.store)
        self.assertEqual(result['census'][0]['workspace_id'], 'ws-alpha')

    def test_freetext_scope_is_unmapped(self):
        # An agent-supplied slug is unresolvable by construction.
        self._seed([_record('body three', rid='mem_c')])
        self._inject_scopes({'mem_c': 'agentaugment'})

        result = scope_attribution(self.store)
        row = result['census'][0]
        self.assertEqual(row['status'], 'unmapped')
        self.assertIsNone(row['workspace_id'])
        self.assertEqual(result['unmapped_values'], ['agentaugment'])

    def test_unregistered_remote_scope_is_unmapped_not_guessed(self):
        # A remote that resolves to no REGISTERED workspace must not be
        # attributed to some other workspace.
        self._seed([_record('body four', rid='mem_d')])
        self._inject_scopes({'mem_d': 'https://github.com/acme/other.git'})

        result = scope_attribution(self.store)
        self.assertEqual(result['census'][0]['status'], 'unmapped')

    def test_census_groups_by_value_and_counts(self):
        self._seed([
            _record('b1', rid='m1'), _record('b2', rid='m2'),
            _record('b3', rid='m3'),
        ])
        self._inject_scopes({
            'm1': 'agentaugment', 'm2': 'agentaugment', 'm3': 'skills',
        })
        result = scope_attribution(self.store)
        counts = {r['scope']: r['count'] for r in result['census']}
        self.assertEqual(counts, {'agentaugment': 2, 'skills': 1})
        # Highest count first.
        self.assertEqual(result['census'][0]['scope'], 'agentaugment')

    def test_record_with_workspace_id_is_not_censused(self):
        # Already attributed: no decision to make, so it stays out of the census.
        self._seed([_record('body five', rid='mem_e', workspace_id='ws-alpha')])
        self._inject_scopes({'mem_e': 'agentaugment'})

        result = scope_attribution(self.store)
        self.assertEqual(result['census'], [])
        self.assertEqual(result['records_kept_existing'], 1)

    def test_unregistered_existing_workspace_is_reported_not_overwritten(self):
        self._seed([_record('body six', rid='mem_f', workspace_id='ws-gone')])
        result = scope_attribution(self.store)
        self.assertEqual(result['records_unregistered_workspace'], 1)
        self.assertEqual(result['records_kept_existing'], 0)

    def test_record_without_scope_or_workspace_is_already_unattributed(self):
        self._seed([_record('body seven', rid='mem_g')])
        result = scope_attribution(self.store)
        self.assertEqual(result['census'], [])
        self.assertEqual(result['records_already_unattributed'], 1)

    def test_dry_run_does_not_mutate_the_store(self):
        self._seed([_record('body eight', rid='mem_h')])
        self._inject_scopes({'mem_h': 'https://github.com/acme/alpha.git'})

        scope_attribution(self.store, apply=False)

        # The forged legacy shape survives a census untouched.
        self.assertEqual(
            self._raw_payloads()['mem_h']['scope'],
            'https://github.com/acme/alpha.git',
        )
        self.assertIsNone(self.store.get('mem_h').workspace_id)


class ScopeAttributionApplyTests(_AttributionTestBase):
    def test_apply_refuses_while_unmapped_values_remain(self):
        # Refusing is the whole point: guessing would mis-attribute memory.
        self._seed([_record('body nine', rid='mem_i')])
        self._inject_scopes({'mem_i': 'agentaugment'})

        with self.assertRaises(ScopeAttributionError) as ctx:
            scope_attribution(self.store, apply=True)
        self.assertIn('agentaugment', str(ctx.exception))
        # Refused apply changed nothing.
        self.assertEqual(self._raw_payloads()['mem_i']['scope'], 'agentaugment')

    def test_operator_map_resolves_freetext_scope(self):
        self._seed([_record('body ten', rid='mem_j')])
        self._inject_scopes({'mem_j': 'agentaugment'})

        result = scope_attribution(
            self.store, apply=True, mapping={'agentaugment': 'ws-alpha'},
        )
        self.assertTrue(result['applied'])
        self.assertEqual(result['records_attributed'], 1)
        self.assertEqual(self.store.get('mem_j').workspace_id, 'ws-alpha')

    def test_operator_map_overrides_auto_resolution(self):
        # An explicit mapping is authoritative even over a resolvable remote.
        self._seed([_record('body eleven', rid='mem_k')])
        self._inject_scopes({'mem_k': 'https://github.com/acme/alpha.git'})
        register_workspace(WorkspaceEntry(
            workspace_id='ws-beta', display_name='beta',
            root_path=str(self._tmp / 'beta'), added_at='2026-05-01T00:00:00Z',
        ))

        scope_attribution(
            self.store, apply=True,
            mapping={'https://github.com/acme/alpha.git': 'ws-beta'},
        )
        self.assertEqual(self.store.get('mem_k').workspace_id, 'ws-beta')

    def test_unattribute_unmapped_applies_and_leaves_workspace_none(self):
        self._seed([_record('body twelve', rid='mem_l')])
        self._inject_scopes({'mem_l': 'agentaugment'})

        result = scope_attribution(
            self.store, apply=True, unattribute_unmapped=True,
        )
        self.assertTrue(result['applied'])
        self.assertEqual(result['records_attributed'], 0)
        self.assertEqual(result['records_unattributed'], 1)
        self.assertIsNone(self.store.get('mem_l').workspace_id)
        # The retired key is gone even though nothing was attributed.
        self.assertNotIn('scope', self._raw_payloads()['mem_l'])

    def test_apply_never_overwrites_an_existing_workspace_id(self):
        # The existing value is machine-derived; a legacy scope must not win.
        self._seed([_record('body thirteen', rid='mem_m', workspace_id='ws-alpha')])
        self._inject_scopes({'mem_m': 'https://github.com/acme/other.git'})

        result = scope_attribution(
            self.store, apply=True, unattribute_unmapped=True,
        )
        self.assertTrue(result['applied'])
        self.assertEqual(self.store.get('mem_m').workspace_id, 'ws-alpha')
        # ...and its stale scope is still stripped by the universal rewrite.
        self.assertNotIn('scope', self._raw_payloads()['mem_m'])

    def test_apply_strips_scope_store_wide(self):
        self._seed([
            _record('b-a', rid='m_a'),
            _record('b-b', rid='m_b', workspace_id='ws-alpha'),
        ])
        self._inject_scopes({
            'm_a': 'https://github.com/acme/alpha.git', 'm_b': 'legacy-slug',
        })

        scope_attribution(self.store, apply=True, unattribute_unmapped=True)
        payloads = self._raw_payloads()
        self.assertNotIn('scope', payloads['m_a'])
        self.assertNotIn('scope', payloads['m_b'])

    def test_apply_strips_legacy_alternate_scopes_metadata(self):
        self._seed([_record(
            'body fourteen', rid='mem_n',
            metadata={LEGACY_ALTERNATE_SCOPES_KEY: ['a', 'b'], 'keep': 1},
        )])
        self._inject_scopes({'mem_n': 'https://github.com/acme/alpha.git'})

        result = scope_attribution(self.store, apply=True)
        self.assertEqual(result['alternate_scopes_stripped'], 1)
        metadata = self.store.get('mem_n').metadata
        self.assertNotIn(LEGACY_ALTERNATE_SCOPES_KEY, metadata)
        self.assertEqual(metadata['keep'], 1)  # unrelated metadata survives

    def test_apply_emits_one_audit_event(self):
        from daecore.memory.schema import MemoryEventType

        self._seed([_record('body fifteen', rid='mem_o')])
        self._inject_scopes({'mem_o': 'https://github.com/acme/alpha.git'})

        scope_attribution(self.store, apply=True)
        events = [
            e for e in self.store.list_events()
            if e.event_type == MemoryEventType.WORKSPACE_ATTRIBUTED
        ]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].metadata['records_attributed'], 1)

    def test_rerun_after_apply_does_no_work(self):
        # JSONL has no meta surface, so idempotence rests on the census finding
        # no legacy scope left — assert the BEHAVIOUR, not the marker.
        self._seed([_record('body sixteen', rid='mem_p')])
        self._inject_scopes({'mem_p': 'https://github.com/acme/alpha.git'})

        first = scope_attribution(self.store, apply=True)
        self.assertEqual(first['records_attributed'], 1)

        second = scope_attribution(self.store, apply=True)
        self.assertTrue(second['applied'])
        self.assertEqual(second['census'], [])
        self.assertEqual(second['records_attributed'], 0)
        # The first run's attribution is preserved, not re-done or reverted.
        self.assertEqual(self.store.get('mem_p').workspace_id, 'ws-alpha')

    def test_apply_preserves_unrelated_records_and_events(self):
        self._seed([
            _record('scoped body', rid='m_scoped'),
            _record('clean body', rid='m_clean', workspace_id='ws-alpha'),
        ])
        self._inject_scopes({'m_scoped': 'https://github.com/acme/alpha.git'})
        before = len(self.store.list_records(include_inactive=True))

        scope_attribution(self.store, apply=True)
        after = self.store.list_records(include_inactive=True)
        self.assertEqual(len(after), before)  # no record dropped by the rewrite
        self.assertEqual(self.store.get('m_clean').content, 'clean body')


class ScopeAttributionCliDispatchTests(unittest.TestCase):
    """The `store attribute` leaf: one lifecycle rail per invocation, and the
    apply reaches the store through the same config the handler resolves."""

    def setUp(self):
        # ignore_cleanup_errors: the config-resolved store may hold a backend
        # handle open past the test on Windows; the assertions carry the proof.
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self._prev_home = os.environ.get('DAECORE_HOME')
        os.environ['DAECORE_HOME'] = self._tmp.name
        self.addCleanup(self._restore_home)
        root = Path(self._tmp.name) / 'alpha'
        root.mkdir(parents=True, exist_ok=True)
        register_workspace(WorkspaceEntry(
            workspace_id='ws-alpha',
            display_name='alpha',
            root_path=str(root),
            git_remote='github.com/acme/alpha',
            added_at='2026-05-01T00:00:00Z',
        ))

    def _restore_home(self):
        if self._prev_home is None:
            os.environ.pop('DAECORE_HOME', None)
        else:
            os.environ['DAECORE_HOME'] = self._prev_home

    def _args(self, apply, mapping=None, unmapped='refuse'):
        return types.SimpleNamespace(
            config=None, apply=apply, map=mapping, unmapped=unmapped,
        )

    def _store(self):
        # Build the store the SAME way the handler does, so seed + handler agree
        # on backend + path (DAECORE_HOME-scoped, never the live store).
        from daecore.cli.common import _load_config
        return MemoryStore(_load_config(self._args(apply=False)))

    def _close(self, store):
        try:
            store.backend.close()
        except Exception:
            pass

    def test_dispatch_dry_run_then_apply(self):
        store = self._store()
        with store._locked():
            existing = store._backend._read_records()
            record = _record('cli attribute body', rid='mem_cli_attr')
            existing[record.id] = record
            store._backend._write_records(existing)
        _inject_raw_scopes(
            store, {'mem_cli_attr': 'https://github.com/acme/alpha.git'},
        )
        self._close(store)

        from daecore.cli.attribute_commands import cmd_store_attribute
        output = io.StringIO()
        with redirect_stdout(output):
            rc = cmd_store_attribute(self._args(apply=False))
        self.assertEqual(rc, 0)
        with redirect_stdout(output):
            rc = cmd_store_attribute(self._args(apply=True))
        self.assertEqual(rc, 0)

        rendered = output.getvalue()
        self.assertEqual(rendered.count('lifecycle: daecore store attribute'), 2)
        self.assertEqual(rendered.count('  Success! --'), 2)

        final = self._store()
        self.assertEqual(final.get('mem_cli_attr').workspace_id, 'ws-alpha')
        self._close(final)

    def test_dispatch_refuses_unmapped_without_the_explicit_flag(self):
        store = self._store()
        with store._locked():
            existing = store._backend._read_records()
            record = _record('cli refuse body', rid='mem_cli_refuse')
            existing[record.id] = record
            store._backend._write_records(existing)
        _inject_raw_scopes(store, {'mem_cli_refuse': 'agentaugment'})
        self._close(store)

        from daecore.cli.attribute_commands import cmd_store_attribute
        output = io.StringIO()
        with redirect_stdout(output):
            rc = cmd_store_attribute(self._args(apply=True))
        self.assertNotEqual(rc, 0)

        final = self._store()
        self.assertIsNone(final.get('mem_cli_refuse').workspace_id)
        self._close(final)

    def test_dispatch_rejects_an_unknown_workspace_in_map(self):
        # A typo must fail loud rather than silently attribute to nothing.
        from daecore.cli.attribute_commands import cmd_store_attribute
        output = io.StringIO()
        with redirect_stdout(output):
            rc = cmd_store_attribute(
                self._args(apply=False, mapping=['agentaugment=ws-nope']),
            )
        self.assertNotEqual(rc, 0)

    def test_apply_takes_the_recovery_backup_under_the_store_lock(self):
        """A daemon write landing during the copy (or between backup and
        rewrite) would make a rollback lose that acknowledged write — the
        backup must sit inside the same cross-process critical section as the
        rewrite."""
        import daecore.memory.migrations.content_migration as cm
        from daecore.cli.attribute_commands import cmd_store_attribute

        store = self._store()
        with store._locked():
            existing = store._backend._read_records()
            record = _record('cli lock body', rid='mem_cli_lock')
            existing[record.id] = record
            store._backend._write_records(existing)
        _inject_raw_scopes(
            store, {'mem_cli_lock': 'https://github.com/acme/alpha.git'},
        )
        self._close(store)

        real_backup = cm.backup_store
        seen = {}

        def probing_backup(target_store, out_dir):
            seen['lock_depth'] = target_store._lock_depth
            return real_backup(target_store, out_dir)

        output = io.StringIO()
        with mock.patch.object(cm, 'backup_store', probing_backup), \
                redirect_stdout(output):
            rc = cmd_store_attribute(self._args(apply=True))
        self.assertEqual(rc, 0)
        self.assertGreaterEqual(seen.get('lock_depth', 0), 1)


class LegacyScopeWriterGateTests(_AttributionTestBase):
    """Every normal record rewrite is refused while un-migrated legacy scope
    exists — serialization no longer emits the field, so the first rewrite
    would strip the backfill's only input store-wide."""

    def _fresh_store(self):
        # The clean-verdict cache is per backend instance and the base
        # fixture's seeding already censused ITS instance before injection —
        # a fresh instance re-censuses the raw file, exactly like a new
        # process opening a legacy store.
        config = types.SimpleNamespace(
            memory_root=self._tmp / 'memory', repo_root=self._tmp,
        )
        return MemoryStore(config)

    def _legacy_store(self):
        self._seed([_record('gated body', rid='mem_gate')])
        self._inject_scopes({'mem_gate': 'https://github.com/acme/alpha.git'})
        return self._fresh_store()

    def test_normal_write_is_refused_while_legacy_scope_exists(self):
        store = self._legacy_store()
        with self.assertRaises(LegacyScopeUnmigratedError) as ctx:
            store.remember('a brand new insight')
        self.assertIn('daecore store attribute', str(ctx.exception))
        # The refused write destroyed nothing.
        self.assertEqual(
            self._raw_payloads()['mem_gate']['scope'],
            'https://github.com/acme/alpha.git',
        )

    def test_backfill_lifts_the_freeze_on_the_same_instance(self):
        # A long-lived daemon must start accepting writes the moment the
        # backfill lands — the dirty verdict is never cached.
        store = self._legacy_store()
        with self.assertRaises(LegacyScopeUnmigratedError):
            store.remember('blocked before the backfill')

        scope_attribution(store, apply=True)

        stored = store.remember('accepted after the backfill')
        self.assertIsNotNone(stored)
        self.assertNotIn('scope', self._raw_payloads()[stored.id])

    def test_content_rekey_commit_is_refused_before_attribution(self):
        # Ordering invariant: a content rekey reads through the scope-blind
        # schema, so letting it commit first would strip the field unmapped.
        store = self._legacy_store()
        records = store._backend._read_records()
        with self.assertRaises(LegacyScopeUnmigratedError):
            store._backend.commit_rekey(
                records=records, events=[], edges={}, bindings=None,
            )

    def test_recall_stays_up_and_skips_activation_under_the_freeze(self):
        from daecore.retrieval.context_composer import retrieve_memory_context

        self._seed([_record('searchable zebra insight', rid='mem_read')])
        self._inject_scopes({'mem_read': 'agentaugment'})
        store = self._fresh_store()

        context = retrieve_memory_context(
            store, 'searchable zebra', record_activation=True,
        )
        recalled = {item['memory_id'] for item in context['items']}
        self.assertIn('mem_read', recalled)
        # The activation bump was skipped, not crashed on — and nothing about
        # the record changed on disk.
        self.assertEqual(self._raw_payloads()['mem_read'].get('recall_count', 0), 0)

    def test_clean_store_writes_are_unaffected(self):
        store = self._fresh_store()
        stored = store.remember('no legacy anywhere')
        self.assertIsNotNone(store.get(stored.id))


if __name__ == '__main__':
    unittest.main()
