"""Verify-* CLI command tests."""
from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

pytestmark = pytest.mark.usefixtures('canonical_store_authority')


class _StubVerdict:
    def __init__(self, key: bytes) -> None:
        self.key = key
        self.backend = type('Backend', (), {'value': 'os_keychain'})()
        self.warning = None


def _patched_resolve(key: bytes):
    return _StubVerdict(key)


class VerifyChainCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xa1' * 32

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _seed_clean_chain(self, n: int = 3) -> None:
        """Seed ``self._tmp`` with a clean chained meta store."""
        from daecore.archon.chain import GENESIS_PREV_HASH, compute_row_hash
        from daecore.archon.decisions import make_decision
        from daecore.storage.meta_store import open_meta_store
        from daecore.time_utils import format_time

        meta = open_meta_store(self._tmp, self._master)
        prev = GENESIS_PREV_HASH
        for i in range(n):
            d = make_decision(action='repair_layer', rationale=f'seed-{i}')
            payload = d.to_payload()
            rh = compute_row_hash(prev, payload)
            meta.append_archon_global(
                decision_id=d.decision_id,
                kind=d.action,
                severity=d.severity,
                payload=payload,
                timestamp=format_time(d.timestamp),
                prev_hash=prev,
                row_hash=rh,
            )
            prev = rh
        meta.close()

    def _make_args(self, **overrides):
        ns = argparse.Namespace(
            home=str(self._tmp),
            format='json',
        )
        for k, v in overrides.items():
            setattr(ns, k, v)
        return ns

    def _capture_stdout(self):
        buf = io.StringIO()
        return patch.object(sys, 'stdout', buf), buf

    def test_master_key_resolution_for_existing_home_is_get_only(self) -> None:
        from daecore.cli import verify_commands

        with patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ) as resolve:
            assert verify_commands._resolve_master_key(self._tmp) == self._master

        resolve.assert_called_once_with(
            encryption_required=True,
            create=False,
            existing_store=True,
        )

    def test_verify_chain_happy_path(self) -> None:
        from daecore.cli.verify_commands import cmd_verify_chain
        self._seed_clean_chain(3)
        captured, buf = self._capture_stdout()
        with captured, patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_verify_chain(self._make_args())
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out['ok'])
        # Single-stream happy path still emits the streams[] array.
        global_stream = next(s for s in out['streams'] if s.get('stream') == 'archon_global')
        self.assertTrue(global_stream['ok'])
        self.assertEqual(global_stream['rows_checked'], 3)

    def test_verify_chain_refuses_on_chain_break(self) -> None:
        from daecore.cli.verify_commands import cmd_verify_chain
        from daecore.storage.meta_store import open_meta_store
        self._seed_clean_chain(3)
        # Tamper.
        meta = open_meta_store(self._tmp, self._master)
        try:
            conn = meta._connection()
            conn.execute(
                "UPDATE archon_global SET payload = ? WHERE id = 2",
                ('{"action":"tampered"}',),
            )
            conn.commit()
        finally:
            meta.close()
        captured, buf = self._capture_stdout()
        with captured, patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_verify_chain(self._make_args())
        self.assertEqual(rc, 1)
        out = json.loads(buf.getvalue())
        self.assertFalse(out['ok'])
        # Global stream break listed inside streams[].
        global_stream = next(s for s in out['streams'] if s.get('stream') == 'archon_global')
        self.assertFalse(global_stream['ok'])
        self.assertEqual(global_stream['row_index'], 1)

    def test_verify_chain_walks_per_project_streams(self) -> None:
        """verify-chain MUST enumerate per-project stores and validate
        each one. Tampering in store.enc.archon_per_project must be
        detected; the streams[] list must include every project's chain.
        """
        from daecore.archon.decisions import (
            ArchonAction,
            DecisionLog,
            make_decision,
        )
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.cli.verify_commands import cmd_verify_chain
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.storage.meta_store import open_meta_store
        # Seed global + two project chains via DecisionLog (so chain
        # hashes are populated by Fix 1's auto-chaining).
        meta = open_meta_store(self._tmp, self._master)
        project_backends: list = []
        try:
            def factory(project_id: str):
                project_dir = self._tmp / 'projects' / project_id
                project_dir.mkdir(parents=True, exist_ok=True)
                pkey = derive_project_key(self._master, project_id)
                backend = SqlcipherBackend(project_dir, pkey)
                project_backends.append(backend)
                return backend
            log = DecisionLog(meta, project_backend_factory=factory)
            for i in range(2):
                log.record(make_decision(
                    action=ArchonAction.REPAIR_LAYER, rationale=f'g-{i}',
                ))
            for i in range(3):
                log.record(make_decision(
                    action=ArchonAction.REPAIR_LAYER, rationale=f'a-{i}',
                    project_id='proj-a',
                ))
            for i in range(2):
                log.record(make_decision(
                    action=ArchonAction.REPAIR_LAYER, rationale=f'b-{i}',
                    project_id='proj-b',
                ))
            # Tamper inside proj-a's per-project chain.
            backend_a = factory('proj-a')
            conn_a = backend_a._connection()
            conn_a.execute(
                "UPDATE archon_per_project SET payload = ? WHERE id = 2",
                ('{"action":"tampered_in_proj_a"}',),
            )
            conn_a.commit()
        finally:
            for b in project_backends:
                try:
                    b.close()
                except Exception:
                    pass
            meta.close()
        captured, buf = self._capture_stdout()
        with captured, patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_verify_chain(self._make_args())
        self.assertEqual(rc, 1)
        out = json.loads(buf.getvalue())
        self.assertFalse(out['ok'])
        # 3 streams checked: global + proj-a + proj-b
        self.assertEqual(out['streams_checked'], 3)
        per_project_streams = {
            s['project_id']: s for s in out['streams'] if 'project_id' in s
        }
        self.assertIn('proj-a', per_project_streams)
        self.assertIn('proj-b', per_project_streams)
        self.assertFalse(per_project_streams['proj-a']['ok'])
        self.assertTrue(per_project_streams['proj-b']['ok'])

    def test_verify_chain_checks_project_stores_when_meta_absent(self) -> None:
        """Project-local audit chains are still verifiable without meta.enc."""
        from daecore.archon.chain import GENESIS_PREV_HASH, compute_row_hash
        from daecore.archon.decisions import make_decision
        from daecore.cli.daemon_commands import derive_project_key
        from daecore.cli.verify_commands import cmd_verify_chain
        from daecore.memory.sqlcipher_backend import SqlcipherBackend
        from daecore.time_utils import format_time

        project_id = 'proj-only'
        project_dir = self._tmp / 'projects' / project_id
        project_dir.mkdir(parents=True, exist_ok=True)
        backend = SqlcipherBackend(
            project_dir,
            derive_project_key(self._master, project_id),
        )
        try:
            prev = GENESIS_PREV_HASH
            for i in range(2):
                decision = make_decision(
                    action='repair_layer',
                    rationale=f'project-only-{i}',
                    project_id=project_id,
                )
                payload = decision.to_payload()
                row_hash = compute_row_hash(prev, payload)
                backend.append_archon_per_project(
                    kind=decision.action,
                    payload=payload,
                    timestamp=format_time(decision.timestamp),
                    decision_id=decision.decision_id,
                    severity=decision.severity,
                    prev_hash=prev,
                    row_hash=row_hash,
                )
                prev = row_hash
            conn = backend._connection()
            conn.execute(
                "UPDATE archon_per_project SET payload = ? WHERE id = 2",
                ('{"action":"tampered_project_only"}',),
            )
            conn.commit()
        finally:
            backend.close()
        self.assertFalse((self._tmp / 'meta.enc').exists())

        captured, buf = self._capture_stdout()
        with captured, patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_verify_chain(self._make_args())
        self.assertEqual(rc, 1)
        out = json.loads(buf.getvalue())
        self.assertFalse(out['ok'])
        self.assertEqual(out['streams_checked'], 1)
        self.assertEqual(out['streams'][0]['project_id'], project_id)
        self.assertFalse(out['streams'][0]['ok'])


class VerifyInclusionCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xa2' * 32

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _seed(self, n: int = 4):
        from daecore.archon.chain import GENESIS_PREV_HASH, compute_row_hash
        from daecore.archon.decisions import make_decision
        from daecore.storage.meta_store import open_meta_store
        from daecore.time_utils import format_time

        meta = open_meta_store(self._tmp, self._master)
        prev = GENESIS_PREV_HASH
        decisions = []
        for i in range(n):
            d = make_decision(action='repair_layer', rationale=f's-{i}')
            payload = d.to_payload()
            rh = compute_row_hash(prev, payload)
            meta.append_archon_global(
                decision_id=d.decision_id,
                kind=d.action,
                severity=d.severity,
                payload=payload,
                timestamp=format_time(d.timestamp),
                prev_hash=prev,
                row_hash=rh,
            )
            decisions.append(d)
            prev = rh
        meta.close()
        return decisions

    def test_verify_inclusion_self_consistent_only_is_warning(self) -> None:
        """With no anchored root AND no --against, proof self-consistency
        alone is tautological. MUST surface as ok=False with reason."""
        from daecore.cli.verify_commands import cmd_verify_inclusion
        decisions = self._seed(4)
        args = argparse.Namespace(
            home=str(self._tmp),
            decision_id=decisions[2].decision_id,
            segment=None,
            against=None,
            format='json',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_verify_inclusion(args)
        # Tautological self-check ⇒ ok=False with no_anchor_available
        # reason. Exit code 2 signals warning tier (proof internally
        # consistent but no independent anchor); distinct from rc=1
        # (anchor_mismatch / proof_self_inconsistent — hard fail).
        self.assertEqual(rc, 2)
        out = json.loads(buf.getvalue())
        self.assertFalse(out['ok'])
        self.assertEqual(out['ok_reason'], 'no_anchor_available')
        self.assertTrue(out['proof_self_consistent'])
        # Audit-path depth still reported.
        self.assertEqual(out['leaf_index'], 2)
        self.assertEqual(out['audit_path_depth'], 2)

    def test_verify_inclusion_against_anchor_alone_passes(self) -> None:
        """With no local merkle_roots row but a matching --against
        offline anchor, ok=True (any_anchor_match=True via the offline
        anchor path). Previously returned ok=False due to a precedence
        bug in the trust formula.
        """
        from daecore.archon.chain import read_global_chain
        from daecore.archon.transparency import (
            build_inclusion_proof,
            canonical_checkpoint_digest,
            derive_signing_seed,
            export_anchor_to_file,
            public_key_hex_for_seed,
            sign_checkpoint,
        )
        from daecore.cli.verify_commands import cmd_verify_inclusion
        from daecore.storage.meta_store import open_meta_store
        from daecore.time_utils import format_time, utc_now
        decisions = self._seed(4)
        # Build an anchor capturing the SAME root the verifier would
        # compute today. NO row in meta.enc.merkle_roots — only the
        # offline anchor as the trust source.
        seed = derive_signing_seed(self._master)
        meta = open_meta_store(self._tmp, self._master)
        try:
            rows = read_global_chain(meta)
            row_hashes = [r.row_hash for r in rows if r.row_hash]
            proof = build_inclusion_proof(row_hashes, 2)
            root = proof.expected_root
        finally:
            meta.close()
        timestamp = format_time(utc_now())
        ckpt = {
            'checkpoint_id': 'ckpt-against-only',
            'timestamp': timestamp,
            'segment_hashes': {'archon_global.seg-001': root},
            'previous_checkpoint_hash': None,
        }
        ckpt['signature'] = sign_checkpoint(
            signing_seed=seed,
            checkpoint_id=ckpt['checkpoint_id'],
            timestamp=ckpt['timestamp'],
            segment_hashes=ckpt['segment_hashes'],
        )
        _ = canonical_checkpoint_digest  # used by verify-checkpoint path
        anchor_path = self._tmp / 'against_alone.json'
        export_anchor_to_file(
            checkpoint=ckpt,
            public_key_hex=public_key_hex_for_seed(seed),
            destination=anchor_path,
        )
        args = argparse.Namespace(
            home=str(self._tmp),
            decision_id=decisions[2].decision_id,
            segment='archon_global.seg-001',
            against=str(anchor_path),
            format='json',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_verify_inclusion(args)
        out = json.loads(buf.getvalue())
        self.assertEqual(rc, 0, msg=f'expected ok=True but got {out}')
        self.assertTrue(out['ok'])
        self.assertEqual(out['ok_reason'], 'anchor_match')
        self.assertTrue(out['against_match'])
        self.assertIsNone(out['anchored_match'])

    def test_verify_inclusion_against_anchored_root_passes(self) -> None:
        """When merkle_roots holds an anchored root for the segment,
        the proof's expected_root MUST match it."""
        from daecore.archon.chain import read_global_chain
        from daecore.archon.transparency import (
            derive_signing_seed,
            write_checkpoint_over_streams,
        )
        from daecore.cli.verify_commands import cmd_verify_inclusion
        from daecore.storage.meta_store import open_meta_store
        decisions = self._seed(4)
        # Persist a Merkle root for the global segment.
        meta = open_meta_store(self._tmp, self._master)
        try:
            rows = read_global_chain(meta)
            seed = derive_signing_seed(self._master)
            write_checkpoint_over_streams(
                meta_store=meta,
                signing_seed=seed,
                streams={'archon_global.seg-001': list(rows)},
            )
        finally:
            meta.close()
        args = argparse.Namespace(
            home=str(self._tmp),
            decision_id=decisions[1].decision_id,
            segment='archon_global.seg-001',
            against=None,
            format='json',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_verify_inclusion(args)
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out['ok'])
        self.assertTrue(out['anchored_match'])
        self.assertEqual(out['anchored_root'], out['expected_root'])

    def test_verify_inclusion_accepts_bare_segment_alias_for_anchored_root(self) -> None:
        """--segment seg-001 must find roots stored as archon_global.seg-001."""
        from daecore.archon.chain import read_global_chain
        from daecore.archon.transparency import (
            derive_signing_seed,
            write_checkpoint_over_streams,
        )
        from daecore.cli.verify_commands import cmd_verify_inclusion
        from daecore.storage.meta_store import open_meta_store
        decisions = self._seed(4)
        meta = open_meta_store(self._tmp, self._master)
        try:
            rows = read_global_chain(meta)
            write_checkpoint_over_streams(
                meta_store=meta,
                signing_seed=derive_signing_seed(self._master),
                streams={'archon_global.seg-001': list(rows)},
            )
        finally:
            meta.close()
        args = argparse.Namespace(
            home=str(self._tmp),
            decision_id=decisions[1].decision_id,
            segment='seg-001',
            against=None,
            format='json',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_verify_inclusion(args)
        out = json.loads(buf.getvalue())
        self.assertEqual(rc, 0, msg=f'expected bare segment alias to pass: {out}')
        self.assertTrue(out['ok'])
        self.assertEqual(out['anchored_segment_id'], 'archon_global.seg-001')

    def test_verify_inclusion_against_anchored_root_detects_uniform_tamper(self) -> None:
        """If the anchored root was captured BEFORE a uniform mutation
        that re-hashed every leaf, the recomputed proof root will not
        match the anchored root → verifier MUST flag the mismatch.
        """
        from daecore.archon.chain import read_global_chain
        from daecore.archon.transparency import (
            derive_signing_seed,
            write_checkpoint_over_streams,
        )
        from daecore.cli.verify_commands import cmd_verify_inclusion
        from daecore.storage.meta_store import open_meta_store
        decisions = self._seed(3)
        meta = open_meta_store(self._tmp, self._master)
        try:
            # Anchor the Merkle root.
            rows = read_global_chain(meta)
            seed = derive_signing_seed(self._master)
            write_checkpoint_over_streams(
                meta_store=meta,
                signing_seed=seed,
                streams={'archon_global.seg-001': list(rows)},
            )
            # Tamper every leaf uniformly (mutate row_hash on all rows).
            conn = meta._connection()
            conn.execute("UPDATE archon_global SET row_hash = row_hash || 'X'")
            conn.commit()
        finally:
            meta.close()
        args = argparse.Namespace(
            home=str(self._tmp),
            decision_id=decisions[1].decision_id,
            segment='archon_global.seg-001',
            against=None,
            format='json',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_verify_inclusion(args)
        # Even though the proof is internally consistent (proof matches
        # the recomputed root), the anchored root from BEFORE the
        # tampering disagrees → fail.
        self.assertEqual(rc, 1)
        out = json.loads(buf.getvalue())
        self.assertFalse(out['ok'])
        self.assertFalse(out['anchored_match'])

    def test_repeated_checkpoint_same_segment_id_does_not_collide(self) -> None:
        """write_checkpoint_over_streams must support successive
        checkpoints over the same logical segment (segment_id stable
        between anchor resets). Without UPSERT the second write hits
        the UNIQUE(segment_id) constraint and fails.
        """
        from daecore.archon.chain import read_global_chain
        from daecore.archon.transparency import (
            derive_signing_seed,
            write_checkpoint_over_streams,
        )
        from daecore.storage.meta_store import open_meta_store
        self._seed(3)
        meta = open_meta_store(self._tmp, self._master)
        try:
            rows = read_global_chain(meta)
            seed = derive_signing_seed(self._master)
            # First checkpoint.
            ckpt1 = write_checkpoint_over_streams(
                meta_store=meta,
                signing_seed=seed,
                streams={'archon_global.seg-001': list(rows)},
            )
            # Second checkpoint on the same segment MUST NOT raise.
            ckpt2 = write_checkpoint_over_streams(
                meta_store=meta,
                signing_seed=seed,
                streams={'archon_global.seg-001': list(rows)},
                previous_checkpoint_hash=ckpt1['checkpoint_id'],
            )
            self.assertNotEqual(ckpt1['checkpoint_id'], ckpt2['checkpoint_id'])
            # Single Merkle root row for the segment (UPSERT in place).
            mr = meta.read_merkle_root('archon_global.seg-001')
            self.assertIsNotNone(mr)
        finally:
            meta.close()

    def test_verify_inclusion_unknown_decision_id_fails(self) -> None:
        from daecore.cli.verify_commands import cmd_verify_inclusion
        self._seed(2)
        args = argparse.Namespace(
            home=str(self._tmp),
            decision_id='AD-does-not-exist',
            segment=None,
            against=None,
            format='json',
        )
        buf_err = io.StringIO()
        buf_out = io.StringIO()
        with patch.object(sys, 'stdout', buf_out), patch.object(
            sys, 'stderr', buf_err,
        ), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_verify_inclusion(args)
        self.assertEqual(rc, 1)


class VerifyCheckpointCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xa3' * 32

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _seed_with_checkpoint(self) -> dict:
        """Write a chained meta store with one persisted checkpoint."""
        from daecore.archon.chain import GENESIS_PREV_HASH, ChainRow, compute_row_hash
        from daecore.archon.decisions import make_decision
        from daecore.archon.transparency import (
            derive_signing_seed,
            write_checkpoint_over_streams,
        )
        from daecore.storage.meta_store import open_meta_store
        from daecore.time_utils import format_time

        meta = open_meta_store(self._tmp, self._master)
        seed = derive_signing_seed(self._master)
        prev = GENESIS_PREV_HASH
        rows = []
        for i in range(3):
            d = make_decision(action='repair_layer', rationale=f'r-{i}')
            payload = d.to_payload()
            rh = compute_row_hash(prev, payload)
            meta.append_archon_global(
                decision_id=d.decision_id,
                kind=d.action,
                severity=d.severity,
                payload=payload,
                timestamp=format_time(d.timestamp),
                prev_hash=prev,
                row_hash=rh,
            )
            rows.append(ChainRow(i, d.decision_id, format_time(d.timestamp), prev, rh, payload))
            prev = rh
        ckpt_payload = write_checkpoint_over_streams(
            meta_store=meta,
            signing_seed=seed,
            streams={'archon_global.seg-001': rows},
        )
        meta.close()
        return ckpt_payload

    def test_verify_checkpoint_happy_path(self) -> None:
        from daecore.cli.verify_commands import cmd_verify_checkpoint
        self._seed_with_checkpoint()
        args = argparse.Namespace(home=str(self._tmp), against=None, format='json')
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_verify_checkpoint(args)
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out['ok'])
        self.assertEqual(out['checkpoints_checked'], 1)
        self.assertTrue(out['checkpoints'][0]['signature_ok'])

    def test_verify_checkpoint_against_anchor_file(self) -> None:
        from daecore.archon.transparency import (
            derive_signing_seed,
            export_anchor_to_file,
            public_key_hex_for_seed,
        )
        from daecore.cli.verify_commands import cmd_verify_checkpoint
        ckpt_payload = self._seed_with_checkpoint()
        # Export an anchor and verify against it.
        seed = derive_signing_seed(self._master)
        anchor_path = self._tmp / 'anchor.json'
        export_anchor_to_file(
            checkpoint=ckpt_payload,
            public_key_hex=public_key_hex_for_seed(seed),
            destination=anchor_path,
        )
        args = argparse.Namespace(
            home=str(self._tmp), against=str(anchor_path), format='json',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_verify_checkpoint(args)
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out['ok'])
        self.assertTrue(out['against']['present_in_live_log'])
        self.assertTrue(out['against']['anchor_signature_ok'])
        self.assertTrue(out['against']['canonical_digest_match'])
        self.assertTrue(out['against']['segment_hashes_match'])

    def test_verify_checkpoint_against_anchor_detects_segment_tampering(self) -> None:
        """Adversarial: anchor exported with seg-hash X; live log
        mutated to seg-hash Y under the same checkpoint_id. The
        verifier MUST fail.
        """
        from daecore.archon.transparency import (
            derive_signing_seed,
            export_anchor_to_file,
            public_key_hex_for_seed,
        )
        from daecore.cli.verify_commands import cmd_verify_checkpoint
        from daecore.storage.meta_store import open_meta_store
        ckpt_payload = self._seed_with_checkpoint()
        seed = derive_signing_seed(self._master)
        anchor_path = self._tmp / 'anchor.json'
        export_anchor_to_file(
            checkpoint=ckpt_payload,
            public_key_hex=public_key_hex_for_seed(seed),
            destination=anchor_path,
        )
        # Tamper with the live checkpoint's segment_hashes (keeping the
        # checkpoint_id stable). The payload column is the source of
        # truth for read_checkpoints; mutate it directly so the verifier
        # sees the tampered segment_hashes.
        meta = open_meta_store(self._tmp, self._master)
        try:
            conn = meta._connection()
            tampered_payload = json.dumps({
                **ckpt_payload,
                'segment_hashes': {'archon_global.seg-001': 'z' * 64},
            }, sort_keys=True)
            conn.execute(
                "UPDATE checkpoints SET payload = ?, segment_hashes_json = ?",
                (tampered_payload, '{"archon_global.seg-001":"' + ('z' * 64) + '"}'),
            )
            conn.commit()
        finally:
            meta.close()
        args = argparse.Namespace(
            home=str(self._tmp), against=str(anchor_path), format='json',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_verify_checkpoint(args)
        # SHOULD fail because anchor's segment-hash digest no longer
        # matches the live checkpoint's segment_hashes column.
        self.assertEqual(rc, 1)
        out = json.loads(buf.getvalue())
        self.assertFalse(out['ok'])
        self.assertTrue(out['against']['present_in_live_log'])
        # Note: the live record's persisted signature was signed against
        # the original segments; on tamper, segment_hashes_match fails.
        self.assertFalse(out['against']['segment_hashes_match'])

    def test_verify_checkpoint_uses_anchor_public_key(self) -> None:
        """An anchor signed under one master key must NOT verify when
        the live seed is derived from a different master. The verifier
        MUST use the anchor's exported public_key_hex.
        """
        from daecore.archon.transparency import (
            derive_signing_seed,
            export_anchor_to_file,
            public_key_hex_for_seed,
            sign_checkpoint,
        )
        from daecore.cli.verify_commands import cmd_verify_checkpoint
        # Seed live store under master A.
        ckpt_payload = self._seed_with_checkpoint()
        # Forge an anchor "signed" under master B but claiming to be
        # the live checkpoint id. Different master ⇒ different public
        # key ⇒ verifier MUST reject.
        master_b = b'\xbb' * 32
        seed_b = derive_signing_seed(master_b)
        anchor_path = self._tmp / 'forged_anchor.json'
        forged_sig = sign_checkpoint(
            signing_seed=seed_b,
            checkpoint_id=ckpt_payload['checkpoint_id'],
            timestamp=ckpt_payload['timestamp'],
            segment_hashes=ckpt_payload['segment_hashes'],
            previous_checkpoint_hash=ckpt_payload.get('previous_checkpoint_hash'),
        )
        forged_ckpt = {**ckpt_payload, 'signature': forged_sig}
        export_anchor_to_file(
            checkpoint=forged_ckpt,
            # Operator-side: legitimate operator's claimed public key (master A).
            public_key_hex=public_key_hex_for_seed(derive_signing_seed(self._master)),
            destination=anchor_path,
        )
        args = argparse.Namespace(
            home=str(self._tmp), against=str(anchor_path), format='json',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_verify_checkpoint(args)
        self.assertEqual(rc, 1)
        out = json.loads(buf.getvalue())
        # The anchor signature MUST NOT verify against the claimed
        # public key (master A) because it was forged with master B.
        self.assertFalse(out['against']['anchor_signature_ok'])


class AnchorExportCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xa4' * 32

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def _seed_checkpoint(self) -> None:
        """Minimal meta store with one checkpoint."""
        from daecore.archon.chain import ChainRow
        from daecore.archon.transparency import (
            derive_signing_seed,
            write_checkpoint_over_streams,
        )
        from daecore.storage.meta_store import open_meta_store

        meta = open_meta_store(self._tmp, self._master)
        seed = derive_signing_seed(self._master)
        # Synthetic chain rows just for the Merkle-root computation.
        rows = [
            ChainRow(i, f'AD-{i}', f'2026-05-27T10:0{i}:00Z', '0' * 64, f'{i:064d}', {'i': i})
            for i in range(3)
        ]
        write_checkpoint_over_streams(
            meta_store=meta,
            signing_seed=seed,
            streams={'archon_global.seg-001': rows},
        )
        meta.close()

    def test_anchor_export_writes_bundle(self) -> None:
        from daecore.cli.verify_commands import cmd_anchor_export
        self._seed_checkpoint()
        dest = self._tmp / 'anchor.json'
        args = argparse.Namespace(
            home=str(self._tmp),
            to='file',
            output=str(dest),
            format='json',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_anchor_export(args)
        self.assertEqual(rc, 0)
        self.assertTrue(dest.exists())
        out = json.loads(buf.getvalue())
        self.assertTrue(out['ok'])
        self.assertEqual(out['media'], 'file')
        self.assertEqual(out['destination'], str(dest))
        self.assertEqual(len(out['public_key_hex']), 64)

    def test_anchor_export_refuses_unknown_media(self) -> None:
        from daecore.cli.verify_commands import cmd_anchor_export
        self._seed_checkpoint()
        args = argparse.Namespace(
            home=str(self._tmp),
            to='cloud',
            output=str(self._tmp / 'a.json'),
            format='json',
        )
        buf = io.StringIO()
        with patch.object(sys, 'stdout', buf), patch(
            'daecore.security.sqlcipher_keystore.resolve_key',
            return_value=_StubVerdict(self._master),
        ):
            rc = cmd_anchor_export(args)
        self.assertEqual(rc, 2)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
