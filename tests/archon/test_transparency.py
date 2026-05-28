"""Transparency-log mechanics tests.

Covers Merkle tree + inclusion proofs, ed25519 checkpoint signing,
checkpoint-over-streams writer, and offline anchor export round-trip.
"""
from __future__ import annotations

import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class MerkleTreeTests(unittest.TestCase):
    def test_merkle_root_deterministic(self) -> None:
        from daecore.archon.transparency import merkle_root
        hashes = ['a' * 64, 'b' * 64, 'c' * 64, 'd' * 64]
        r1 = merkle_root(hashes)
        r2 = merkle_root(hashes)
        self.assertEqual(r1, r2)
        self.assertEqual(len(r1), 64)

    def test_merkle_root_empty_returns_empty(self) -> None:
        from daecore.archon.transparency import merkle_root
        self.assertEqual(merkle_root([]), '')

    def test_inclusion_proof_round_trip_power_of_two(self) -> None:
        """Build proof for every leaf in a 4-leaf tree; each must verify."""
        from daecore.archon.transparency import (
            build_inclusion_proof,
            verify_inclusion_proof,
        )
        hashes = [f'{i:064d}' for i in range(4)]
        for i in range(4):
            proof = build_inclusion_proof(hashes, i)
            self.assertTrue(verify_inclusion_proof(proof))

    def test_inclusion_proof_round_trip_odd_boundary(self) -> None:
        """5-leaf tree exercises the odd-leaf-duplication branch."""
        from daecore.archon.transparency import (
            build_inclusion_proof,
            verify_inclusion_proof,
        )
        hashes = [f'{i:064d}' for i in range(5)]
        for i in range(5):
            proof = build_inclusion_proof(hashes, i)
            self.assertTrue(verify_inclusion_proof(proof))

    def test_inclusion_proof_depth_is_log_n(self) -> None:
        """audit_path length scales with log2(n)."""
        from daecore.archon.transparency import build_inclusion_proof
        # 16 leaves → depth 4.
        hashes = [f'{i:064d}' for i in range(16)]
        proof = build_inclusion_proof(hashes, 0)
        self.assertEqual(len(proof.audit_path), 4)
        # 32 leaves → depth 5.
        hashes32 = [f'{i:064d}' for i in range(32)]
        proof32 = build_inclusion_proof(hashes32, 7)
        self.assertEqual(len(proof32.audit_path), 5)
        # Generally: ceil(log2(n)) <= depth.
        for n in (3, 7, 100):
            hashes_n = [f'{i:064d}' for i in range(n)]
            p_n = build_inclusion_proof(hashes_n, n - 1)
            self.assertGreaterEqual(
                len(p_n.audit_path), math.ceil(math.log2(n)) - 1,
            )

    def test_tampered_proof_fails_verification(self) -> None:
        from daecore.archon.transparency import (
            InclusionProof,
            build_inclusion_proof,
            verify_inclusion_proof,
        )
        hashes = [f'{i:064d}' for i in range(8)]
        proof = build_inclusion_proof(hashes, 3)
        self.assertTrue(verify_inclusion_proof(proof))
        # Tamper with the leaf hash → must fail.
        bad = InclusionProof(
            leaf_index=proof.leaf_index,
            leaf_hash='f' * 64,
            audit_path=list(proof.audit_path),
            expected_root=proof.expected_root,
        )
        self.assertFalse(verify_inclusion_proof(bad))


class CheckpointSigningTests(unittest.TestCase):
    def setUp(self) -> None:
        from daecore.archon.transparency import derive_signing_seed
        self._master = b'\xee' * 32
        self._seed = derive_signing_seed(self._master)

    def test_derive_signing_seed_deterministic(self) -> None:
        from daecore.archon.transparency import derive_signing_seed
        s1 = derive_signing_seed(self._master)
        s2 = derive_signing_seed(self._master)
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1), 32)

    def test_sign_then_verify_checkpoint_round_trip(self) -> None:
        from daecore.archon.transparency import (
            sign_checkpoint,
            verify_checkpoint_signature,
        )
        sig = sign_checkpoint(
            signing_seed=self._seed,
            checkpoint_id='ckpt-001',
            timestamp='2026-05-27T12:00:00Z',
            segment_hashes={'archon_global.seg-001': 'a' * 64},
            previous_checkpoint_hash=None,
        )
        self.assertTrue(sig.startswith('ed25519:'))
        ckpt = {
            'checkpoint_id': 'ckpt-001',
            'timestamp': '2026-05-27T12:00:00Z',
            'segment_hashes': {'archon_global.seg-001': 'a' * 64},
            'previous_checkpoint_hash': None,
            'signature': sig,
        }
        self.assertTrue(verify_checkpoint_signature(signing_seed=self._seed, checkpoint=ckpt))

    def test_tampered_checkpoint_fails_verification(self) -> None:
        from daecore.archon.transparency import (
            sign_checkpoint,
            verify_checkpoint_signature,
        )
        sig = sign_checkpoint(
            signing_seed=self._seed,
            checkpoint_id='ckpt-002',
            timestamp='2026-05-27T13:00:00Z',
            segment_hashes={'archon_global.seg-001': 'b' * 64},
            previous_checkpoint_hash=None,
        )
        # Mutate the segment hashes; signature MUST no longer verify.
        ckpt_tampered = {
            'checkpoint_id': 'ckpt-002',
            'timestamp': '2026-05-27T13:00:00Z',
            'segment_hashes': {'archon_global.seg-001': 'X' * 64},
            'previous_checkpoint_hash': None,
            'signature': sig,
        }
        self.assertFalse(
            verify_checkpoint_signature(signing_seed=self._seed, checkpoint=ckpt_tampered),
        )

    def test_verify_with_wrong_seed_fails(self) -> None:
        from daecore.archon.transparency import (
            derive_signing_seed,
            sign_checkpoint,
            verify_checkpoint_signature,
        )
        other_seed = derive_signing_seed(b'\x77' * 32)
        sig = sign_checkpoint(
            signing_seed=self._seed,
            checkpoint_id='ckpt-003',
            timestamp='2026-05-27T14:00:00Z',
            segment_hashes={},
        )
        ckpt = {
            'checkpoint_id': 'ckpt-003',
            'timestamp': '2026-05-27T14:00:00Z',
            'segment_hashes': {},
            'previous_checkpoint_hash': None,
            'signature': sig,
        }
        # Different seed → verification fails.
        self.assertFalse(verify_checkpoint_signature(signing_seed=other_seed, checkpoint=ckpt))


class WriteCheckpointOverStreamsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)
        self._master = b'\xab' * 32

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_write_checkpoint_over_streams_persists_roots_and_signature(self) -> None:
        from daecore.archon.chain import ChainRow
        from daecore.archon.transparency import (
            derive_signing_seed,
            verify_checkpoint_signature,
            write_checkpoint_over_streams,
        )
        from daecore.storage.meta_store import open_meta_store
        meta = open_meta_store(self._tmp, self._master)
        try:
            seed = derive_signing_seed(self._master)
            row_hashes = [f'{i:064d}' for i in range(4)]
            rows = [
                ChainRow(i, f'AD-{i}', f'2026-05-27T10:0{i}:00Z', '0' * 64, h, {'i': i})
                for i, h in enumerate(row_hashes)
            ]
            payload = write_checkpoint_over_streams(
                meta_store=meta,
                signing_seed=seed,
                streams={'archon_global.seg-001': rows},
            )
            # Checkpoint persisted.
            stored = meta.latest_checkpoint()
            self.assertIsNotNone(stored)
            self.assertEqual(stored['checkpoint_id'], payload['checkpoint_id'])
            self.assertIn('archon_global.seg-001', stored['segment_hashes'])
            # Signature verifies.
            self.assertTrue(verify_checkpoint_signature(signing_seed=seed, checkpoint=stored))
            # Merkle root persisted.
            mr = meta.read_merkle_root('archon_global.seg-001')
            self.assertIsNotNone(mr)
            self.assertEqual(mr['source_table'], 'archon_global')
            self.assertEqual(mr['row_count'], 4)
        finally:
            meta.close()


class AnchorExportTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = Path(tempfile.mkdtemp(prefix='daecore-ecs-test-'))
        self.addCleanup(self._cleanup)

    def _cleanup(self) -> None:
        shutil.rmtree(self._tmp, ignore_errors=True)

    def test_anchor_export_to_file_round_trip(self) -> None:
        from daecore.archon.transparency import (
            derive_signing_seed,
            export_anchor_to_file,
            load_anchor_from_file,
            public_key_hex_for_seed,
        )
        master = b'\xcd' * 32
        seed = derive_signing_seed(master)
        public_hex = public_key_hex_for_seed(seed)
        checkpoint = {
            'checkpoint_id': 'ckpt-anchor-001',
            'timestamp': '2026-05-27T15:00:00Z',
            'segment_hashes': {'archon_global.seg-001': 'a' * 64},
            'previous_checkpoint_hash': None,
            'signature': 'ed25519:00' * 32,
        }
        dest = self._tmp / 'anchor.json'
        export_anchor_to_file(
            checkpoint=checkpoint, public_key_hex=public_hex, destination=dest,
        )
        self.assertTrue(dest.exists())
        bundle = load_anchor_from_file(dest)
        self.assertEqual(bundle['checkpoint']['checkpoint_id'], 'ckpt-anchor-001')
        self.assertEqual(bundle['public_key_hex'], public_hex)
        self.assertEqual(bundle['media'], 'file')

    def test_anchor_export_rejects_unknown_media(self) -> None:
        from daecore.archon.transparency import export_anchor_to_file
        with self.assertRaises(ValueError):
            export_anchor_to_file(
                checkpoint={
                    'checkpoint_id': 'ckpt',
                    'timestamp': 't',
                    'segment_hashes': {},
                    'signature': 'ed25519:00',
                },
                public_key_hex='aa' * 32,
                destination=self._tmp / 'anchor.json',
                media='cloud',
            )

    def test_public_key_hex_for_seed_deterministic(self) -> None:
        from daecore.archon.transparency import derive_signing_seed, public_key_hex_for_seed
        seed1 = derive_signing_seed(b'\x11' * 32)
        seed2 = derive_signing_seed(b'\x11' * 32)
        self.assertEqual(
            public_key_hex_for_seed(seed1),
            public_key_hex_for_seed(seed2),
        )
        self.assertEqual(len(public_key_hex_for_seed(seed1)), 64)


if __name__ == '__main__':  # pragma: no cover
    unittest.main()
