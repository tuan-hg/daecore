"""Merkle proof and signed-checkpoint tests."""
from __future__ import annotations

import math
from pathlib import Path

import pytest

pytestmark = pytest.mark.usefixtures("canonical_store_authority")


def test_merkle_root_is_deterministic_and_empty_safe() -> None:
    from daecore.assurance.integrity.transparency import merkle_root

    hashes = ["a" * 64, "b" * 64, "c" * 64, "d" * 64]
    assert merkle_root(hashes) == merkle_root(list(hashes))
    assert len(merkle_root(hashes)) == 64
    assert merkle_root([]) == ""


@pytest.mark.parametrize("leaf_count", [1, 2, 3, 5, 16, 31])
def test_every_leaf_has_a_valid_logarithmic_inclusion_proof(leaf_count: int) -> None:
    from daecore.assurance.integrity.transparency import (
        build_inclusion_proof,
        build_merkle_tree,
        verify_inclusion_proof,
    )

    hashes = [f"{index:064x}" for index in range(leaf_count)]
    tree = build_merkle_tree(hashes)
    for index in range(leaf_count):
        proof = build_inclusion_proof(tree, index)
        assert verify_inclusion_proof(proof)
        assert len(proof.audit_path) <= math.ceil(math.log2(leaf_count))


@pytest.mark.parametrize("hashes,index", [([], 0), (["a" * 64], -1), (["a" * 64], 1)])
def test_inclusion_proof_rejects_invalid_index(hashes: list[str], index: int) -> None:
    from daecore.assurance.integrity.transparency import build_inclusion_proof, build_merkle_tree

    with pytest.raises(IndexError):
        build_inclusion_proof(build_merkle_tree(hashes), index)


def test_tampered_inclusion_proof_fails() -> None:
    from daecore.assurance.integrity.transparency import (
        InclusionProof,
        build_inclusion_proof,
        build_merkle_tree,
        verify_inclusion_proof,
    )

    proof = build_inclusion_proof(build_merkle_tree([f"{index:064x}" for index in range(8)]), 3)
    tampered = InclusionProof(
        leaf_index=proof.leaf_index,
        leaf_hash="f" * 64,
        audit_path=proof.audit_path,
        expected_root=proof.expected_root,
    )
    assert not verify_inclusion_proof(tampered)


def test_signing_seed_is_deterministic_and_strictly_sized() -> None:
    from daecore.assurance.integrity.transparency import derive_signing_seed

    master_key = b"s" * 32
    assert derive_signing_seed(master_key) == derive_signing_seed(master_key)
    assert len(derive_signing_seed(master_key)) == 32
    with pytest.raises(ValueError, match="32 bytes"):
        derive_signing_seed(b"short")
    with pytest.raises(TypeError, match="bytes-like"):
        derive_signing_seed("not-bytes")  # type: ignore[arg-type]


def test_signed_checkpoint_verifies_with_the_derived_installation_key() -> None:
    from daecore.assurance.integrity.transparency import (
        derive_signing_seed,
        sign_checkpoint,
        verify_checkpoint_signature,
    )

    seed = derive_signing_seed(b"k" * 32)
    checkpoint = {
        "checkpoint_id": "ckpt-001",
        "timestamp": "2026-08-14T00:00:00Z",
        "segment_hashes": {"assurance_ledger": "a" * 64},
        "previous_checkpoint_hash": None,
    }
    checkpoint["signature"] = sign_checkpoint(signing_seed=seed, **checkpoint)

    assert verify_checkpoint_signature(signing_seed=seed, checkpoint=checkpoint)

    tampered = dict(checkpoint)
    tampered["segment_hashes"] = {"assurance_ledger": "b" * 64}
    assert not verify_checkpoint_signature(signing_seed=seed, checkpoint=tampered)


def test_checkpoint_writer_anchors_the_verified_assurance_ledger(tmp_path: Path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.integrity.transparency import (
        LEDGER_SEGMENT_ID,
        canonical_checkpoint_digest,
        derive_signing_seed,
        verify_checkpoint_signature,
        write_signed_checkpoint,
    )
    from daecore.storage.meta_store import open_meta_store

    master_key = b"m" * 32
    store = open_meta_store(tmp_path, master_key)
    try:
        ledger = store.assurance_ledger()
        ledger.append(
            AssuranceEventType.DECISION_COMMITTED,
            {"decision_kind": "test", "outcome": "accepted"},
            correlation_id="corr-checkpoint",
        )
        seed = derive_signing_seed(master_key)
        first = write_signed_checkpoint(
            meta_store=store,
            ledger=ledger,
            signing_seed=seed,
            checkpoint_id="ckpt-first",
        )

        stored = store.latest_checkpoint()
        assert stored is not None
        assert stored["checkpoint_id"] == "ckpt-first"
        assert verify_checkpoint_signature(signing_seed=seed, checkpoint=stored)
        root = store.read_merkle_root(LEDGER_SEGMENT_ID)
        assert root is not None
        assert root["source_table"] == "assurance_ledger"
        assert root["row_count"] == 1
        assert root["merkle_root"] == first["segment_hashes"][LEDGER_SEGMENT_ID]

        previous = canonical_checkpoint_digest(first)
        second = write_signed_checkpoint(
            meta_store=store,
            ledger=ledger,
            signing_seed=seed,
            checkpoint_id="ckpt-second",
        )
        assert second["previous_checkpoint_hash"] == previous
        assert store.latest_checkpoint()["checkpoint_id"] == "ckpt-second"
    finally:
        store.close()


def test_checkpoint_writer_refuses_a_corrupt_ledger(tmp_path: Path) -> None:
    from daecore.assurance.events import AssuranceEventType
    from daecore.assurance.integrity.transparency import (
        derive_signing_seed,
        write_signed_checkpoint,
    )
    from daecore.assurance.ledger import LedgerIntegrityError
    from daecore.storage.meta_store import open_meta_store

    master_key = b"c" * 32
    store = open_meta_store(tmp_path, master_key)
    try:
        ledger = store.assurance_ledger()
        ledger.append(
            AssuranceEventType.DECISION_COMMITTED,
            {"decision_kind": "test", "outcome": "accepted"},
            correlation_id="corr-corrupt",
        )
        store._connection().execute(
            "UPDATE assurance_ledger SET event_hash=? WHERE sequence=1",
            ("f" * 64,),
        )
        store._connection().commit()

        with pytest.raises(LedgerIntegrityError):
            write_signed_checkpoint(
                meta_store=store,
                ledger=ledger,
                signing_seed=derive_signing_seed(master_key),
            )
        assert store.latest_checkpoint() is None
    finally:
        store.close()
