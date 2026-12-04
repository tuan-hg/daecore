"""Merkle proofs and signed assurance checkpoints."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from daecore.time_utils import format_time, utc_now

CHECKPOINT_SIGNING_HKDF_SALT = b"checkpoint-signing-key"
CHECKPOINT_SIGNING_HKDF_INFO = b"daecore-checkpoint-ed25519-v1"
LEDGER_SEGMENT_ID = "assurance_ledger"


def derive_signing_seed(master_key: bytes) -> bytes:
    """Derive the stable Ed25519 checkpoint key from the installation key."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    if not isinstance(master_key, bytes | bytearray):
        raise TypeError("master_key must be bytes-like")
    if len(master_key) != 32:
        raise ValueError(f"master_key must be 32 bytes; got {len(master_key)}")
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=CHECKPOINT_SIGNING_HKDF_SALT,
        info=CHECKPOINT_SIGNING_HKDF_INFO,
    ).derive(bytes(master_key))


def _leaf_hash(event_hash: str) -> str:
    return hashlib.sha256(event_hash.encode("ascii")).hexdigest()


def _internal_hash(left: str, right: str) -> str:
    return hashlib.sha256((left + right).encode("ascii")).hexdigest()


def build_merkle_tree(event_hashes: list[str]) -> list[list[str]]:
    """Build bottom-up Merkle layers, duplicating an odd right boundary."""
    if not event_hashes:
        return []
    layers: list[list[str]] = [[_leaf_hash(value) for value in event_hashes]]
    while len(layers[-1]) > 1:
        previous = layers[-1]
        current: list[str] = []
        for index in range(0, len(previous), 2):
            left = previous[index]
            right = previous[index + 1] if index + 1 < len(previous) else left
            current.append(_internal_hash(left, right))
        layers.append(current)
    return layers


def merkle_root(event_hashes: list[str]) -> str:
    tree = build_merkle_tree(event_hashes)
    return "" if not tree else tree[-1][0]


@dataclass(frozen=True, slots=True)
class InclusionProof:
    leaf_index: int
    leaf_hash: str
    audit_path: tuple[tuple[str, bool], ...]
    expected_root: str


def build_inclusion_proof(
    layers: list[list[str]],
    leaf_index: int,
) -> InclusionProof:
    """Read the sibling hashes for one event from an already constructed tree."""
    if not layers:
        raise IndexError("cannot build an inclusion proof against an empty ledger")
    if leaf_index < 0 or leaf_index >= len(layers[0]):
        raise IndexError(
            f"leaf_index {leaf_index} out of range for {len(layers[0])} events"
        )
    index = leaf_index
    path: list[tuple[str, bool]] = []
    for layer in layers[:-1]:
        is_right = index % 2 == 1
        sibling_index = index - 1 if is_right else index + 1
        if sibling_index >= len(layer):
            sibling = layer[index]
            sibling_is_right = True
        else:
            sibling = layer[sibling_index]
            sibling_is_right = not is_right
        path.append((sibling, sibling_is_right))
        index //= 2
    return InclusionProof(
        leaf_index=leaf_index,
        leaf_hash=layers[0][leaf_index],
        audit_path=tuple(path),
        expected_root=layers[-1][0],
    )


def verify_inclusion_proof(proof: InclusionProof) -> bool:
    current = proof.leaf_hash
    for sibling, sibling_is_right in proof.audit_path:
        current = (
            _internal_hash(current, sibling)
            if sibling_is_right
            else _internal_hash(sibling, current)
        )
    return current == proof.expected_root


def canonical_checkpoint_message(
    *,
    checkpoint_id: str,
    timestamp: str,
    segment_hashes: dict[str, str],
    previous_checkpoint_hash: str | None,
) -> bytes:
    return json.dumps(
        {
            "checkpoint_id": checkpoint_id,
            "timestamp": timestamp,
            "segment_hashes": segment_hashes,
            "previous_checkpoint_hash": previous_checkpoint_hash,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sign_checkpoint(
    *,
    signing_seed: bytes,
    checkpoint_id: str,
    timestamp: str,
    segment_hashes: dict[str, str],
    previous_checkpoint_hash: str | None = None,
) -> str:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    message = canonical_checkpoint_message(
        checkpoint_id=checkpoint_id,
        timestamp=timestamp,
        segment_hashes=segment_hashes,
        previous_checkpoint_hash=previous_checkpoint_hash,
    )
    signature = Ed25519PrivateKey.from_private_bytes(bytes(signing_seed)).sign(message)
    return f"ed25519:{signature.hex()}"


def verify_checkpoint_signature(
    *,
    signing_seed: bytes,
    checkpoint: dict[str, Any],
) -> bool:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    signature = checkpoint.get("signature") or ""
    if not isinstance(signature, str) or not signature.startswith("ed25519:"):
        return False
    try:
        verifier = Ed25519PrivateKey.from_private_bytes(
            bytes(signing_seed)
        ).public_key()
        signature_bytes = bytes.fromhex(signature.removeprefix("ed25519:"))
        message = canonical_checkpoint_message(
            checkpoint_id=checkpoint["checkpoint_id"],
            timestamp=checkpoint["timestamp"],
            segment_hashes=checkpoint["segment_hashes"],
            previous_checkpoint_hash=checkpoint.get("previous_checkpoint_hash"),
        )
        verifier.verify(signature_bytes, message)
    except (InvalidSignature, KeyError, TypeError, ValueError):
        return False
    return True


def canonical_checkpoint_digest(checkpoint: dict[str, Any]) -> str:
    return hashlib.sha256(
        canonical_checkpoint_message(
            checkpoint_id=checkpoint["checkpoint_id"],
            timestamp=checkpoint["timestamp"],
            segment_hashes=checkpoint["segment_hashes"],
            previous_checkpoint_hash=checkpoint.get("previous_checkpoint_hash"),
        )
    ).hexdigest()


def write_signed_checkpoint(
    *,
    meta_store: Any,
    ledger: Any,
    signing_seed: bytes,
    checkpoint_id: str | None = None,
) -> dict[str, Any]:
    """Anchor the verified assurance ledger in one signed Merkle checkpoint."""
    events = ledger.verified_events()
    event_hashes = [event.event_hash for event in events]
    root = merkle_root(event_hashes)
    timestamp = format_time(utc_now())
    identity = checkpoint_id or f"ckpt-{uuid4()}"
    if not root:
        raise ValueError("cannot sign an empty assurance ledger")
    latest = meta_store.latest_checkpoint()
    previous_checkpoint_hash = (
        None if latest is None else canonical_checkpoint_digest(latest)
    )
    segment_hashes = {LEDGER_SEGMENT_ID: root}
    signature = sign_checkpoint(
        signing_seed=signing_seed,
        checkpoint_id=identity,
        timestamp=timestamp,
        segment_hashes=segment_hashes,
        previous_checkpoint_hash=previous_checkpoint_hash,
    )
    checkpoint = {
        "checkpoint_id": identity,
        "timestamp": timestamp,
        "segment_hashes": segment_hashes,
        "signature": signature,
        "previous_checkpoint_hash": previous_checkpoint_hash,
    }
    meta_store.seal_assurance_checkpoint(
        checkpoint=checkpoint,
        row_count=len(event_hashes),
        merkle_root=root,
    )
    return checkpoint


__all__ = [
    "CHECKPOINT_SIGNING_HKDF_INFO",
    "CHECKPOINT_SIGNING_HKDF_SALT",
    "InclusionProof",
    "LEDGER_SEGMENT_ID",
    "build_inclusion_proof",
    "build_merkle_tree",
    "canonical_checkpoint_digest",
    "canonical_checkpoint_message",
    "derive_signing_seed",
    "merkle_root",
    "sign_checkpoint",
    "verify_checkpoint_signature",
    "verify_inclusion_proof",
    "write_signed_checkpoint",
]
