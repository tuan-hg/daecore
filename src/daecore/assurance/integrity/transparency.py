"""Merkle proofs, signed checkpoints, and offline assurance anchors."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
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
    event_hashes: list[str],
    leaf_index: int,
) -> InclusionProof:
    if not event_hashes:
        raise IndexError("cannot build an inclusion proof against an empty ledger")
    if leaf_index < 0 or leaf_index >= len(event_hashes):
        raise IndexError(
            f"leaf_index {leaf_index} out of range for {len(event_hashes)} events"
        )
    layers = build_merkle_tree(event_hashes)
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


def verify_checkpoint_signature_with_public_key(
    *,
    public_key_hex: str,
    checkpoint: dict[str, Any],
) -> bool:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    signature = checkpoint.get("signature") or ""
    if not isinstance(signature, str) or not signature.startswith("ed25519:"):
        return False
    try:
        verifier = Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key_hex))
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


def public_key_hex_for_seed(signing_seed: bytes) -> str:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    public_key = Ed25519PrivateKey.from_private_bytes(bytes(signing_seed)).public_key()
    return public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    ).hex()


def verify_checkpoint_signature(
    *,
    signing_seed: bytes,
    checkpoint: dict[str, Any],
) -> bool:
    return verify_checkpoint_signature_with_public_key(
        public_key_hex=public_key_hex_for_seed(signing_seed),
        checkpoint=checkpoint,
    )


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
    previous_checkpoint_hash: str | None = None,
) -> dict[str, Any]:
    """Anchor the verified assurance ledger in one signed Merkle checkpoint."""
    ledger.verify_integrity()
    events = ledger.events()
    event_hashes = [event.event_hash for event in events]
    root = merkle_root(event_hashes)
    timestamp = format_time(utc_now())
    identity = checkpoint_id or f"ckpt-{uuid4()}"
    existing = meta_store.read_merkle_root(LEDGER_SEGMENT_ID)
    if root:
        values = {
            "segment_id": LEDGER_SEGMENT_ID,
            "source_table": "assurance_ledger",
            "project_id": None,
            "row_count": len(event_hashes),
            "merkle_root": root,
            "timestamp": timestamp,
        }
        if existing is None:
            meta_store.append_merkle_root(**values)
        else:
            meta_store.replace_merkle_root(**values)
    segment_hashes = {LEDGER_SEGMENT_ID: root}
    signature = sign_checkpoint(
        signing_seed=signing_seed,
        checkpoint_id=identity,
        timestamp=timestamp,
        segment_hashes=segment_hashes,
        previous_checkpoint_hash=previous_checkpoint_hash,
    )
    meta_store.append_checkpoint(
        checkpoint_id=identity,
        segment_hashes=segment_hashes,
        signature=signature,
        previous_checkpoint_hash=previous_checkpoint_hash,
        timestamp=timestamp,
    )
    return {
        "checkpoint_id": identity,
        "timestamp": timestamp,
        "segment_hashes": segment_hashes,
        "signature": signature,
        "previous_checkpoint_hash": previous_checkpoint_hash,
    }


@dataclass(frozen=True, slots=True)
class AnchorExport:
    checkpoint: dict[str, Any]
    public_key_hex: str
    exported_at: str
    media: str
    destination: str


def export_anchor_to_file(
    *,
    checkpoint: dict[str, Any],
    public_key_hex: str,
    destination: Path | str,
    media: str = "file",
) -> AnchorExport:
    if media not in {"file", "usb", "gpg"}:
        raise ValueError(f"unsupported anchor medium: {media!r}")
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    exported_at = format_time(utc_now())
    path.write_text(
        json.dumps(
            {
                "checkpoint": checkpoint,
                "public_key_hex": public_key_hex,
                "exported_at": exported_at,
                "media": media,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return AnchorExport(
        checkpoint,
        public_key_hex,
        exported_at,
        media,
        str(path),
    )


def load_anchor_from_file(path: Path | str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("offline anchor must contain a JSON object")
    return payload


__all__ = [
    "AnchorExport",
    "CHECKPOINT_SIGNING_HKDF_INFO",
    "CHECKPOINT_SIGNING_HKDF_SALT",
    "InclusionProof",
    "LEDGER_SEGMENT_ID",
    "build_inclusion_proof",
    "build_merkle_tree",
    "canonical_checkpoint_digest",
    "canonical_checkpoint_message",
    "derive_signing_seed",
    "export_anchor_to_file",
    "load_anchor_from_file",
    "merkle_root",
    "public_key_hex_for_seed",
    "sign_checkpoint",
    "verify_checkpoint_signature",
    "verify_checkpoint_signature_with_public_key",
    "verify_inclusion_proof",
    "write_signed_checkpoint",
]
