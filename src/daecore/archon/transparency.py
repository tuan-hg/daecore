"""Transparency-log mechanics — signed checkpoints + Merkle inclusion proofs.

Sharpens Principle 7b (tamper-evident) to *cryptographically-
provable* by binding each canonical-stream segment to a Merkle root and
signing the root set with a daemon-derived ed25519 key. Operators can
export checkpoints to offline media (USB / file / GPG) and verify any
record's inclusion via the proof-walker.

The module ships:

 - per-segment SHA256 + Merkle tree leaves;
 - signed checkpoint records (ed25519 over canonical message);
 - ``daecore verify-chain`` / ``verify-inclusion`` / ``verify-checkpoint``
 CLI verbs (wired in :mod:`daecore.cli.verify_commands`);
 - ``daecore anchor export --to usb|file|gpg`` for operator-controlled
 offline anchors.

Merkle leaf strategy: each leaf is ``sha256(row_hash)`` so the proof
walker can be ground in the same chain hash that
:mod:`daecore.archon.chain` writes. Internal nodes use the standard
``sha256(left || right)`` rule with an odd-leaf duplication on the
right boundary (per RFC 6962 § 2.1).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from daecore.archon.chain import ChainRow
from daecore.memory.schema import format_time, utc_now

CHECKPOINT_SIGNING_HKDF_SALT = b'checkpoint-signing-key'
CHECKPOINT_SIGNING_HKDF_INFO = b'daecore-checkpoint-ed25519-v1'


def derive_signing_seed(master_key: bytes) -> bytes:
    """Derive the ed25519 signing seed from the master key via HKDF.

    Returns 32 bytes suitable for
    :meth:`Ed25519PrivateKey.from_private_bytes`. Deterministic — same
    master always yields the same signing key, so checkpoint signatures
    survive daemon restart without persisting the key.
    """
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    if not isinstance(master_key, bytes | bytearray):
        raise TypeError('master_key must be bytes-like')
    if len(master_key) != 32:
        raise ValueError(f'master_key must be 32 bytes; got {len(master_key)}')
    hkdf = HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=CHECKPOINT_SIGNING_HKDF_SALT,
        info=CHECKPOINT_SIGNING_HKDF_INFO,
    )
    return hkdf.derive(bytes(master_key))


# ----------------------------------------------------------------------
# Merkle tree
# ----------------------------------------------------------------------


def _leaf_hash(row_hash: str) -> str:
    return hashlib.sha256(row_hash.encode('ascii')).hexdigest()


def _internal_hash(left: str, right: str) -> str:
    return hashlib.sha256((left + right).encode('ascii')).hexdigest()


def build_merkle_tree(row_hashes: list[str]) -> list[list[str]]:
    """Build the full Merkle tree from chain row_hashes.

    Returns layers bottom-up; ``layers[0]`` is the leaf layer,
    ``layers[-1]`` is the single-node root layer. For odd-sized layers
    the last node is duplicated (RFC 6962 § 2.1 convention).

    Empty input returns an empty list — caller treats that as "no root
    available for this segment".
    """
    if not row_hashes:
        return []
    layers: list[list[str]] = [[_leaf_hash(h) for h in row_hashes]]
    while len(layers[-1]) > 1:
        prev = layers[-1]
        nxt: list[str] = []
        for i in range(0, len(prev), 2):
            left = prev[i]
            right = prev[i + 1] if i + 1 < len(prev) else prev[i]
            nxt.append(_internal_hash(left, right))
        layers.append(nxt)
    return layers


def merkle_root(row_hashes: list[str]) -> str:
    """Return the Merkle root for the supplied row_hashes, or '' when empty."""
    tree = build_merkle_tree(row_hashes)
    if not tree:
        return ''
    return tree[-1][0]


@dataclass(frozen=True, slots=True)
class InclusionProof:
    """Merkle inclusion proof for one leaf.

    ``audit_path`` is a list of ``(sibling_hash, is_right)`` tuples
    walking from leaf to root. The verifier re-hashes the leaf with each
    sibling per the ``is_right`` flag (sibling on right means
    ``hash(self, sibling)``; otherwise ``hash(sibling, self)``).
    """

    leaf_index: int
    leaf_hash: str
    audit_path: list[tuple[str, bool]]
    expected_root: str


def build_inclusion_proof(row_hashes: list[str], leaf_index: int) -> InclusionProof:
    """Return a Merkle inclusion proof for ``row_hashes[leaf_index]``.

    Raises ``IndexError`` when ``leaf_index`` is out of range. Empty
    input → ``IndexError`` (no leaves to prove).
    """
    if not row_hashes:
        raise IndexError('cannot build inclusion proof against empty row set')
    if leaf_index < 0 or leaf_index >= len(row_hashes):
        raise IndexError(
            f'leaf_index {leaf_index} out of range for {len(row_hashes)} rows'
        )
    layers = build_merkle_tree(row_hashes)
    leaf_hash = layers[0][leaf_index]
    audit_path: list[tuple[str, bool]] = []
    idx = leaf_index
    for layer in layers[:-1]:
        # Determine sibling index.
        is_right_self = (idx % 2 == 1)
        sibling_idx = idx - 1 if is_right_self else idx + 1
        if sibling_idx >= len(layer):
            # Odd boundary — sibling duplicates self.
            sibling = layer[idx]
            is_sibling_right = True  # treat duplicated leaf as right sibling
        else:
            sibling = layer[sibling_idx]
            is_sibling_right = not is_right_self
        audit_path.append((sibling, is_sibling_right))
        idx //= 2
    return InclusionProof(
        leaf_index=leaf_index,
        leaf_hash=leaf_hash,
        audit_path=audit_path,
        expected_root=layers[-1][0],
    )


def verify_inclusion_proof(proof: InclusionProof) -> bool:
    """Verify ``proof`` recomputes the expected_root."""
    current = proof.leaf_hash
    for sibling, sibling_is_right in proof.audit_path:
        if sibling_is_right:
            current = _internal_hash(current, sibling)
        else:
            current = _internal_hash(sibling, current)
    return current == proof.expected_root


# ----------------------------------------------------------------------
# Checkpoint signing + verification
# ----------------------------------------------------------------------


def canonical_checkpoint_message(
    *,
    checkpoint_id: str,
    timestamp: str,
    segment_hashes: dict[str, str],
    previous_checkpoint_hash: str | None,
) -> bytes:
    """Return the canonical message that ed25519 signs/verifies.

    Deterministic JSON (sort_keys + tight separators) over the checkpoint
    fields. The signer signs exactly these bytes; the verifier
    reconstructs the same bytes from the persisted record and verifies
    the signature against them.
    """
    obj = {
        'checkpoint_id': checkpoint_id,
        'timestamp': timestamp,
        'segment_hashes': segment_hashes,
        'previous_checkpoint_hash': previous_checkpoint_hash,
    }
    return json.dumps(obj, sort_keys=True, separators=(',', ':')).encode('utf-8')


def sign_checkpoint(
    *,
    signing_seed: bytes,
    checkpoint_id: str,
    timestamp: str,
    segment_hashes: dict[str, str],
    previous_checkpoint_hash: str | None = None,
) -> str:
    """Sign a checkpoint message with the daemon's derived ed25519 key.

    Returns ``ed25519:<hex>`` — a self-identifying signature string.
    """
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    sk = Ed25519PrivateKey.from_private_bytes(bytes(signing_seed))
    message = canonical_checkpoint_message(
        checkpoint_id=checkpoint_id,
        timestamp=timestamp,
        segment_hashes=segment_hashes,
        previous_checkpoint_hash=previous_checkpoint_hash,
    )
    sig = sk.sign(message)
    return f'ed25519:{sig.hex()}'


def verify_checkpoint_signature(
    *,
    signing_seed: bytes,
    checkpoint: dict[str, Any],
) -> bool:
    """Verify a persisted checkpoint's signature against ``signing_seed``."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    sk = Ed25519PrivateKey.from_private_bytes(bytes(signing_seed))
    public_hex = public_key_hex_for_seed(signing_seed)
    # Delegate to the public-key variant; consolidating the verification
    # logic in one place keeps the seed-derived and offline-anchor paths
    # in lockstep when the signature protocol evolves. ``sk`` is built
    # so the call site stays back-compatible with the seed-only API.
    _ = sk
    return verify_checkpoint_signature_with_public_key(
        public_key_hex=public_hex, checkpoint=checkpoint,
    )


def verify_checkpoint_signature_with_public_key(
    *,
    public_key_hex: str,
    checkpoint: dict[str, Any],
) -> bool:
    """Verify a checkpoint signature using a supplied ed25519 public key.

    Distinct from :func:`verify_checkpoint_signature` because offline
    anchors carry an exported public key — the verifier MUST use that
    public key (not the live signing seed) to prove the anchor was
    signed by the master at the time of export. Using the live seed
    would silently accept a tampered anchor signed under a rotated key.
    """
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    sig_field = checkpoint.get('signature') or ''
    if not sig_field.startswith('ed25519:'):
        return False
    try:
        sig_bytes = bytes.fromhex(sig_field[len('ed25519:'):])
        key_bytes = bytes.fromhex(public_key_hex)
    except ValueError:
        return False
    try:
        vk = Ed25519PublicKey.from_public_bytes(key_bytes)
    except ValueError:
        return False
    message = canonical_checkpoint_message(
        checkpoint_id=checkpoint['checkpoint_id'],
        timestamp=checkpoint['timestamp'],
        segment_hashes=checkpoint['segment_hashes'],
        previous_checkpoint_hash=checkpoint.get('previous_checkpoint_hash'),
    )
    try:
        vk.verify(sig_bytes, message)
        return True
    except InvalidSignature:
        return False


def canonical_checkpoint_digest(checkpoint: dict[str, Any]) -> str:
    """Return the sha256 digest of the canonical-checkpoint message.

    Used to compare two checkpoint records (e.g., a live row vs. an
    offline anchor): equal digest = byte-identical canonical bodies =
    no tampering between export and validation.
    """
    msg = canonical_checkpoint_message(
        checkpoint_id=checkpoint['checkpoint_id'],
        timestamp=checkpoint['timestamp'],
        segment_hashes=checkpoint['segment_hashes'],
        previous_checkpoint_hash=checkpoint.get('previous_checkpoint_hash'),
    )
    return hashlib.sha256(msg).hexdigest()


# ----------------------------------------------------------------------
# High-level: write checkpoint over current chain state
# ----------------------------------------------------------------------


def write_checkpoint_over_streams(
    *,
    meta_store: Any,
    signing_seed: bytes,
    streams: dict[str, list[ChainRow]],
    checkpoint_id: str | None = None,
    previous_checkpoint_hash: str | None = None,
) -> dict[str, Any]:
    """Write Merkle roots for each stream + a signed checkpoint binding them.

    ``streams`` is a mapping of segment_id → ChainRow list. For each
    stream the Merkle root is computed and persisted into
    ``meta.enc.merkle_roots``; the segment_hashes map binds them under
    the checkpoint signature.

    Returns the persisted checkpoint payload (timestamp + signature + segment_hashes).
    """
    timestamp = format_time(utc_now())
    ck_id = checkpoint_id or f'ckpt-{uuid4()}'
    segment_hashes: dict[str, str] = {}
    for segment_id, rows in streams.items():
        row_hashes = [r.row_hash for r in rows if r.row_hash]
        root = merkle_root(row_hashes)
        if root:
            # Successive checkpoints over the same logical segment must
            # update — not duplicate — the merkle_roots row. Without
            # UPSERT the second checkpoint hits the UNIQUE(segment_id)
            # constraint and the call fails on a chain that's still
            # the same logical segment between anchor resets.
            _upsert_merkle_root(
                meta_store=meta_store,
                segment_id=segment_id,
                source_table=_infer_source_table(segment_id),
                project_id=_infer_project_id(segment_id),
                row_count=len(row_hashes),
                merkle_root=root,
                timestamp=timestamp,
            )
        segment_hashes[segment_id] = root
    signature = sign_checkpoint(
        signing_seed=signing_seed,
        checkpoint_id=ck_id,
        timestamp=timestamp,
        segment_hashes=segment_hashes,
        previous_checkpoint_hash=previous_checkpoint_hash,
    )
    meta_store.append_checkpoint(
        checkpoint_id=ck_id,
        segment_hashes=segment_hashes,
        signature=signature,
        previous_checkpoint_hash=previous_checkpoint_hash,
        timestamp=timestamp,
    )
    return {
        'checkpoint_id': ck_id,
        'timestamp': timestamp,
        'segment_hashes': segment_hashes,
        'signature': signature,
        'previous_checkpoint_hash': previous_checkpoint_hash,
    }


def _upsert_merkle_root(
    *,
    meta_store: Any,
    segment_id: str,
    source_table: str,
    project_id: str | None,
    row_count: int,
    merkle_root: str,
    timestamp: str,
) -> None:
    """Upsert a merkle_roots row, preserving segment_id stability.

    The merkle_roots table has UNIQUE(segment_id); successive checkpoints
    over the same logical segment (between two chain anchor resets)
    write the same segment_id with progressively-growing row counts.
    Plain INSERT fails the second time; INSERT OR REPLACE keeps the
    latest root as the authoritative anchor for that segment.
    """
    existing = meta_store.read_merkle_root(segment_id)
    if existing is None:
        meta_store.append_merkle_root(
            segment_id=segment_id,
            source_table=source_table,
            project_id=project_id,
            row_count=row_count,
            merkle_root=merkle_root,
            timestamp=timestamp,
        )
        return
    # Replace via the connection directly — MetaStore.append uses
    # plain INSERT which would fail on UNIQUE. Treating REPLACE as the
    # explicit path keeps the writer surface honest about overwriting
    # the prior root.
    conn = meta_store._connection()
    try:
        conn.execute(
            'UPDATE merkle_roots SET '
            'source_table = ?, project_id = ?, row_count = ?, '
            'timestamp = ?, merkle_root = ? '
            'WHERE segment_id = ?',
            (source_table, project_id, int(row_count),
             timestamp, merkle_root, segment_id),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def _infer_source_table(segment_id: str) -> str:
    if segment_id.startswith('archon_global'):
        return 'archon_global'
    if segment_id.startswith('archon_per_project'):
        return 'archon_per_project'
    return 'unknown'


def _infer_project_id(segment_id: str) -> str | None:
    if segment_id.startswith('archon_per_project:'):
        rest = segment_id[len('archon_per_project:'):]
        return rest.split('.', 1)[0] or None
    return None


# ----------------------------------------------------------------------
# Anchor export — operator-controlled offline anchor
# ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AnchorExport:
    """One offline-anchor export bundle."""

    checkpoint: dict[str, Any]
    public_key_hex: str
    exported_at: str
    media: str  # 'file' | 'usb' | 'gpg'
    destination: str


def export_anchor_to_file(
    *,
    checkpoint: dict[str, Any],
    public_key_hex: str,
    destination: Path | str,
    media: str = 'file',
) -> AnchorExport:
    """Write the anchor bundle to ``destination`` as JSON.

    Operator retains the file on physical media or hardware token; on
    detected breach, ``daecore verify-checkpoint --against <file>`` can
    walk the persisted chain against this offline anchor to prove the
    breach happened AFTER the last anchored checkpoint.
    """
    if media not in {'file', 'usb', 'gpg'}:
        raise ValueError(
            f"export media must be one of file|usb|gpg; got {media!r}"
        )
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    exported_at = format_time(utc_now())
    bundle = {
        'checkpoint': checkpoint,
        'public_key_hex': public_key_hex,
        'exported_at': exported_at,
        'media': media,
    }
    dest.write_text(
        json.dumps(bundle, indent=2, sort_keys=True),
        encoding='utf-8',
    )
    return AnchorExport(
        checkpoint=checkpoint,
        public_key_hex=public_key_hex,
        exported_at=exported_at,
        media=media,
        destination=str(dest),
    )


def load_anchor_from_file(path: Path | str) -> dict[str, Any]:
    """Read an offline anchor bundle previously written via ``export_anchor_to_file``."""
    return json.loads(Path(path).read_text(encoding='utf-8'))


def public_key_hex_for_seed(signing_seed: bytes) -> str:
    """Return the ed25519 public key (hex) derived from the signing seed."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    sk = Ed25519PrivateKey.from_private_bytes(bytes(signing_seed))
    raw = sk.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return raw.hex()


__all__ = [
    'AnchorExport',
    'CHECKPOINT_SIGNING_HKDF_INFO',
    'CHECKPOINT_SIGNING_HKDF_SALT',
    'InclusionProof',
    'build_inclusion_proof',
    'build_merkle_tree',
    'canonical_checkpoint_digest',
    'canonical_checkpoint_message',
    'derive_signing_seed',
    'export_anchor_to_file',
    'load_anchor_from_file',
    'merkle_root',
    'public_key_hex_for_seed',
    'sign_checkpoint',
    'verify_checkpoint_signature',
    'verify_checkpoint_signature_with_public_key',
    'verify_inclusion_proof',
    'write_checkpoint_over_streams',
]
