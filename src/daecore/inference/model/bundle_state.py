"""Whether a managed bundle on disk is ready, from its sentinel, its files' identities and exact hashes."""
from __future__ import annotations

import contextlib
import json
import threading
from dataclasses import dataclass

from daecore._atomic_file import atomic_write_bytes
from daecore.inference.model._file_identity import file_stamp
from daecore.inference.model.assets import (
    BUNDLE_SENTINEL,
    ManagedBundle,
    artifact_path,
    missing_and_corrupt,
    read_only_model_opens,
    verify_artifacts,
)
from daecore.inference.model.stage_lock import model_stage_in_progress


def write_bundle_sentinel(bundle: ManagedBundle) -> None:
    """Publish the sentinel atomically — a torn sentinel would make a fully
    verified bundle read as incomplete with zero broken files to name."""
    payload = json.dumps(
        bundle.sentinel_payload(),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    if not atomic_write_bytes(bundle.dir() / BUNDLE_SENTINEL, payload):
        raise RuntimeError(
            f"could not publish the bundle sentinel for {bundle.bundle}: "
            f"{bundle.dir() / BUNDLE_SENTINEL}"
        )


def sentinel_is_current(bundle: ManagedBundle) -> bool:
    """Whether the bundle's sentinel names exactly this release's files. It is written last, so nothing without
    one is complete."""
    try:
        recorded = json.loads((bundle.dir() / BUNDLE_SENTINEL).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return recorded == bundle.sentinel_payload()


# Verified caches, both keyed on the stable file-identity stamp (dev/ino/size/
# mtime_ns per file plus the manifest identity). The in-process memo
# spares a long-lived process from re-streaming digests every probe; the
# persisted stamp beside the sentinel spares a FRESH process the same ~600 MB
# stream when nothing about the files changed since a full hash last passed.
# Both are caches keyed on identity, never verification claims: any metadata
# drift forces the full re-hash, and surfaces that must re-prove bytes (the
# status authority, the staging engine's ready checks) hash for themselves.
_VERIFIED_MEMO: dict[str, tuple[object, ...]] = {}
_VERIFIED_MEMO_LOCK = threading.Lock()
_VERIFIED_MEMO_CAP = 16
_VERIFIED_STAMP = ".daecore-verified.json"


def bundle_stamp(bundle: ManagedBundle) -> tuple[object, ...] | None:
    """The identity of every file of the bundle, or None when one is missing."""
    root = bundle.dir()
    rows: list[tuple[object, ...]] = [("manifest", bundle.manifest_sha256)]
    try:
        for name in (BUNDLE_SENTINEL, *(item.local_path for item in bundle.artifacts)):
            stamp = file_stamp(artifact_path(root, name))
            if stamp is None:
                return None
            rows.append((name, *stamp))
    except OSError:
        return None
    return tuple(rows)


def _memo_verified(bundle: ManagedBundle, stamp: tuple[object, ...] | None) -> None:
    """Record a bundle as verified under ``stamp``.

    Callers MUST pass the exact stamp they revalidated after hashing — taking
    a fresh stamp here would memoize whatever bytes landed between the
    revalidation and this call, so a file replaced in that window would be
    remembered as verified without ever being hashed. ``None`` (no coherent
    identity could be read) records nothing."""
    if stamp is None:
        return
    with _VERIFIED_MEMO_LOCK:
        if len(_VERIFIED_MEMO) >= _VERIFIED_MEMO_CAP:
            _VERIFIED_MEMO.clear()
        _VERIFIED_MEMO[str(bundle.dir())] = stamp


def _stamp_payload(stamp: tuple[object, ...]) -> bytes:
    return json.dumps(
        {
            "schema": "daecore.model-bundle-verified.v2",
            "stamp": [list(row) for row in stamp],
        },
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")


def _persist_verified_stamp(bundle: ManagedBundle, stamp: tuple[object, ...]) -> None:
    """Best-effort: losing the write only costs the next process one re-hash."""
    if read_only_model_opens():
        return
    with contextlib.suppress(OSError):
        atomic_write_bytes(bundle.dir() / _VERIFIED_STAMP, _stamp_payload(stamp))


def _persisted_stamp_matches(bundle: ManagedBundle, stamp: tuple[object, ...] | None) -> bool:
    if stamp is None:
        return False
    try:
        recorded = (bundle.dir() / _VERIFIED_STAMP).read_bytes()
    except OSError:
        return False
    return recorded == _stamp_payload(stamp)


def _memo_hit(bundle: ManagedBundle, stamp: tuple[object, ...] | None) -> bool:
    """True when THIS process hashed the bundle under exactly ``stamp``."""
    if stamp is None:
        return False
    with _VERIFIED_MEMO_LOCK:
        return _VERIFIED_MEMO.get(str(bundle.dir())) == stamp


def _verify_bundle_now(
    bundle: ManagedBundle, stamp: tuple[object, ...] | None
) -> bool:
    """Full exact verification; a pass records ``stamp`` in both caches."""
    if not sentinel_is_current(bundle) or not verify_artifacts(bundle.dir(), bundle.artifacts):
        return False
    if stamp is None or bundle_stamp(bundle) != stamp:
        # The files changed (or never had a coherent identity) while hashing:
        # nothing cacheable was proven, and readiness cannot be claimed for
        # bytes that are not the ones just verified.
        return False
    record_verified(bundle, stamp)
    return True


def record_verified(bundle: ManagedBundle, stamp: tuple[object, ...]) -> None:
    """Remember in both caches that the bundle's bytes were proved while it had ``stamp``."""
    _memo_verified(bundle, stamp)
    _persist_verified_stamp(bundle, stamp)


def hash_verified(bundle: ManagedBundle) -> bool:
    """Exact evidence only: a hash THIS process streamed (memoized) or a fresh
    one. Never consults the persisted stamp — the engine's under-lock double
    check uses this to decide what to fetch after the stamp-aware fast path
    declined, so it must re-prove the bytes rather than trust a prior
    process's record."""
    if not sentinel_is_current(bundle):
        return False
    stamp = bundle_stamp(bundle)
    return _memo_hit(bundle, stamp) or _verify_bundle_now(bundle, stamp)


def bundle_quick_state(bundle: ManagedBundle) -> str:
    """Stat-bounded bundle classification that NEVER hashes an artifact.

    The probe for surfaces that must stay quick (the one-shot status
    summary). The publication sentinel dominates: it is written only after a
    stage fully verified its bytes, and staging builds beside the published
    bundle, so a current sentinel means servable bytes are published no
    matter what else is in flight. ``ready`` when the sentinel is current and
    a prior full hash's persisted stamp (or this process's memo) still
    vouches for the exact file identities; ``unverified`` when the sentinel
    is current but no cheap evidence re-vouches for today's bytes — for
    example a read-only model home whose stamp can never be written, or a
    bundle published by a runtime predating the stamp. ``unverified`` is not
    "broken": the bundle was verified at publication, and the deeper owners
    (Doctor's model checks, preparation, the load paths) establish the exact
    byte evidence. Without a current sentinel nothing servable was ever
    published here: ``staging`` while a stage is in progress, ``missing``
    otherwise.
    """
    if not sentinel_is_current(bundle):
        return "staging" if model_stage_in_progress(bundle.dir()) else "missing"
    stamp = bundle_stamp(bundle)
    return "ready" if _memo_hit(bundle, stamp) or _persisted_stamp_matches(bundle, stamp) else "unverified"


def bundle_ready(bundle: ManagedBundle) -> bool:
    """True when the bundle's sentinel and every registered byte verify.

    The serving-path readiness gate: short-lived processes resolve models
    through this on every invocation, so an unchanged bundle answers from the
    persisted file-identity stamp (written after a prior full hash) instead
    of re-streaming hundreds of megabytes per process. Any metadata drift —
    size, mtime, inode — forces the full re-hash; only a rewrite that leaves
    every stat field intact slips past (bit rot, or a deliberately
    timestamp-preserving replacement inside a home that is trusted ground
    anyway), and the functional probes and load paths own that residue. The
    stamp-trusted answer is never
    promoted into the in-process memo: the memo is exact evidence for the
    status authority and the staging engine, which must not inherit another
    process's record.
    """
    stamp = bundle_stamp(bundle)
    return (_memo_hit(bundle, stamp) or _persisted_stamp_matches(bundle, stamp)
            or _verify_bundle_now(bundle, stamp))


@dataclass(frozen=True, slots=True)
class BundleStatus:
    """Read-only evidence about one managed bundle's on-disk state."""

    # `unstable` means the files changed while exact verification was reading
    # them. It is deliberately distinct from `corrupt`: no stable wrong-byte
    # claim was established.
    state: str  # verified | staging | unstable | incomplete | corrupt | missing
    missing: tuple[str, ...]
    corrupt: tuple[str, ...]

    @property
    def verified(self) -> bool:
        return self.state == "verified"


def managed_bundle_status(
    bundle: ManagedBundle, *, trust_persisted_stamp: bool = False,
) -> BundleStatus:
    """Exact offline status; downloads nothing.

    The first probe per process hashes every present artifact; later probes
    reuse the in-process verified memo behind the exact file-identity stamp —
    the same evidence discipline as :func:`bundle_ready`, so a monitoring
    caller does not re-stream gigabytes on every cycle. Any file change
    invalidates the stamp and forces a full re-hash.

    ``trust_persisted_stamp`` accepts a prior process's persisted
    verification stamp exactly the way the serving gate (:func:`bundle_ready`)
    does — the preparation PLAN reads through this so disclosing owed
    transfers on a healthy install does not re-stream every bundle before a
    single byte moves. Like the serving gate, a stamp-trusted answer is
    never promoted into the in-process memo; the default keeps Doctor's
    evidence path hash-exact."""
    root = bundle.dir()
    before = bundle_stamp(bundle)
    if _memo_hit(bundle, before) or (trust_persisted_stamp and _persisted_stamp_matches(bundle, before)):
        return BundleStatus("verified", (), ())
    missing, corrupt = missing_and_corrupt(root, bundle.artifacts)
    whole = not missing and not corrupt and sentinel_is_current(bundle)
    if whole and before is not None and bundle_stamp(bundle) == before:
        _memo_verified(bundle, before)
        return BundleStatus("verified", (), ())
    if model_stage_in_progress(root):
        return BundleStatus("staging", missing, corrupt)
    if whole:
        return BundleStatus("unstable", (), ())
    if corrupt:
        return BundleStatus("corrupt", missing, corrupt)
    if len(missing) == len(bundle.artifacts):
        return BundleStatus("missing", missing, corrupt)
    return BundleStatus("incomplete", missing, corrupt)


__all__ = [
    "BundleStatus",
    "bundle_quick_state",
    "bundle_ready",
    "bundle_stamp",
    "hash_verified",
    "managed_bundle_status",
    "record_verified",
    "sentinel_is_current",
    "write_bundle_sentinel",
]
