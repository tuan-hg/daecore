"""Runtime identity helpers for daemon replacement decisions."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from importlib import metadata
from pathlib import Path

from daecore.relay import (
    RELAY_PROTOCOL_VERSION,
    installed_distribution_evidence,
    installed_package_root,
)

REPLACEMENT_REQUEST_SCHEMA = 1


def installed_payload_sha256(runtime_root: Path) -> str:
    """Bind a continuation to installed package bytes, not only its RECORD."""
    package = installed_package_root(runtime_root)
    if package is None or not package.is_dir():
        raise RuntimeError('candidate has no installed Daecore package')
    digest = hashlib.sha256()
    for path in sorted(package.rglob('*')):
        if '__pycache__' in path.parts or path.suffix == '.pyc':
            continue
        if path.is_symlink():
            raise RuntimeError('candidate package contains a symbolic link')
        if path.is_file():
            name = path.relative_to(package).as_posix().encode('utf-8')
            digest.update(len(name).to_bytes(8, 'big') + name)
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _fingerprint(
    package_root: Path,
    version: str,
    package_evidence: str,
) -> str:
    digest = hashlib.sha256()
    digest.update(str(package_root).encode("utf-8", errors="surrogateescape"))
    digest.update(b"\0")
    digest.update(version.encode("utf-8", errors="surrogateescape"))
    digest.update(b"\0")
    digest.update(package_evidence.encode("utf-8", errors="surrogateescape"))
    return digest.hexdigest()[:32]


@lru_cache(maxsize=1)
def runtime_fingerprint() -> str:
    """Return a stable fingerprint for the Daecore package currently imported.

    The daemon replacement path must detect same-version reinstalls. Version
    alone cannot do that during local dogfooding because patched builds still
    report ``0.1.0``. For non-editable installs, wheel ``RECORD`` contains
    hashes for installed files, so it changes when the package contents change
    but remains unaffected by unrelated source-checkout edits.
    """
    import daecore

    package_root = Path(daecore.__file__).resolve().parent
    try:
        dist = metadata.distribution("daecore")
        version = dist.version
    except metadata.PackageNotFoundError:
        dist = None
        version = getattr(daecore, "__version__", "0.0.0")

    record = dist.read_text("RECORD") if dist is not None else None
    evidence = record if record else _source_tree_snapshot(package_root)
    return _fingerprint(package_root, version, evidence)


def runtime_fingerprint_for_install(runtime_root: Path) -> str | None:
    """Read the fingerprint a side-by-side runtime will report.

    The stable launcher may itself be imported from a source checkout or an
    older seed environment while ``runtime/current`` names the daemon it will
    actually spawn. Reading the target's immutable wheel metadata avoids both
    importing that runtime into this process and confusing launcher identity
    with daemon identity.
    """
    evidence = installed_distribution_evidence(runtime_root)
    if evidence is not None:
        package_root, version, record = evidence
        return _fingerprint(package_root, version, record)
    # A committed activation receipt can recover identity when wheel metadata
    # is unreadable but the installed package tree remains intact. The
    # target-path equality is load-bearing: a receipt for another runtime is
    # not evidence about this one.
    package_root = installed_package_root(runtime_root)
    if package_root is None:
        return None
    try:
        from daecore.daemon.update_state import read_update_state

        receipt = read_update_state()
        receipt_target = (
            Path(receipt.runtime_target).resolve()
            if receipt is not None
            else None
        )
        target = Path(runtime_root).resolve()
    except (OSError, ValueError):
        return None
    if receipt is None or receipt_target != target:
        return None
    return _fingerprint(
        package_root,
        receipt.installed_version,
        _source_tree_snapshot(package_root),
    )


def runtime_version_for_install(runtime_root: Path) -> str | None:
    """Read a side-by-side runtime's current distribution version.

    This value revalidates a staged candidate immediately before activation.
    Caching it would compare the candidate with the first observation and hide
    metadata changed during staging.
    """
    evidence = installed_distribution_evidence(runtime_root)
    return evidence[1] if evidence is not None else None


def installed_distribution_is_valid(runtime_root: Path) -> bool:
    """Whether one complete installed Daecore distribution owns this runtime."""
    evidence = installed_distribution_evidence(runtime_root)
    return evidence is not None and bool(evidence[2].strip())


def _source_tree_snapshot(package_root: Path) -> str:
    """Fallback identity for source-tree or incomplete metadata imports."""
    rows: list[str] = []
    for path in sorted(package_root.rglob("*")):
        if not path.is_file() or path.suffix == ".pyc" or "__pycache__" in path.parts:
            continue
        try:
            stat = path.stat()
            rel = path.relative_to(package_root).as_posix()
        except OSError:
            continue
        rows.append(f"{rel}:{stat.st_size}:{stat.st_mtime_ns}")
    return "\n".join(rows)


__all__ = [
    "installed_distribution_is_valid",
    "runtime_fingerprint",
    "runtime_fingerprint_for_install",
    "runtime_version_for_install",
    "RELAY_PROTOCOL_VERSION",
    "REPLACEMENT_REQUEST_SCHEMA",
]
