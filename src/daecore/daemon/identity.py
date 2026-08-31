"""Runtime identity helpers for daemon replacement decisions."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from importlib import metadata
from pathlib import Path

# Wire-protocol version of the relay <-> daemon contract (the stdio<->HTTP MCP
# proxy framing + the /health and /admin shapes the relay depends on). BUMP
# THIS ONLY when that contract changes in a way an older relay cannot proxy —
# NOT on ordinary daecore releases. It is intentionally decoupled from the
# package version/fingerprint: the relay is a transport-only proxy (tools live
# in the daemon), so a relay may safely adopt a DIFFERENT install of the same
# protocol across an in-place update without the host re-spawning it. A bump
# means an old relay must be replaced (the host reconnects via /mcp); leaving
# it unbumped lets post-update daemon adoption be transparent.
RELAY_PROTOCOL_VERSION = 1
REPLACEMENT_REQUEST_SCHEMA = 1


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
    evidence = _installed_distribution_evidence(runtime_root)
    if evidence is not None:
        package_root, version, record = evidence
        return _fingerprint(package_root, version, record)
    # A committed activation receipt can recover identity when wheel metadata
    # is unreadable but the installed package tree remains intact. The
    # target-path equality is load-bearing: a receipt for another runtime is
    # not evidence about this one.
    package_root = _installed_package_root(runtime_root)
    if package_root is None:
        return None
    try:
        from daecore.daemon.update import read_update_state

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
    evidence = _installed_distribution_evidence(runtime_root)
    return evidence[1] if evidence is not None else None


def installed_distribution_is_valid(runtime_root: Path) -> bool:
    """Whether one complete installed Daecore distribution owns this runtime."""
    evidence = _installed_distribution_evidence(runtime_root)
    return evidence is not None and bool(evidence[2].strip())


def _installed_distribution_evidence(
    runtime_root: Path,
) -> tuple[Path, str, str] | None:
    package_root = _installed_package_root(runtime_root)
    if package_root is None:
        return None
    site = package_root.parent
    dist_dirs = sorted(path for path in site.glob("daecore-*.dist-info") if path.is_dir())
    if len(dist_dirs) != 1:
        return None
    dist_dir = dist_dirs[0]
    try:
        metadata_text = (dist_dir / "METADATA").read_text(encoding="utf-8")
        record = (dist_dir / "RECORD").read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None
    version = next(
        (
            line.partition(":")[2].strip()
            for line in metadata_text.splitlines()
            if line.lower().startswith("version:")
        ),
        "",
    )
    if not version:
        return None
    return package_root, version, record


def _installed_package_root(runtime_root: Path) -> Path | None:
    """Resolve the one installed Daecore package tree without trusting metadata."""
    try:
        root = Path(runtime_root).expanduser().resolve()
    except OSError:
        return None
    candidates = [root / "Lib" / "site-packages"]
    for base in ("lib", "lib64"):
        candidates.extend(sorted((root / base).glob("python*/site-packages")))
    sites = [site for site in candidates if (site / "daecore" / "__init__.py").is_file()]
    if len(sites) != 1:
        return None
    try:
        return (sites[0] / "daecore").resolve()
    except OSError:
        return None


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
