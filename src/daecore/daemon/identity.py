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
    digest = hashlib.sha256()
    digest.update(str(package_root).encode("utf-8", errors="surrogateescape"))
    digest.update(b"\0")

    try:
        dist = metadata.distribution("daecore")
        version = dist.version
    except metadata.PackageNotFoundError:
        dist = None
        version = getattr(daecore, "__version__", "0.0.0")

    digest.update(version.encode("utf-8", errors="surrogateescape"))
    digest.update(b"\0")

    record = dist.read_text("RECORD") if dist is not None else None
    if record:
        digest.update(record.encode("utf-8", errors="surrogateescape"))
    else:
        digest.update(_source_tree_snapshot(package_root).encode("utf-8", errors="surrogateescape"))
    return digest.hexdigest()[:32]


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


__all__ = ["runtime_fingerprint", "RELAY_PROTOCOL_VERSION"]
