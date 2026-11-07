"""Prove which package bytes a runtime holds."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from installation_verifier import (
    equivalence,
    runner,
)


def _payload_identity(members: dict[str, str]) -> str:
    encoded = json.dumps(
        members, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def installed_payload_identity(python: Path | None) -> str | None:
    """Digest the active runtime bytes for a truthful no-op comparison."""
    if python is None:
        return None
    try:
        members = equivalence.installed_payload(
            equivalence.site_packages_of(Path(python)),
        )
    except (FileNotFoundError, OSError):
        return None
    return _payload_identity(members)


def manifest_payload_identity(manifest: Path) -> str | None:
    try:
        return _payload_identity(equivalence.manifest_payload(manifest, "wheel"))
    except (KeyError, OSError, ValueError):
        return None


def runtime_fingerprint_readback(
    drive: runner.Runner,
    python: Path,
) -> tuple[runner.Outcome, str | None]:
    outcome = drive.probe_python(
        "from daecore.daemon.identity import runtime_fingerprint; "
        "print(runtime_fingerprint())",
        python=python,
    )
    value = outcome.stdout.strip()
    fingerprint = (
        value
        if outcome.ok and re.fullmatch(r"[0-9a-f]{32}", value)
        else None
    )
    return outcome, fingerprint
