"""Prove which package bytes a runtime holds and that a baseline reproduces them."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from installation_verifier import (
    equivalence,
    runner,
)
from installation_verifier.receipt import (
    STATUS_FAILED,
    STATUS_PASSED,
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


# Installed files compared between the rebuilt baseline and the operator's
# runtime: the package, its compiled core, and the launcher stub every
# console script routes through. Text is compared with line endings
# normalized, since a checkout's endings reach the built wheel; anything
# else, the compiled core included, byte for byte.
_COMPARED_PACKAGES = ('daecore', 'daecore_core')


_COMPARED_MODULES = ('_daecore_entry.py',)


def _is_text(data: bytes) -> bool:
    if b'\0' in data:
        return False
    try:
        data.decode('utf-8')
    except UnicodeDecodeError:
        return False
    return True


def _site_packages(runtime_root: Path) -> Path | None:
    sites = [runtime_root / 'Lib' / 'site-packages']
    sites.extend(sorted(runtime_root.glob('lib/python*/site-packages')))
    return next((site for site in sites if site.is_dir()), None)


def installed_package_digests(runtime_root: Path) -> dict[str, str]:
    """``{site-relative path: digest}`` for the package, compiled core, and launcher stub."""
    site = _site_packages(runtime_root)
    if site is None:
        return {}
    paths = [site / module for module in _COMPARED_MODULES]
    for package in _COMPARED_PACKAGES:
        paths.extend(sorted((site / package).rglob('*')))
    digests = {}
    for path in paths:
        if not path.is_file() or '__pycache__' in path.parts or path.suffix == '.pyc':
            continue
        data = path.read_bytes()
        if _is_text(data):
            data = data.replace(b'\r\n', b'\n')
        digests[path.relative_to(site).as_posix()] = hashlib.sha256(data).hexdigest()
    return digests


def record_baseline_matches_installed_runtime(drive, installed_runtime: Path) -> bool:
    """The rebuilt baseline must reproduce the operator's installed runtime.

    Read only: the installed runtime is compared file by file, never started.
    Its compiled core must be the same bytes, which is what ties the rebuilt
    wheel to the core the operator's runtime actually loads.
    """
    name = 'baseline_matches_installed_runtime'
    baseline = installed_package_digests(drive.box.venv_python.parent.parent)
    installed = installed_package_digests(Path(installed_runtime))
    only_baseline = sorted(baseline.keys() - installed.keys())
    only_installed = sorted(installed.keys() - baseline.keys())
    differing = sorted(key for key in baseline.keys() & installed.keys() if baseline[key] != installed[key])
    core = [key for key in baseline if key.startswith('daecore_core/')]
    matches = bool(
        baseline and core and not only_baseline and not only_installed and not differing
    )
    drive.record(
        name, status=STATUS_PASSED if matches else STATUS_FAILED,
        detail=(
            'the rebuilt baseline and the installed runtime hold the same files and compiled core'
            if matches else 'the rebuilt baseline differs from the installed runtime'
        ),
        data={
            'installed_runtime': Path(installed_runtime).name,
            'files': len(baseline),
            'compiled_core_files': len(core),
            'only_in_baseline': only_baseline[:50],
            'only_in_installed_runtime': only_installed[:50],
            'differing': differing[:50],
        },
    )
    return matches
