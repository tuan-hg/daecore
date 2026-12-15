"""Source, wheel, source-archive, and installed payload must be one payload.

``scripts/build_release.py`` already proves the wheel and the source archive
carry identical normalized runtime members and binds both to a custody
manifest. It cannot prove the third and fourth links in the chain: that those
bytes came from the checkout under test, and that installing them puts the same
bytes on disk. A wheel built from a stale tree, or an installer that rewrites,
drops, or shadows a module, both pass the builder and fail here.

The comparison is exact rather than "the same filenames mostly exist". Every
runtime member is compared by path and SHA-256 of its content, in the wheel's
coordinates, because the source archive keeps the repository's ``src/`` layout
while the wheel lays the payload out at its root.

Three categories are excluded, all deliberately:

* ``__pycache__`` and ``*.pyc`` — created by running the interpreter, not
  shipped by the wheel, and their absence from the wheel is already enforced by
  the builder;
* ``*.dist-info/`` — installation metadata that the installer writes, which is
  not runtime payload and legitimately differs from the archive member;
* paths of the runtime package that ``pyproject.toml`` excludes from the build
  (an evaluation package nothing installed imports, say) — a checkout carries
  them and no artifact does.

Anything else that differs is a finding, not a tolerance.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tarfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

RUNTIME_PACKAGE = 'daecore'
RUNTIME_ENTRY = '_daecore_entry.py'
_EXCLUDED_PARTS = ('__pycache__',)
_EXCLUDED_SUFFIXES = ('.pyc', '.pyo')


@dataclass(frozen=True)
class Comparison:
    """One payload-set difference, in the wheel's coordinates."""

    left: str
    right: str
    missing_from_right: tuple[str, ...]
    unexpected_in_right: tuple[str, ...]
    digest_mismatches: tuple[str, ...]

    @property
    def identical(self) -> bool:
        return not (
            self.missing_from_right
            or self.unexpected_in_right
            or self.digest_mismatches
        )

    def as_dict(self) -> dict[str, object]:
        return {
            'left': self.left,
            'right': self.right,
            'identical': self.identical,
            'missing_from_right': list(self.missing_from_right),
            'unexpected_in_right': list(self.unexpected_in_right),
            'digest_mismatches': list(self.digest_mismatches),
        }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def _excluded_from_build(repo_root: Path) -> tuple[str, ...]:
    """The runtime package's build excludes, in the wheel's coordinates.

    Only plain anchored paths under ``/src/<package>/`` are understood; a glob
    there is refused rather than applied in part.
    """
    pyproject = repo_root / 'pyproject.toml'
    if not pyproject.is_file():
        return ()
    config = tomllib.loads(pyproject.read_text(encoding='utf-8'))
    anchor = f'/src/{RUNTIME_PACKAGE}/'
    excluded = []
    for pattern in config.get('tool', {}).get('hatch', {}).get('build', {}).get('exclude', ()):
        if not pattern.startswith(anchor):
            continue
        if any(char in pattern for char in '*?['):
            raise ValueError(f'unsupported runtime-package exclusion pattern: {pattern}')
        excluded.append(pattern.removeprefix('/src/'))
    return tuple(excluded)


def _eligible(path: Path) -> bool:
    if any(part in _EXCLUDED_PARTS for part in path.parts):
        return False
    if path.suffix in _EXCLUDED_SUFFIXES:
        return False
    return '.dist-info' not in str(path)


def source_payload(repo_root: Path) -> dict[str, str]:
    """Digest the checkout's runtime payload in the wheel's coordinates."""
    members: dict[str, str] = {}
    package = repo_root / 'src' / RUNTIME_PACKAGE
    excluded = _excluded_from_build(repo_root)
    for path in sorted(package.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(repo_root / 'src')
        name = relative.as_posix()
        # A trailing slash names a directory alone, so it never equals a file's name.
        if not _eligible(relative) or any(
            name == item or name.startswith(f"{item.rstrip('/')}/") for item in excluded
        ):
            continue
        members[relative.as_posix()] = _sha256(path)
    entry = repo_root / 'src' / RUNTIME_ENTRY
    if entry.is_file():
        members[RUNTIME_ENTRY] = _sha256(entry)
    return members


def installed_payload(site_packages: Path) -> dict[str, str]:
    """Digest what the installer actually laid down."""
    members: dict[str, str] = {}
    package = site_packages / RUNTIME_PACKAGE
    for path in sorted(package.rglob('*')):
        if not path.is_file():
            continue
        relative = path.relative_to(site_packages)
        if not _eligible(relative):
            continue
        members[relative.as_posix()] = _sha256(path)
    entry = site_packages / RUNTIME_ENTRY
    if entry.is_file():
        members[RUNTIME_ENTRY] = _sha256(entry)
    return members


def freeze_candidate_source(source_root: Path, manifest_path: Path, destination: Path) -> Path:
    """Build from the sealed source archive after proving checkout equivalence.

    The checkout may keep changing while a sandbox runs. Normal update and its
    repeat must see the same source bytes, including the artifact's build
    configuration, so the verifier uses a fresh sandbox-owned extraction.
    """
    expected = manifest_payload(manifest_path, 'sdist')
    if source_payload(source_root) != expected:
        raise ValueError('candidate source runtime payload differs from its custody manifest')
    return freeze_source_archive(manifest_path, destination)


def freeze_source_archive(manifest_path: Path, destination: Path) -> Path:
    """Extract one verified artifact source for an installed-runtime update."""
    expected = manifest_payload(manifest_path, 'sdist')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    entry = manifest['artifacts']['sdist']
    archive = manifest_path.parent / 'packages' / entry['filename']
    if archive.name != entry['filename'] or _sha256(archive) != entry['sha256']:
        raise ValueError('source archive failed its custody verification')
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive, 'r:gz') as stream:
        members = stream.getmembers()
        roots = {Path(member.name).parts[0] for member in members}
        if len(roots) != 1 or any(member.issym() or member.islnk() for member in members):
            raise ValueError('source archive has an invalid root or link')
        stream.extractall(destination, filter='data')
    extracted = destination / roots.pop()
    if not (extracted / 'pyproject.toml').is_file() or source_payload(extracted) != expected:
        raise ValueError('frozen source does not match its custody manifest')
    return extracted


# The source archive keeps the repository's `src/` layout while the wheel lays
# the payload out at its root, so both are normalized into wheel coordinates
# before comparison -- the same normalization the builder applies to prove the
# two archives carry one payload.
_SDIST_PACKAGE_PREFIX = 'src/daecore/'
_SDIST_ENTRY = 'src/_daecore_entry.py'


def _normalize_member(path: str) -> str | None:
    """Map one archive member to wheel coordinates, or drop it.

    Returns ``None`` for anything that is not runtime payload: distribution
    metadata, and the documentation, licence and build files the source archive
    carries. Those are packaging surface, and the builder already enumerates
    exactly which of them may differ between the two archives.
    """
    if '.dist-info/' in path:
        return None
    if path.startswith(_SDIST_PACKAGE_PREFIX):
        return RUNTIME_PACKAGE + '/' + path[len(_SDIST_PACKAGE_PREFIX):]
    if path == _SDIST_ENTRY:
        return RUNTIME_ENTRY
    if path.startswith(RUNTIME_PACKAGE + '/') or path == RUNTIME_ENTRY:
        return path
    return None


def local_artifacts(manifest: dict) -> dict:
    """Use the platform wheel from a verified release, or the original predecessor wheel."""
    artifacts = manifest['artifacts']
    if manifest.get('manifest_version') == 2:
        return {'wheel': artifacts[sys.platform], 'sdist': artifacts['sdist']}
    return artifacts


def common_payload(manifest_path: Path, wheel: dict[str, str]) -> dict[str, str]:
    """Only two files are platform outputs. The full wheel still has to match the installation."""
    if json.loads(manifest_path.read_text(encoding='utf-8')).get('manifest_version') != 2:
        return wheel
    import relay_wheel

    shared = wheel.copy()
    for name in (relay_wheel.program_name(), relay_wheel.NOTICES):
        del shared[f'{relay_wheel.DIRECTORY}/{name}']
    return shared


def manifest_payload(manifest_path: Path, artifact: str) -> dict[str, str]:
    """Read one artifact's runtime inventory from the manifest.

    The manifest is the custody record the builder emitted; reading the
    inventory from it rather than re-opening the archive is deliberate, so this
    comparison is against the bytes custody actually attested to.
    """
    payload = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    artifacts = local_artifacts(payload)
    entry = artifacts.get(artifact)
    if entry is None:
        raise KeyError(
            f'custody manifest has no {artifact!r} artifact; found '
            f'{sorted(artifacts)}'
        )
    normalized: dict[str, str] = {}
    for member in entry['members']:
        raw_path, digest = member['path'], member['sha256']
        key = _normalize_member(str(raw_path))
        if key is not None:
            normalized[key] = str(digest)
    return normalized


def compare(
    left_name: str,
    left: dict[str, str],
    right_name: str,
    right: dict[str, str],
) -> Comparison:
    """Compare two payload inventories exactly."""
    left_keys, right_keys = set(left), set(right)
    mismatches = sorted(
        f'{path} ({left[path][:12]} != {right[path][:12]})'
        for path in sorted(left_keys & right_keys)
        if left[path] != right[path]
    )
    return Comparison(
        left=left_name,
        right=right_name,
        missing_from_right=tuple(sorted(left_keys - right_keys)),
        unexpected_in_right=tuple(sorted(right_keys - left_keys)),
        digest_mismatches=tuple(mismatches),
    )


def site_packages_of(venv_python: Path) -> Path:
    """Locate the installed distribution root for a venv interpreter."""
    if venv_python.parent.name.lower() in {'scripts', 'bin'}:
        venv = venv_python.parent.parent
    else:
        venv = venv_python.parent
    candidates = [venv / 'Lib' / 'site-packages']
    candidates += sorted(venv.glob('lib/python*/site-packages'))
    for candidate in candidates:
        if (candidate / RUNTIME_PACKAGE).is_dir():
            return candidate
    raise FileNotFoundError(
        f'no site-packages containing {RUNTIME_PACKAGE} under {venv}'
    )


__all__ = [
    'Comparison',
    'compare',
    'freeze_candidate_source',
    'freeze_source_archive',
    'installed_payload',
    'manifest_payload',
    'site_packages_of',
    'source_payload',
]
