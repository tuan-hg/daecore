#!/usr/bin/env python3
"""Build shared Daecore sources and verify the platform files that CI exercised.

The source job packages the shared Python files in a private reference
wheel and exports the Rust inputs in the source archive. Each platform
builds one real wheel. relay_matrix assembles the tested wheels and the
archive and records their exact contents, sources and installation evidence.
A release tag must match the clean CI commit. It verifies those same files
without recompiling or replacing them. The workflow supplies provenance by
retrieving the bundle from the passing run for that commit.

Usage:
    python scripts/build_release.py
    python scripts/build_release.py --release-tag v0.3.0
    python scripts/build_release.py --verify-manifest dist/release-custody.json
    python scripts/build_release.py --relay-wheel NEW_DIR --relay-build BUILD_DIR --relay-sha256 DIGEST
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_artifact_residue as residue  # noqa: E402  (sibling script, path set above)
import lock_runtime  # noqa: E402  (sibling script, path set above)

ROOT = Path(__file__).resolve().parent.parent
PACKAGE_NAME = 'daecore'

# Bumped whenever the manifest shape or the checks it attests to change, so a
# consumer cannot verify a new bundle with old expectations or vice versa.
BUILDER_CONTRACT = 'daecore-release-custody/1'
MANIFEST_VERSION = 1

DEFAULT_OUTPUT_ROOT = ROOT / 'dist'
# The publisher is pointed at the package directory alone; the manifest is a
# sibling of that directory so no upload tool can mistake it for a package.
PACKAGES_DIRNAME = 'packages'
MANIFEST_FILENAME = 'release-custody.json'

VERSION_SOURCE = ROOT / 'src' / 'daecore' / '_version.py'
_VERSION_PATTERN = re.compile(r'^__version__\s*=\s*[\'"]([^\'"]+)[\'"]', re.MULTILINE)

# Manifest field shapes. A custody manifest is untrusted input to every later
# job, so each field is checked for form before any value is acted on.
_SHA256_FORM = re.compile(r'^[0-9a-f]{64}$')
_GIT_REVISION_FORM = re.compile(r'^[0-9a-f]{40}$|^[0-9a-f]{64}$')
_VERSION_FORM = re.compile(
    r'^([1-9][0-9]*!)?(0|[1-9][0-9]*)(\.(0|[1-9][0-9]*))*'
    r'((a|b|rc)(0|[1-9][0-9]*))?'
    r'(\.post(0|[1-9][0-9]*))?'
    r'(\.dev(0|[1-9][0-9]*))?$'
)

# Runtime payload coordinates. The wheel lays the payload out at its root; the
# source archive keeps the repository's `src/` layout, so the two are compared
# in the wheel's coordinates.
RUNTIME_PACKAGE_PREFIX = 'daecore/'
RUNTIME_ENTRY = '_daecore_entry.py'
SDIST_RUNTIME_PACKAGE_PREFIX = 'src/daecore/'
SDIST_RUNTIME_ENTRY = 'src/_daecore_entry.py'

# The only differences permitted between the two archives. Every member that is
# neither runtime payload nor one of these named packaging-format members fails
# the build; the comparison is never relaxed to "the same filenames mostly
# exist".
WHEEL_METADATA_MEMBERS = frozenset({
    'METADATA',
    'RECORD',
    'WHEEL',
    'entry_points.txt',
    'licenses/LICENSE',
    'licenses/NOTICE',
})
# The relay freshness hook a wheel built from the source archive runs, and the generator it loads.
SDIST_BUILD_INPUTS = ('scripts/relay_build_hook.py', 'scripts/relay_bundle.py')
SDIST_METADATA_FILES = frozenset({
    'PKG-INFO',
    'pyproject.toml',
    'README.md',
    'LICENSE',
    'NOTICE',
    'CHANGELOG.md',
    '.gitignore',
    *SDIST_BUILD_INPUTS,
})
SDIST_METADATA_PREFIXES = ('docs/',)

# The runtime floor, in wheel coordinates: the console-script entry stub, the
# package itself, the relay hosts launch and the source modules it is generated
# from, the setup/launcher assets, the configuration template that holds
# discovery's default ignore rules, the reranker's relevance calibration, and the
# locked lists a runtime is built from. Losing any of these produces an
# installable package that cannot run its relay, set itself up, apply its default
# ignore rules, build its runtime, or calibrate relevance (a missing calibration
# only degrades search, silently), so their absence is a build failure rather
# than a reviewer's job to notice.
REQUIRED_RUNTIME_FILES = (
    '_daecore_entry.py',
    'daecore/__init__.py',
    'daecore/relay.py',
    'daecore/relay_support/__init__.py',
    'daecore/relay_support/diagnostics.py',
    'daecore/relay_support/protocol.py',
    'daecore/relay_support/uninstall_record.py',
    'daecore/relay_support/refusals.py',
    'daecore/relay_support/identity.py',
    'daecore/relay_support/pinned_http.py',
    'daecore/relay_support/startup_files.py',
    'daecore/relay_support/spawn_process.py',
    'daecore/relay_support/spawn_records.py',
    'daecore/relay_support/spawn_tracking.py',
    'daecore/relay_support/spawn_broker.py',
    'daecore/relay_support/start_barriers.py',
    'daecore/relay_support/spawn_launch.py',
    'daecore/relay_support/startup.py',
    'daecore/relay_support/broker_entry.py',
    'daecore/scripts/mcp_launcher.py',
    'daecore/data/rerank_calibration.json',
    'daecore/templates/global-config.toml',
    'daecore/_release/python-version',
    'daecore/_release/runtime.lock',
    'daecore/_release/tools.lock',
    'daecore/_release/handover.lock',
    'daecore/_release/core.lock',
    'daecore/_release/overlay-cuda.lock',
    'daecore/_release/overlay-cuda.records',
    'daecore/_release/overlay-cuda.sizes',
    'daecore/_release/overlay-vulkan.lock',
    'daecore/_release/overlay-vulkan.sizes',
    'daecore/_release/overlay-metal.lock',
    'daecore/_release/overlay-metal.sizes',
)
REQUIRED_RUNTIME_PREFIXES = ('daecore/setup/templates/',)


class ReleaseError(RuntimeError):
    """A release candidate failed a custody check."""


@dataclass(frozen=True)
class Member:
    """One archive member and the SHA-256 of its uncompressed bytes."""

    path: str
    sha256: str


@dataclass(frozen=True)
class ArchiveContents:
    """A read distribution artifact, classified into payload and metadata."""

    path: Path
    filename: str
    size: int
    sha256: str
    members: tuple[Member, ...]
    runtime: tuple[Member, ...]
    metadata_members: tuple[str, ...]
    core_metadata: str | None
    residue: residue.ScanResult


# ---------------------------------------------------------------------------
# Console output
# ---------------------------------------------------------------------------

def _section(title: str) -> None:
    print(f'\n=== {title} ===', flush=True)


def _run(cmd: Sequence[str], *, cwd: Path) -> None:
    print(f'  $ {" ".join(cmd)}', flush=True)
    subprocess.check_call(list(cmd), cwd=cwd)


# ---------------------------------------------------------------------------
# Candidate identity
# ---------------------------------------------------------------------------

def package_version() -> str:
    """Read the package version from its single authoritative source."""
    if not VERSION_SOURCE.is_file():
        raise ReleaseError(f'version source not found: {VERSION_SOURCE}')
    match = _VERSION_PATTERN.search(VERSION_SOURCE.read_text(encoding='utf-8'))
    if match is None:
        raise ReleaseError(f'no __version__ assignment in {VERSION_SOURCE}')
    return match.group(1)


def git_candidate_state() -> tuple[str, bool]:
    """Return the candidate revision and whether the working tree is dirty."""
    try:
        revision = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        status = subprocess.run(
            ['git', 'status', '--porcelain'],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ReleaseError(
            f'cannot determine the Git candidate state, so custody cannot be recorded: {exc}'
        ) from exc
    return revision, bool(status.strip())


# ---------------------------------------------------------------------------
# Declared package data
# ---------------------------------------------------------------------------

def _runtime_path(source_path: str) -> str:
    """Map a repository source path into wheel runtime coordinates."""
    if source_path.startswith(SDIST_RUNTIME_PACKAGE_PREFIX):
        return RUNTIME_PACKAGE_PREFIX + source_path[len(SDIST_RUNTIME_PACKAGE_PREFIX):]
    if source_path == SDIST_RUNTIME_ENTRY:
        return RUNTIME_ENTRY
    return source_path


def declared_wheel_payload(pyproject: dict) -> tuple[frozenset[str], tuple[str, ...], tuple[str, ...]]:
    """Census the wheel package-data declarations in wheel coordinates.

    Returns the explicitly declared files, the declared glob prefixes, and the
    declared package prefixes. Package prefixes are kept separate because only
    Python modules may rely on them. Hatchling's ``packages`` key also ships
    data files that version control does not ignore, yet the release check
    asks each required data asset for its own ``artifacts`` or ``force-include``
    declaration, so every one is named; the release floor is what proves the
    built wheel carries it.
    """
    wheel_target = pyproject['tool']['hatch']['build']['targets']['wheel']
    files: set[str] = set()
    prefixes: set[str] = set()
    packages: set[str] = set()

    for package in wheel_target.get('packages', []):
        packages.add(_runtime_path(package.rstrip('/') + '/'))
    for artifact in wheel_target.get('artifacts', []):
        stripped = artifact.rstrip('*')
        if stripped != artifact:
            prefixes.add(_runtime_path(stripped.rstrip('/')) + '/')
        else:
            files.add(_runtime_path(artifact))
    # force-include targets are already expressed at the wheel root.
    files.update(wheel_target.get('force-include', {}).values())

    return frozenset(files), tuple(sorted(prefixes)), tuple(sorted(packages))


def require_declarations_cover_required_payload(pyproject: dict) -> None:
    """Fail when a required runtime asset is no longer declared for the wheel."""
    files, prefixes, packages = declared_wheel_payload(pyproject)

    def covered(path: str) -> bool:
        if path in files or any(path.startswith(prefix) for prefix in prefixes):
            return True
        # Only Python modules may rely on the package declaration.
        return path.endswith('.py') and any(path.startswith(pkg) for pkg in packages)

    uncovered = [path for path in REQUIRED_RUNTIME_FILES if not covered(path)]
    uncovered += [
        path for path in REQUIRED_RUNTIME_PREFIXES
        if not any(path.startswith(prefix) or prefix.startswith(path) for prefix in prefixes)
    ]
    if uncovered:
        raise ReleaseError(
            'pyproject no longer declares required wheel package data: '
            f'{", ".join(sorted(uncovered))}. '
            'Check [tool.hatch.build.targets.wheel] artifacts / force-include.'
        )


# ---------------------------------------------------------------------------
# Artifact selection and reading
# ---------------------------------------------------------------------------

def select_artifacts(packages_dir: Path) -> tuple[Path, Path]:
    """Return the single wheel and single source archive, or fail loudly.

    Exactly one of each is a custody requirement, so this enforces the count
    rather than picking a winner out of an ordered list.
    """
    if not packages_dir.is_dir():
        raise ReleaseError(f'package directory not found: {packages_dir}')
    entries = sorted(packages_dir.iterdir(), key=lambda path: path.name)
    wheels = [path for path in entries if path.is_file() and path.name.endswith('.whl')]
    sdists = [path for path in entries if path.is_file() and path.name.endswith('.tar.gz')]
    known = {path.name for path in (*wheels, *sdists)}
    unexpected = [path.name for path in entries if path.name not in known]

    problems: list[str] = []
    if len(wheels) != 1:
        problems.append(
            f'expected exactly one wheel, found {len(wheels)}: '
            f'{[path.name for path in wheels] or "none"}'
        )
    if len(sdists) != 1:
        problems.append(
            f'expected exactly one source archive, found {len(sdists)}: '
            f'{[path.name for path in sdists] or "none"}'
        )
    if unexpected:
        problems.append(f'unexpected entries in {packages_dir.name}/: {unexpected}')
    if problems:
        raise ReleaseError('; '.join(problems))
    return wheels[0], sdists[0]


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _artifact_identity(path: Path) -> tuple[int, str]:
    from archive_safety import ArchiveLimitError, archive_identity

    try:
        return archive_identity(path)
    except ArchiveLimitError as exc:
        raise ReleaseError(f'{path.name}: {exc}') from exc


@contextlib.contextmanager
def _archive_members(path: Path, kind: str):
    iterator = residue.wheel_members(path) if kind == 'wheel' else residue.sdist_members(path)
    try:
        with contextlib.closing(iterator):
            yield iterator
    except (zipfile.BadZipFile, tarfile.TarError) as exc:
        raise ReleaseError(f'{path.name} is not a readable {kind} archive: {exc}') from exc


def _scan_member(target, name, data, hits):
    scanned = residue.scan_members(target, [(name, data)])
    hits.extend(scanned.hits)
    if len(hits) > residue.MAX_SCAN_HITS:
        raise residue.ArchiveError('residue report exceeds its result budget')
    return scanned.text_members


def read_wheel(wheel: Path, version: str) -> ArchiveContents:
    """Read a wheel, classifying every member as runtime payload or metadata."""
    dist_info = f'{PACKAGE_NAME}-{version}.dist-info/'
    members: list[Member] = []
    runtime: list[Member] = []
    metadata_members: list[str] = []
    hits = []
    text_members = 0
    core_metadata: str | None = None

    with _archive_members(wheel, 'wheel') as entries:
        for name, data in entries:
            text_members += _scan_member(wheel.name, name, data, hits)
            member = Member(name, _digest(data))
            members.append(member)
            if name.startswith(dist_info):
                tail = name[len(dist_info):]
                if tail not in WHEEL_METADATA_MEMBERS:
                    raise ReleaseError(f'unexpected wheel distribution-metadata member: {name}')
                metadata_members.append(name)
                if tail == 'METADATA':
                    if len(data) > 1024 * 1024:
                        raise ReleaseError('wheel metadata exceeds its byte budget')
                    core_metadata = data.decode('utf-8', errors='replace')
                continue
            if '.dist-info/' in name:
                raise ReleaseError(
                    f'wheel carries distribution metadata for another version: {name} '
                    f'(expected {dist_info})'
                )
            if name != RUNTIME_ENTRY and not name.startswith(RUNTIME_PACKAGE_PREFIX):
                raise ReleaseError(f'unexpected wheel member outside the runtime payload: {name}')
            runtime.append(member)

    size, sha256 = _artifact_identity(wheel)
    return ArchiveContents(
        path=wheel,
        filename=wheel.name,
        size=size,
        sha256=sha256,
        members=tuple(sorted(members, key=lambda item: item.path)),
        runtime=tuple(sorted(runtime, key=lambda item: item.path)),
        metadata_members=tuple(sorted(metadata_members)),
        core_metadata=core_metadata,
        residue=residue.ScanResult(wheel.name, tuple(hits), len(members), text_members),
    )


def read_sdist(sdist: Path, version: str, *, relay_inputs: dict[str, bytes] | None = None) -> ArchiveContents:
    """Read a source archive with its generated root normalized away."""
    expected_root = f'{PACKAGE_NAME}-{version}'
    try:
        actual_root = residue.sdist_archive_root(sdist)
    except tarfile.TarError as exc:
        raise ReleaseError(f'{sdist.name} is not a readable source archive: {exc}') from exc
    if actual_root != expected_root:
        raise ReleaseError(
            f'source archive root is {actual_root!r}, expected {expected_root!r}'
        )

    members: list[Member] = []
    runtime: list[Member] = []
    metadata_members: list[str] = []
    hits = []
    text_members = 0
    core_metadata: str | None = None

    pending = dict(relay_inputs or {})
    with _archive_members(sdist, 'source') as entries:
        for name, data in entries:
            text_members += _scan_member(sdist.name, name, data, hits)
            member = Member(name, _digest(data))
            members.append(member)
            if name.startswith(SDIST_RUNTIME_PACKAGE_PREFIX):
                runtime.append(Member(_runtime_path(name), member.sha256))
            elif name == SDIST_RUNTIME_ENTRY:
                runtime.append(Member(RUNTIME_ENTRY, member.sha256))
            elif name in pending:
                if data != pending.pop(name):
                    raise ReleaseError(f'stale Relay source input: {name}')
                metadata_members.append(name)
            elif name in SDIST_METADATA_FILES or name.startswith(SDIST_METADATA_PREFIXES):
                metadata_members.append(name)
                if name == 'PKG-INFO':
                    if len(data) > 1024 * 1024:
                        raise ReleaseError('source archive metadata exceeds its byte budget')
                    core_metadata = data.decode('utf-8', errors='replace')
            else:
                raise ReleaseError(
                    f'unexpected source-archive member outside the named packaging set: {name}'
                )

    if pending:
        raise ReleaseError(f'missing Relay source inputs: {sorted(pending)}')
    size, sha256 = _artifact_identity(sdist)
    return ArchiveContents(
        path=sdist,
        filename=sdist.name,
        size=size,
        sha256=sha256,
        members=tuple(sorted(members, key=lambda item: item.path)),
        runtime=tuple(sorted(runtime, key=lambda item: item.path)),
        metadata_members=tuple(sorted(metadata_members)),
        core_metadata=core_metadata,
        residue=residue.ScanResult(sdist.name, tuple(hits), len(members), text_members),
    )


# ---------------------------------------------------------------------------
# Custody checks
# ---------------------------------------------------------------------------

def _core_metadata_field(text: str | None, field: str) -> str | None:
    """Read one field out of core metadata headers."""
    if text is None:
        return None
    prefix = f'{field.lower()}:'
    for line in text.splitlines():
        if not line.strip():
            break  # headers end at the first blank line
        if line.lower().startswith(prefix):
            return line.split(':', 1)[1].strip()
    return None


def require_production_candidate(
    *,
    version: str,
    release_tag: str | None,
    dirty: bool,
) -> None:
    """Gate a production run before anything is built.

    A run without a tag is a rehearsal and may build from a dirty tree; its
    manifest and output say so. A tagged run must name this exact package
    version and come from a clean tree with a complete Core pin. The platform
    receipts bind the tested app to those wheels independently of Core development.
    """
    if release_tag is None:
        return
    if release_tag != f'v{version}':
        raise ReleaseError(
            f'release tag {release_tag!r} does not match the package version '
            f'(expected "v{version}")'
        )
    if dirty:
        raise ReleaseError(
            'a production release candidate must be built from a clean tree; '
            'commit or stash the working-tree changes and rerun'
        )
    problems = lock_runtime.core_lock_problems(
        lock_runtime.CORE_LOCK.read_text(encoding='utf-8'), lock_runtime.core_requirement(), require_hashes=True,
    )
    if problems:
        raise ReleaseError(f'{problems[0]}; write it with scripts/lock_runtime.py --core-wheels')
    # Keep the pinned tag check. Source differences select additional CI
    # coverage and have no bearing on the installed app's wheel identities.
    try:
        lock_runtime.require_core_tag()
    except lock_runtime.LockError as exc:
        raise ReleaseError(str(exc)) from exc


def resolve_tag_commit(release_tag: str) -> str | None:
    """Return the commit a Git tag peels to, or None when it does not resolve."""
    try:
        result = subprocess.run(
            ['git', 'rev-parse', '--verify', '--quiet', f'refs/tags/{release_tag}^{{commit}}'],
            cwd=ROOT, capture_output=True, text=True,
        )
    except OSError as exc:
        raise ReleaseError(f'cannot resolve the release tag {release_tag!r}: {exc}') from exc
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def require_tag_matches_head(*, release_tag: str, revision: str) -> None:
    """Bind the supplied tag to the candidate source it claims to release.

    A tag that is absent, unpeelable, or pointing at another commit means the
    artifacts would not be the ones the tag names.
    """
    commit = resolve_tag_commit(release_tag)
    if commit is None:
        raise ReleaseError(
            f'release tag {release_tag!r} does not exist here or does not peel to a commit; '
            'fetch tags before building a production candidate'
        )
    if commit != revision:
        raise ReleaseError(
            f'release tag {release_tag!r} resolves to {commit}, but the candidate revision '
            f'is {revision}'
        )


def require_version_identity(
    *,
    version: str,
    wheel: ArchiveContents,
    sdist: ArchiveContents,
) -> None:
    """Prove the derived version against every place the build restates it.

    The supplied release tag is bound to this same derived version by
    ``require_production_candidate``, so proving the artifacts against the
    derived version proves them against the tag.
    """
    wheel_stem = wheel.filename[: -len('.whl')]
    wheel_parts = wheel_stem.split('-')
    if len(wheel_parts) < 3 or wheel_parts[0] != PACKAGE_NAME or wheel_parts[1] != version:
        raise ReleaseError(
            f'wheel filename {wheel.filename!r} does not name {PACKAGE_NAME} version {version}'
        )

    expected_sdist = f'{PACKAGE_NAME}-{version}.tar.gz'
    if sdist.filename != expected_sdist:
        raise ReleaseError(
            f'source archive filename {sdist.filename!r}, expected {expected_sdist!r}'
        )

    for label, contents in (('wheel METADATA', wheel), ('source archive PKG-INFO', sdist)):
        declared_name = _core_metadata_field(contents.core_metadata, 'Name')
        if declared_name is None:
            raise ReleaseError(f'{label} is missing or declares no Name field')
        if declared_name != PACKAGE_NAME:
            raise ReleaseError(
                f'{label} declares name {declared_name!r}, expected {PACKAGE_NAME!r}'
            )
        declared = _core_metadata_field(contents.core_metadata, 'Version')
        if declared is None:
            raise ReleaseError(f'{label} is missing or declares no Version field')
        if declared != version:
            raise ReleaseError(f'{label} declares version {declared!r}, expected {version!r}')


def require_runtime_payload(label: str, runtime: Sequence[Member]) -> None:
    """Require the runtime floor, and require it to have been measured at all."""
    names = {member.path for member in runtime}
    if not names:
        raise ReleaseError(f'{label} carries no runtime payload')
    missing = [path for path in REQUIRED_RUNTIME_FILES if path not in names]
    missing += [
        prefix for prefix in REQUIRED_RUNTIME_PREFIXES
        if not any(name.startswith(prefix) for name in names)
    ]
    if missing:
        raise ReleaseError(
            f'{label} is missing required release payload: {", ".join(missing)}. '
            'Check [tool.hatch.build.targets.wheel] artifacts.'
        )


def require_sdist_build_inputs(sdist: ArchiveContents) -> None:
    """Require what a wheel build from the source archive needs beyond its runtime payload."""
    missing = [name for name in SDIST_BUILD_INPUTS if name not in sdist.metadata_members]
    if missing:
        raise ReleaseError(
            f'source archive is missing its wheel build inputs: {", ".join(missing)}. '
            'Check [tool.hatch.build.targets.sdist] only-include.'
        )


def require_clean_residue(result: residue.ScanResult) -> None:
    """Reject forbidden residue, and reject a verdict backed by no reading."""
    if result.members == 0:
        raise ReleaseError(f'{result.target} contained no members to scan')
    if result.text_members == 0:
        raise ReleaseError(
            f'{result.target} yielded no readable text '
            f'({result.members} member(s)) — a clean residue result cannot be claimed'
        )
    if result.hits:
        detail = '; '.join(
            f'{name}:{line}: {desc}' for name, line, desc, _ in result.hits[:10]
        )
        raise ReleaseError(
            f'{result.target} carries {len(result.hits)} forbidden residue hit(s): {detail}'
        )


def require_twine() -> None:
    """Probe for Twine separately so a missing tool is never a silent pass."""
    try:
        probe = subprocess.run(
            [sys.executable, '-m', 'twine', '--version'],
            cwd=ROOT, capture_output=True, text=True,
        )
    except OSError as exc:  # pragma: no cover - interpreter launch failure
        raise ReleaseError(f'cannot run Twine: {exc}') from exc
    if probe.returncode != 0:
        raise ReleaseError(
            'Twine is not available to this interpreter, so package metadata was not '
            'validated. Install it (python -m pip install twine) and rerun; the check '
            'is never skipped.\n'
            f'{(probe.stderr or probe.stdout).strip()}'
        )


def run_twine_check(paths: Sequence[Path]) -> None:
    """Validate package metadata; a probe already proved Twine is present."""
    require_twine()
    result = subprocess.run(
        [sys.executable, '-m', 'twine', 'check', *(str(path) for path in paths)],
        cwd=ROOT, capture_output=True, text=True,
    )
    output = (result.stdout or '') + (result.stderr or '')
    for line in output.splitlines():
        print(f'  {line}')
    if result.returncode != 0:
        raise ReleaseError('twine check rejected the release artifacts')


def compare_runtime_payloads(wheel: ArchiveContents, sdist: ArchiveContents) -> None:
    """Require byte-for-byte equal runtime payloads after normalization."""
    wheel_payload = {member.path: member.sha256 for member in wheel.runtime}
    sdist_payload = {member.path: member.sha256 for member in sdist.runtime}
    if not wheel_payload or not sdist_payload:
        raise ReleaseError('a runtime payload comparison over an empty payload proves nothing')

    only_wheel = sorted(set(wheel_payload) - set(sdist_payload))
    only_sdist = sorted(set(sdist_payload) - set(wheel_payload))
    drifted = sorted(
        path for path in set(wheel_payload) & set(sdist_payload)
        if wheel_payload[path] != sdist_payload[path]
    )
    if only_wheel or only_sdist or drifted:
        raise ReleaseError(
            'wheel and source archive do not carry the same runtime payload — '
            f'wheel-only: {only_wheel[:10]}; source-only: {only_sdist[:10]}; '
            f'content drift: {drifted[:10]}'
        )


def runtime_identity(runtime: Sequence[Member]) -> str:
    """SHA-256 over the sorted normalized runtime member/hash inventory."""
    canonical = '\n'.join(f'{member.path}\x00{member.sha256}' for member in runtime)
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def _member_records(members: Iterable[Member]) -> list[dict[str, str]]:
    return [
        {'path': member.path, 'sha256': member.sha256}
        for member in sorted(members, key=lambda item: item.path)
    ]


def artifact_record(archive: ArchiveContents) -> dict:
    """Bind the archive and its complete inventory to the bytes that passed."""
    return {
        'filename': archive.filename, 'size': archive.size, 'sha256': archive.sha256,
        'members': _member_records(archive.members),
    }


def build_manifest(
    *,
    version: str,
    revision: str,
    dirty: bool,
    release_tag: str | None,
    wheel: ArchiveContents,
    sdist: ArchiveContents,
) -> dict:
    """Build the custody manifest.

    The manifest carries no timestamp, no absolute path, and no unordered
    collection, so two builds of the same source revision produce the same
    bytes and any difference is a real difference.
    """
    production_eligible = release_tag is not None and not dirty
    reasons: list[str] = []
    if release_tag is None:
        reasons.append('no release tag was supplied; this bundle is a local rehearsal')
    if dirty:
        reasons.append('the candidate working tree was dirty')

    return {
        'builder_contract': BUILDER_CONTRACT,
        'manifest_version': MANIFEST_VERSION,
        'package': {'name': PACKAGE_NAME, 'version': version},
        'source': {'revision': revision, 'dirty': dirty},
        'release': {
            'production_eligible': production_eligible,
            'release_tag': release_tag,
            'ineligible_reason': None if production_eligible else '; '.join(reasons),
        },
        'artifacts': {
            'wheel': artifact_record(wheel),
            'sdist': artifact_record(sdist),
        },
        'runtime_payload': {
            'member_count': len(wheel.runtime),
            'identity': runtime_identity(wheel.runtime),
        },
    }


def serialize_manifest(manifest: dict) -> str:
    return json.dumps(manifest, indent=2, sort_keys=True) + '\n'


# ---------------------------------------------------------------------------
# Manifest contract validation
# ---------------------------------------------------------------------------

def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and bool(_SHA256_FORM.match(value))


def _is_byte_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_plain_basename(value: object) -> bool:
    """A filename the verifier may join to a directory without interpreting it."""
    if not isinstance(value, str) or not value or value in {'.', '..'}:
        return False
    if '/' in value or '\\' in value or '\x00' in value:
        return False
    return not residue.DRIVE_PREFIX.match(value)


def _member_record_problems(members: object) -> list[str]:
    """Validate a recorded inventory before it is ever turned into a mapping."""
    if not isinstance(members, list):
        return ['member inventory is not a list']
    if not members:
        return ['member inventory is empty']
    problems: list[str] = []
    seen: set[str] = set()
    for index, entry in enumerate(members):
        if not isinstance(entry, dict):
            problems.append(f'member {index} is not an object')
            continue
        path = entry.get('path')
        if not isinstance(path, str) or not path:
            problems.append(f'member {index} path {path!r} is not a path')
            continue
        try:
            residue.validate_member_name(path)
        except residue.ArchiveError as exc:
            problems.append(f'member path {path!r} is unsafe: {exc}')
        if path in seen:
            problems.append(f'duplicate member path {path!r}')
        seen.add(path)
        if not _is_sha256(entry.get('sha256')):
            problems.append(f'member {path!r} SHA-256 {entry.get("sha256")!r} is not a digest')
    return problems


def validate_manifest(manifest: object) -> list[str]:
    """Validate the complete typed manifest contract.

    This runs before any recorded path is joined, opened, or compared, so a
    manifest that is merely well-formed JSON cannot steer the verifier. A valid
    manifest is not evidence of its own origin: it is unsigned, and independent
    manifest-digest custody belongs to the later release receipt.
    """
    if not isinstance(manifest, dict):
        return ['manifest is not a JSON object']
    if manifest.get('builder_contract') != BUILDER_CONTRACT:
        return [
            f'manifest builder contract {manifest.get("builder_contract")!r} '
            f'is not {BUILDER_CONTRACT!r}'
        ]
    if manifest.get('manifest_version') != MANIFEST_VERSION:
        return [
            f'manifest version {manifest.get("manifest_version")!r} '
            f'is not {MANIFEST_VERSION!r}'
        ]

    problems: list[str] = []

    package = manifest.get('package')
    version: str | None = None
    if not isinstance(package, dict):
        problems.append('manifest package block is not an object')
    else:
        if package.get('name') != PACKAGE_NAME:
            problems.append(
                f'manifest package name {package.get("name")!r} is not {PACKAGE_NAME!r}'
            )
        candidate = package.get('version')
        if isinstance(candidate, str) and _VERSION_FORM.match(candidate):
            version = candidate
        else:
            problems.append(f'manifest package version {candidate!r} is not a valid version')

    source = manifest.get('source')
    dirty: bool | None = None
    if not isinstance(source, dict):
        problems.append('manifest source block is not an object')
    else:
        revision = source.get('revision')
        if not isinstance(revision, str) or not _GIT_REVISION_FORM.match(revision):
            problems.append(f'manifest source revision {revision!r} is not a Git commit id')
        if isinstance(source.get('dirty'), bool):
            dirty = source['dirty']
        else:
            problems.append(f'manifest source dirty flag {source.get("dirty")!r} is not a boolean')

    release = manifest.get('release')
    if not isinstance(release, dict):
        problems.append('manifest release block is not an object')
    else:
        eligible = release.get('production_eligible')
        tag = release.get('release_tag')
        reason = release.get('ineligible_reason')
        if not isinstance(eligible, bool):
            problems.append(
                f'manifest production_eligible {eligible!r} is not a boolean'
            )
        elif eligible:
            if dirty is not False:
                problems.append(
                    'manifest declares production eligibility from a dirty candidate tree'
                )
            if version is not None and tag != f'v{version}':
                problems.append(
                    f'manifest production release tag {tag!r} does not match version {version!r}'
                )
            if reason is not None:
                problems.append(
                    f'manifest declares production eligibility with an ineligible reason: '
                    f'{reason!r}'
                )
        else:
            if tag is not None:
                problems.append(f'manifest rehearsal carries a release tag {tag!r}')
            if not isinstance(reason, str) or not reason.strip():
                problems.append('manifest rehearsal states no ineligible reason')

    artifacts = manifest.get('artifacts')
    if not isinstance(artifacts, dict):
        problems.append('manifest artifacts block is not an object')
    else:
        filenames: dict[str, str] = {}
        for kind, suffix in (('wheel', '.whl'), ('sdist', '.tar.gz')):
            entry = artifacts.get(kind)
            if not isinstance(entry, dict):
                problems.append(f'manifest {kind} entry is not an object')
                continue
            filename = entry.get('filename')
            if not _is_plain_basename(filename):
                problems.append(f'manifest {kind} filename {filename!r} is not a plain basename')
            else:
                filenames[kind] = filename
                if not filename.endswith(suffix):
                    problems.append(
                        f'manifest {kind} filename {filename!r} does not end in {suffix!r}'
                    )
            if not _is_byte_count(entry.get('size')):
                problems.append(f'manifest {kind} size {entry.get("size")!r} is not a byte count')
            if not _is_sha256(entry.get('sha256')):
                problems.append(
                    f'manifest {kind} SHA-256 {entry.get("sha256")!r} is not a SHA-256 digest'
                )
            problems.extend(
                f'manifest {kind} {problem}'
                for problem in _member_record_problems(entry.get('members'))
            )
        if len(filenames) == 2 and filenames['wheel'] == filenames['sdist']:
            problems.append(
                f'manifest names the same file as both artifacts: {filenames["wheel"]!r}'
            )

    payload = manifest.get('runtime_payload')
    if not isinstance(payload, dict):
        problems.append('manifest runtime_payload block is not an object')
    else:
        count = payload.get('member_count')
        if not _is_byte_count(count) or count == 0:
            problems.append(
                f'manifest runtime payload member count {count!r} is not a positive count'
            )
        if not _is_sha256(payload.get('identity')):
            problems.append(
                f'manifest runtime payload identity {payload.get("identity")!r} '
                'is not a SHA-256 digest'
            )

    return problems


# ---------------------------------------------------------------------------
# Bundle verification
# ---------------------------------------------------------------------------

def verify_bundle(
    manifest: dict, packages_dir: Path, *, require_contents: bool = True, relay: bool = False,
    untested: bool = False,
) -> list[str]:
    """Re-derive every recorded fact from the artifacts on disk.

    Returns the list of problems; an empty list means the bytes in
    ``packages_dir`` are exactly the bytes the manifest attests to.
    ``require_contents`` also holds the archives to the runtime payload
    and build inputs this release requires; an update rehearsal's
    baseline skips those. Both modes enforce custody, archive hygiene,
    version identity and wheel/sdist parity.

    ``untested`` also accepts the bundle CI makes before its Relay tests
    finish. Only the installed verifier may ask for it: a release never does.
    """
    if isinstance(manifest, dict) and manifest.get('manifest_version') == 2:
        import relay_matrix

        if relay:
            return ['a release cannot serve as its own build reference']
        try:
            if untested and manifest.get('builder_contract') == relay_matrix.CANDIDATE_CONTRACT:
                relay_matrix.verify_candidate(manifest, packages_dir)
            else:
                relay_matrix.verify(manifest, packages_dir, baseline=not require_contents)
        except (KeyError, TypeError, AttributeError, OSError, ValueError, ReleaseError, residue.ArchiveError) as exc:
            return [f'invalid platform bundle: {exc}']
        return []
    problems = validate_manifest(manifest)
    if problems:
        return problems
    if not packages_dir.is_dir():
        return [f'package directory not found: {packages_dir}']

    version = manifest['package']['version']
    recorded = manifest['artifacts']
    payload = manifest['runtime_payload']
    expected_names = {recorded['wheel']['filename'], recorded['sdist']['filename']}
    present = {path.name for path in packages_dir.iterdir()}
    for extra in sorted(present - expected_names):
        problems.append(f'unexpected file in the package directory: {extra}')

    readers = {'wheel': read_wheel, 'sdist': read_sdist}
    if relay:
        import relay_distribution

        if manifest['release']['production_eligible'] or not require_contents:
            return ['the Relay rehearsal requires a complete, non-publishable control bundle']
        readers['sdist'] = lambda path, version: read_sdist(path, version, relay_inputs=relay_distribution.inputs(ROOT))
    reread: dict[str, ArchiveContents] = {}
    for kind in ('wheel', 'sdist'):
        entry = recorded[kind]
        path = packages_dir / entry['filename']
        if not path.is_file():
            problems.append(f'{kind} named by the manifest is missing: {entry["filename"]}')
            continue
        try:
            size, sha256 = _artifact_identity(path)
            if size != entry['size']:
                problems.append(
                    f'{kind} {entry["filename"]} is {size} bytes, manifest records {entry["size"]}'
                )
            if sha256 != entry['sha256']:
                problems.append(
                    f'{kind} {entry["filename"]} SHA-256 {sha256} does not match the manifest'
                )
            reread[kind] = readers[kind](path, version)
        except (ReleaseError, residue.ArchiveError, OSError) as exc:
            problems.append(f'{kind} {entry["filename"]} could not be re-read: {exc}')
            continue
        problems.extend(
            f'{kind} member drift: {problem}'
            for problem in _member_problems(entry['members'], reread[kind].members)
        )

    if 'wheel' in reread:
        runtime = reread['wheel'].runtime
        if not runtime:
            problems.append('runtime payload is empty, so its identity proves nothing')
        if len(runtime) != payload['member_count']:
            problems.append(
                f'runtime payload has {len(runtime)} member(s), '
                f'manifest records {payload["member_count"]}'
            )
        if runtime_identity(runtime) != payload['identity']:
            problems.append('runtime payload identity does not match the manifest')

    # The manifest is a record of what was checked, not a substitute for
    # checking. Every custody assertion is re-derived from the archives.
    if len(reread) == 2:
        wheel, sdist = reread['wheel'], reread['sdist']
        contents = (
            lambda: require_runtime_payload('wheel', wheel.runtime),
            lambda: require_runtime_payload('source archive', sdist.runtime),
            lambda: require_sdist_build_inputs(sdist),
        ) if require_contents else ()
        for check in (
            lambda: require_version_identity(version=version, wheel=wheel, sdist=sdist),
            *contents,
            lambda: require_clean_residue(wheel.residue),
            lambda: require_clean_residue(sdist.residue),
            lambda: compare_runtime_payloads(wheel, sdist),
        ):
            try:
                check()
            except ReleaseError as exc:
                problems.append(str(exc))

    return problems


def _member_problems(
    recorded: Sequence[dict[str, str]],
    actual: Sequence[Member],
) -> list[str]:
    expected = {entry['path']: entry['sha256'] for entry in recorded}
    found = {member.path: member.sha256 for member in actual}
    problems = [f'member removed: {path}' for path in sorted(set(expected) - set(found))]
    problems += [f'member added: {path}' for path in sorted(set(found) - set(expected))]
    problems += [
        f'member content changed: {path}'
        for path in sorted(set(expected) & set(found))
        if expected[path] != found[path]
    ]
    return problems


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def _platform_rehearsal(
    root: Path, files: dict[str, bytes], digest: str, manifest: dict, original: ArchiveContents, version: str,
) -> None:
    """Build from the freshly verified app sdist. Only expose the candidate after checking it."""
    import relay_distribution
    import relay_wheel

    _section('Local Relay wheel rehearsal')
    with tempfile.TemporaryDirectory(dir=root) as temp:
        source = relay_distribution.extract(ROOT, original.path.parent, manifest, Path(temp) / 'source')
        path = relay_wheel.build(source, files, Path(temp) / 'wheel')
        candidate = read_wheel(path, version)
        require_clean_residue(candidate.residue)
        require_runtime_payload('Relay wheel', candidate.runtime)
        relay_wheel.compare_members(
            {item.path: item.sha256 for item in original.members},
            {item.path: item.sha256 for item in candidate.members}, version, files,
        )
        relay_wheel.verify_metadata(path, version)
        run_twine_check([path])
        relay_wheel.require_build(ROOT, files, digest)
        if _artifact_identity(path) != (candidate.size, candidate.sha256):
            raise ReleaseError('Relay wheel changed during verification')
        path.rename(root / path.name)
    print(f'  Local Relay wheel: {candidate.filename}')
    print(f'  Local Relay wheel SHA-256: {candidate.sha256}')


def verified_relay_source(folder: Path, expected: str, revision: str) -> dict:
    """Every runner checks the complete shared bundle before extracting or assembling it."""
    import relay_distribution

    path = folder / MANIFEST_FILENAME
    manifest = relay_distribution.read_manifest(path, expected, revision)
    if not isinstance(manifest.get('package'), dict) or manifest['package'].get('version') != package_version():
        raise ReleaseError('shared source version differs from the checkout')
    if path.read_bytes() != serialize_manifest(manifest).encode():
        raise ReleaseError('noncanonical shared manifest')
    packages = folder / PACKAGES_DIRNAME
    problems = verify_bundle(manifest, packages, relay=True)
    if problems:
        raise ReleaseError('invalid shared source: ' + '; '.join(problems))
    return manifest


def _from_relay_source(args: argparse.Namespace, revision: str) -> int:
    import relay_distribution
    import relay_wheel

    manifest = verified_relay_source(args.relay_from, args.relay_manifest_sha256, revision)
    packages = args.relay_from / PACKAGES_DIRNAME
    if args.unpack_relay is not None:
        dest = args.unpack_relay.resolve()
        if dest.is_relative_to(ROOT):
            raise ReleaseError('extract the shared source outside this checkout')
        source = relay_distribution.extract(ROOT, packages, manifest, dest)
        print(source / 'relay')
        return 0
    files = relay_wheel.verified_files(ROOT, args.relay_build, args.relay_sha256)
    name = manifest['artifacts']['wheel']['filename']
    original = read_wheel(packages / name, package_version())
    if original.sha256 != manifest['artifacts']['wheel']['sha256']:
        raise ReleaseError('control wheel changed after verification')
    root = relay_wheel.new_output(ROOT, args.relay_wheel)
    _platform_rehearsal(root, files, args.relay_sha256, manifest, original, package_version())
    return 0


def _is_path_indirection(path: Path) -> bool:
    """True when the path is a symlink or another reparse-point redirection."""
    try:
        if path.is_symlink():
            return True
        return getattr(path.lstat(), 'st_reparse_tag', 0) != 0
    except OSError:
        return False


def reset_output_root(output_root: Path = DEFAULT_OUTPUT_ROOT) -> Path:
    """Empty the release output directory and return a fresh package directory.

    The location is deliberately not selectable from the command line. It is
    verified to be the single expected repository build-output directory, and
    refused when it redirects elsewhere, before anything is removed.
    """
    expected = (ROOT / 'dist').resolve()
    resolved = output_root.resolve()
    if resolved != expected:
        raise ReleaseError(
            f'release output directory must be {expected}, not {resolved}'
        )
    if _is_path_indirection(output_root):
        raise ReleaseError(
            f'refusing to clear {output_root}: it is a symlink or reparse point'
        )
    if output_root.exists():
        if not output_root.is_dir():
            raise ReleaseError(f'release output directory is not a directory: {output_root}')
        shutil.rmtree(output_root)
    packages_dir = output_root / PACKAGES_DIRNAME
    packages_dir.mkdir(parents=True)
    return packages_dir


def _tag_verified_bundle(folder: Path, revision: str, version: str, release_tag: str) -> int:
    """Promote the exact CI files. Recompiling for the tag can change a Windows executable."""
    import relay_matrix

    path = folder / MANIFEST_FILENAME
    manifest = relay_matrix.read_json(path)
    if (manifest.get('builder_contract') != relay_matrix.CONTRACT_NAME
            or manifest.get('source') != {'revision': revision, 'dirty': False}
            or manifest.get('package', {}).get('version') != version
            or manifest.get('release', {}).get('production_eligible') is not False):
        raise ReleaseError('expected the tested three-platform bundle for this clean commit')
    packages = folder / PACKAGES_DIRNAME
    manifest['release'] = {
        'production_eligible': True, 'release_tag': release_tag, 'ineligible_reason': None,
    }
    problems = verify_bundle(manifest, packages)
    if problems:
        raise ReleaseError('; '.join(problems))
    run_twine_check(sorted(packages.iterdir()))
    with tempfile.TemporaryDirectory(dir=folder) as temporary:
        approved = Path(temporary) / MANIFEST_FILENAME
        approved.write_text(serialize_manifest(manifest), encoding='utf-8', newline='\n')
        approved.replace(path)
    print(f'  Verified the three tested wheels and source archive for {release_tag}.')
    return 0


def _build_command(args: argparse.Namespace) -> int:
    version = package_version()
    revision, dirty = git_candidate_state()
    if args.relay_from is not None:
        return _from_relay_source(args, revision)
    release_tag: str | None = args.release_tag

    _section('Candidate')
    print(f'  Version:   {version}')
    print(f'  Revision:  {revision}{" (dirty)" if dirty else ""}')
    print(f'  Tag:       {release_tag or "none (rehearsal)"}')
    require_production_candidate(version=version, release_tag=release_tag, dirty=dirty)
    if release_tag is not None:
        require_tag_matches_head(release_tag=release_tag, revision=revision)
        return _tag_verified_bundle(DEFAULT_OUTPUT_ROOT, revision, version, release_tag)

    _section('Declared package data')
    pyproject = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    require_declarations_cover_required_payload(pyproject)
    print('  pyproject still declares every required runtime asset.')

    _section('Build')
    import relay_distribution
    import relay_wheel

    if args.relay_wheel is not None:
        files = relay_wheel.verified_files(ROOT, args.relay_build, args.relay_sha256)
        rehearsal = relay_wheel.new_output(ROOT, args.relay_wheel)
        control = rehearsal / 'control'
        packages_dir = control / PACKAGES_DIRNAME
        packages_dir.mkdir(parents=True)
    elif args.relay_source is not None:
        packages_dir = relay_wheel.new_output(ROOT, args.relay_source) / PACKAGES_DIRNAME
        packages_dir.mkdir()
    else:
        packages_dir = reset_output_root()
    relay_inputs = relay_distribution.inputs(ROOT)
    relay_distribution.build(ROOT, packages_dir, relay_inputs)

    _section('Artifact pair')
    wheel_path, sdist_path = select_artifacts(packages_dir)
    print(f'  Wheel:  {wheel_path.name}')
    print(f'  Sdist:  {sdist_path.name}')
    wheel = read_wheel(wheel_path, version)
    sdist = read_sdist(sdist_path, version, relay_inputs=relay_inputs)

    _section('Version identity')
    require_version_identity(version=version, wheel=wheel, sdist=sdist)
    print(f'  Filenames, wheel METADATA, source root, and PKG-INFO all name {version}.')

    _section('Required payload')
    require_runtime_payload('wheel', wheel.runtime)
    require_runtime_payload('source archive', sdist.runtime)
    require_sdist_build_inputs(sdist)
    print(f'  Wheel runtime members:          {len(wheel.runtime)}')
    print(f'  Source-archive runtime members: {len(sdist.runtime)}')

    _section('Residue')
    require_clean_residue(wheel.residue)
    require_clean_residue(sdist.residue)
    for scan in (wheel.residue, sdist.residue):
        print(f'  {scan.target}: clean ({scan.text_members}/{scan.members} member(s) read as text)')

    _section('Package metadata')
    run_twine_check([wheel_path, sdist_path])

    _section('Runtime payload equivalence')
    compare_runtime_payloads(wheel, sdist)
    print(f'  {len(wheel.runtime)} runtime member(s) identical after normalization.')
    print(f'  Packaging-format members permitted to differ — wheel: {list(wheel.metadata_members)}')
    print(f'  Packaging-format members permitted to differ — sdist: {list(sdist.metadata_members)}')

    _section('Custody manifest')
    manifest = build_manifest(
        version=version,
        revision=revision,
        dirty=dirty,
        release_tag=release_tag,
        wheel=wheel,
        sdist=sdist,
    )
    manifest_path = packages_dir.parent / MANIFEST_FILENAME
    manifest_path.write_text(serialize_manifest(manifest), encoding='utf-8', newline='\n')
    print(f'  Manifest: {manifest_path.relative_to(ROOT) if manifest_path.is_relative_to(ROOT) else manifest_path}')
    print(f'  Wheel SHA-256: {wheel.sha256}')
    print(f'  Sdist SHA-256: {sdist.sha256}')
    print(f'  Runtime payload identity: {manifest["runtime_payload"]["identity"]}')

    _section('Bundle self-verification')
    problems = verify_bundle(manifest, packages_dir, relay=True)
    if problems:
        raise ReleaseError(
            'the emitted bundle failed its own verification: ' + '; '.join(problems)
        )
    print('  The emitted manifest verifies against the emitted bytes.')
    if args.relay_source is not None:
        print(f'  Relay manifest SHA-256: {_digest(manifest_path.read_bytes())}')
    if args.relay_wheel is not None:
        _platform_rehearsal(rehearsal, files, args.relay_sha256, manifest, wheel, version)

    _section('Result')
    print('  Reference build only. Publish only the verified three-platform release.')
    return 0


def _verify_command(args: argparse.Namespace) -> int:
    manifest_path = args.verify_manifest.resolve()
    if not manifest_path.is_file():
        raise ReleaseError(f'custody manifest not found: {manifest_path}')
    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        raise ReleaseError(f'custody manifest is not valid JSON: {exc}') from exc

    packages_dir = (args.packages_dir or manifest_path.parent / PACKAGES_DIRNAME).resolve()
    _section('Verify custody bundle')
    print(f'  Manifest: {manifest_path}')
    print(f'  Packages: {packages_dir}')

    problems = verify_bundle(manifest, packages_dir)
    if not problems and manifest['manifest_version'] != 2:
        problems.append('a release needs the three tested platform wheels and one source archive')
    if problems:
        print(f'\nFAIL: {len(problems)} custody problem(s):', file=sys.stderr)
        for problem in problems:
            print(f'  {problem}', file=sys.stderr)
        return 1

    release = manifest.get('release', {})
    print(f'  Version:  {manifest["package"]["version"]}')
    print(f'  Revision: {manifest["source"]["revision"]}')
    print(f'  Runtime payload: {manifest["runtime_payload"]["member_count"]} member(s), '
          f'identity {manifest["runtime_payload"]["identity"]}')
    if release.get('production_eligible'):
        print('  OK: these bytes match a structurally valid manifest that declares '
              f'production eligibility for {release.get("release_tag")}.')
    else:
        print('  OK: these bytes match a structurally valid manifest that declares this '
              f'bundle NOT production-eligible ({release.get("ineligible_reason")}).')
    print('  The manifest is unsigned and does not establish its own origin; independent '
          'manifest-digest custody belongs to the release receipt.')
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Prepare the shared source or verify a Daecore platform release.',
    )
    parser.add_argument(
        '--release-tag',
        default=None,
        help='Production release tag (vX.Y.Z). Requires an exact package-version '
             'match and a clean candidate tree. Omit for a local rehearsal.',
    )
    parser.add_argument(
        '--verify-manifest',
        type=Path,
        default=None,
        help='Verify an existing custody bundle against its manifest instead of building.',
    )
    parser.add_argument(
        '--packages-dir',
        type=Path,
        default=None,
        help=f'Package directory to verify (default: {PACKAGES_DIRNAME}/ beside the manifest).',
    )
    pilot = parser.add_argument_group('local platform wheel rehearsal')
    pilot.add_argument('--relay-source', type=Path, help='Create one shared source and reference bundle here.')
    pilot.add_argument('--relay-from', type=Path, help='Use the shared bundle from this directory.')
    pilot.add_argument('--relay-manifest-sha256', help='Manifest digest from the shared source job.')
    pilot.add_argument('--unpack-relay', type=Path, help='Extract the checked source into a fresh directory.')
    pilot.add_argument('--relay-wheel', type=Path, help='New folder outside the checkout for a local wheel and control.')
    pilot.add_argument('--relay-build', type=Path, help='Output directory from relay_artifact.py.')
    pilot.add_argument('--relay-sha256', help='Independent Relay build digest from the trusted build job.')
    args = parser.parse_args(argv)
    if args.release_tag is not None and (args.verify_manifest is not None or args.packages_dir is not None):
        parser.error('tag only the verified CI bundle in dist')
    inputs = (args.relay_wheel, args.relay_build, args.relay_sha256)
    if any(value is not None for value in inputs):
        if not all(inputs) or not _is_sha256(args.relay_sha256):
            parser.error('supply --relay-wheel, --relay-build and a valid --relay-sha256 together')
    if args.relay_from is not None or args.relay_manifest_sha256 is not None or args.unpack_relay is not None:
        if not args.relay_from or not _is_sha256(args.relay_manifest_sha256):
            parser.error('supply --relay-from and --relay-manifest-sha256 together')
        if bool(args.unpack_relay) == bool(args.relay_wheel):
            parser.error('use shared source for either --unpack-relay or --relay-wheel')
    if args.relay_source and (args.relay_from or args.relay_wheel):
        parser.error('build the shared source separately')
    if args.relay_source or args.relay_from or args.relay_wheel:
        if any(value is not None for value in (args.verify_manifest, args.packages_dir, args.release_tag)):
            parser.error('a Relay rehearsal cannot publish or verify another bundle')
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.verify_manifest is not None:
            return _verify_command(args)
        return _build_command(args)
    except (ReleaseError, residue.ArchiveError, ValueError) as exc:
        print(f'\nERROR: {exc}', file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as exc:
        print(f'\nERROR: {" ".join(exc.cmd)} failed with exit code {exc.returncode}', file=sys.stderr)
        return 1
    except (zipfile.BadZipFile, tarfile.TarError, OSError) as exc:
        # A malformed archive or unreadable path is a custody failure, not a
        # crash: the release boundary reports it and stops.
        print(f'\nERROR: unreadable release input: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
