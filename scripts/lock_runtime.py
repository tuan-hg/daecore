#!/usr/bin/env python3
"""Compile the locked lists a release installs its runtime from.

The managed runtime runs on one exact Python, named in ``_release/python-version``. Its
dependencies are the ``runtime`` group in ``pyproject.toml``, and this script compiles them
into hashed lists under ``src/daecore/_release``:

- ``runtime.lock``: every third-party package, for every platform.
- ``overlay-<mode>.lock``: what one accelerator mode adds, at the base list's versions.
- ``overlay-cuda.records``: for each large NVIDIA package that a runtime uses only in part,
  the digest of the package's own list of files. An install can then fetch and check single files.
- ``overlay-<mode>.sizes``: how much a mode's packages download on each platform, which setup
  says before it starts.
- ``tools.lock``: the uv that builds the runtime.
- ``handover.lock``: what the rest of an install imports before a runtime exists. Its
  entries are copied from ``runtime.lock``, so the two can never name different files.
- ``core.lock``: the compiled core, which is on no index until release day, so it is
  written from wheels already built, with ``--core-wheels <folder>``.

A run keeps every version the lists already pin while the inputs still allow it, so adding
one package moves no other. ``--upgrade-package NAME`` moves one package, such as one with a
security notice, and ``--upgrade`` picks the newest of everything.

One list serves every platform, so a version with wheels for only some of them would
break the others. ``--check-platforms`` asks uv to resolve each list binary-only for each
supported platform, without installing anything.

Usage:
    python scripts/lock_runtime.py [--upgrade | --upgrade-package NAME ...]
    python scripts/lock_runtime.py --core-wheels <folder> [--require-all-platforms]
    python scripts/lock_runtime.py --check
    python scripts/lock_runtime.py --check-platforms
    python scripts/lock_runtime.py --core-state
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import os
import re
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RELEASE = ROOT / 'src' / 'daecore' / '_release'
PYTHON_VERSION = RELEASE / 'python-version'
RUNTIME_LOCK = RELEASE / 'runtime.lock'
TOOLS_LOCK = RELEASE / 'tools.lock'
HANDOVER_LOCK = RELEASE / 'handover.lock'
CORE_LOCK = RELEASE / 'core.lock'
CUDA_LOCK = RELEASE / 'overlay-cuda.lock'
CORE = 'daecore-core'
#: Third-party packages ``release_install`` and what it imports need; pywin32 on Windows only.
HANDOVER_PACKAGES = ('packaging', 'psutil', 'pywin32')
#: One wheel per supported platform, by what its filename's platform tag starts with.
CORE_PLATFORMS = ('manylinux', 'win_amd64', 'macosx')


def _release_platforms():
    """The release's own platform table, which its install code refuses every other platform by.

    It lives in ``_handover.py``, which uses the standard library alone, so it loads without the package.
    """
    spec = importlib.util.spec_from_file_location('_lock_handover', ROOT / 'src' / 'daecore' / '_handover.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_RELEASE = _release_platforms()
#: The lists each supported platform installs beyond the base two, by uv's name for the platform.
OVERLAYS = {
    'x86_64-pc-windows-msvc': ('overlay-cuda.lock', 'overlay-vulkan.lock'),
    'x86_64-unknown-linux-gnu': ('overlay-cuda.lock', 'overlay-vulkan.lock'),
    'aarch64-apple-darwin': ('overlay-metal.lock',),
}
#: What Python calls each platform that installs the CUDA overlay.
_PYTHON_NAMES = {'x86_64-pc-windows-msvc': 'win32', 'x86_64-unknown-linux-gnu': 'linux'}
_SYSTEMS = {**_PYTHON_NAMES, 'aarch64-apple-darwin': 'darwin'}
#: Every platform the release supports, each with its lists; a platform without lists is refused at import.
PLATFORMS = {name: OVERLAYS[name] for name in _RELEASE.PLATFORMS}
if set(OVERLAYS) != set(PLATFORMS):
    raise RuntimeError('OVERLAYS must name exactly the platforms in src/daecore/_handover.py')
#: The oldest macOS Daecore supports; uv assumes an older one that ONNX Runtime has left.
MACOS_FLOOR = '.'.join(map(str, _RELEASE.MACOS_FLOOR))
#: Versions a mode's overlay must avoid, so one list stays installable on every platform.
OVERLAY_CONSTRAINTS = {
    # NVIDIA ships 12.9.3 for Linux only.
    'cuda': ('nvidia-cublas-cu12<12.9.3',),
}
_REQUIREMENT = re.compile(r'^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?==([^\s;\\]+)', re.MULTILINE)


class LockError(RuntimeError):
    """A locked list cannot be produced or does not match its inputs."""


def normalized(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name).lower()


def requirement_name(raw: str) -> str:
    match = re.match(r'\s*([A-Za-z0-9][A-Za-z0-9._-]*)', raw)
    if match is None:
        raise LockError(f'unreadable requirement: {raw!r}')
    return normalized(match[1])


def runtime_group(root: Path = ROOT) -> list[str]:
    return tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))['dependency-groups']['runtime']


def core_requirement(root: Path = ROOT) -> str:
    """The one exact core version the runtime group pins."""
    pins = [raw for raw in runtime_group(root) if requirement_name(raw) == CORE]
    if len(pins) != 1 or not re.fullmatch(r'daecore-core==\d+\.\d+\.\d+(?:rc\d+)?', pins[0].strip()):
        raise LockError(f'the runtime group must pin {CORE} to one exact version')
    return pins[0].strip()


def source_core_requirement(root: Path = ROOT) -> str:
    """The wheel version built from the checkout, independent of the app's runtime group."""
    from release_run import core_python_version

    version = tomllib.loads((root / 'core' / 'Cargo.toml').read_text(encoding='utf-8'))['package']['version']
    return f'{CORE}=={core_python_version(version)}'


def source_runtime_group(root: Path = ROOT) -> list[str]:
    """Requirements for tests that install the checkout's own Core."""
    pin = core_requirement(root)
    return [source_core_requirement(root) if raw.strip() == pin else raw for raw in runtime_group(root)]


def locked_versions(text: str) -> dict[str, str]:
    """What a locked list pins, by normalized name."""
    return {normalized(name): version for name, version in _REQUIREMENT.findall(text)}


def locked_subset(text: str, packages: tuple[str, ...], label: str) -> str:
    """Keep complete entries, including hashes and environment markers."""
    entries = re.split(r'\n(?=\S)', text.rstrip('\n'))
    chosen = [entry for entry in entries if requirement_name(entry) in packages]
    missing = set(packages) - {requirement_name(entry) for entry in chosen}
    if missing:
        raise LockError(f'the {label} list must carry {", ".join(sorted(missing))}')
    return '\n'.join(chosen) + '\n'


def handover_list(runtime: str) -> str:
    """``handover.lock``: the entries for its packages, exactly as ``runtime`` has them."""
    return locked_subset(runtime, HANDOVER_PACKAGES, 'runtime')


def compile_list(inputs: list[str], *, python_version: str, previous: Path | None,
             constraints: Path | None = None, move: Sequence[str] = ()) -> str:
    """One ``uv pip compile`` of ``inputs``, as plain text with no machine-specific header.

    uv keeps each version ``previous`` pins while ``inputs`` still allow it, except for the packages in ``move``.
    """
    with tempfile.TemporaryDirectory(prefix='daecore-lock-') as directory:
        source = Path(directory) / 'requirements.in'
        source.write_text('\n'.join(inputs) + '\n', encoding='utf-8')
        output = Path(directory) / 'requirements.txt'
        if previous is not None and previous.is_file():
            output.write_bytes(previous.read_bytes())
        command = [
            sys.executable, '-m', 'uv', 'pip', 'compile', '--no-config', str(source), '--universal',
            '--generate-hashes', '--python-version', python_version, '--no-header', '--no-annotate', '--quiet',
            '--output-file', str(output),
            *(['--constraint', str(constraints)] if constraints is not None else []),
            *(argument for name in move for argument in ('--upgrade-package', name)),
        ]
        done = subprocess.run(command, capture_output=True, text=True, encoding='utf-8', cwd=directory, check=False)
        if done.returncode:
            raise LockError(f'uv could not compile the list: {done.stderr.strip()}')
        return output.read_text(encoding='utf-8')


def overlay_requirements() -> dict[str, tuple[str, ...]]:
    """Each accelerator mode's packages beyond the base list, in install order."""
    sys.path.insert(0, str(ROOT / 'src'))
    from daecore.runtime_contracts import runtime_install_plan, runtime_modes

    plans = {mode: runtime_install_plan(mode).install_requirements[1:] for mode in runtime_modes()}
    return {mode: requirements for mode, requirements in plans.items() if requirements}


def compiled_lists(python_version: str, *, upgrade: bool = False, move: Sequence[str] = ()) -> dict[Path, str]:
    """Every list that follows from the inputs; ``core.lock`` follows from built wheels instead.

    Each keeps the versions its current list pins, unless ``upgrade`` or the package is in ``move``.
    """
    def kept(path: Path) -> Path | None:
        return None if upgrade else path

    _require_pinned(move)
    third_party = [raw for raw in runtime_group() if requirement_name(raw) != CORE]
    runtime = compile_list(third_party, python_version=python_version, previous=kept(RUNTIME_LOCK), move=move)
    pinned = locked_versions(runtime)
    if 'uv' not in pinned:
        raise LockError('the runtime list must carry uv')
    lists = {
        RUNTIME_LOCK: runtime,
        TOOLS_LOCK: compile_list([f'uv=={pinned["uv"]}'], python_version=python_version, previous=kept(TOOLS_LOCK)),
        HANDOVER_LOCK: handover_list(runtime),
    }
    with tempfile.TemporaryDirectory(prefix='daecore-lock-') as directory:
        for mode, requirements in overlay_requirements().items():
            constraints = Path(directory) / f'{mode}.txt'
            constraints.write_text(
                ''.join(f'{name}=={version}\n' for name, version in pinned.items())
                + ''.join(f'{line}\n' for line in OVERLAY_CONSTRAINTS.get(mode, ())),
                encoding='utf-8',
            )
            overlay = RELEASE / f'overlay-{mode}.lock'
            lists[overlay] = compile_list(
                list(requirements), python_version=python_version, previous=kept(overlay), constraints=constraints,
                move=move,
            )
    return lists


def _require_pinned(packages: Sequence[str]) -> None:
    """uv ignores a name it does not find, so a misspelled package would look like one with nothing newer."""
    listed = {name for path in (RUNTIME_LOCK, *RELEASE.glob('overlay-*.lock'))
              for name in locked_versions(path.read_text(encoding='utf-8'))}
    if unknown := sorted({normalized(name) for name in packages} - listed):
        raise LockError(f'no runtime list pins {", ".join(unknown)}')


def partly_used(overlay: Path, platform: str) -> dict[str, str]:
    """The packages in ``overlay`` that a runtime on ``platform`` takes only some files from, with their versions."""
    sys.path.insert(0, str(ROOT / 'src'))
    from daecore.runtime_contracts import unused_package_files

    unused = unused_package_files(platform=_PYTHON_NAMES[platform])
    locked = locked_versions(overlay.read_text(encoding='utf-8'))
    # The base list's packages are small, so they are downloaded whole.
    base = locked_versions(RUNTIME_LOCK.read_text(encoding='utf-8'))
    return {name: version for name, version in sorted(locked.items()) if name in unused and name not in base}


def overlay_records(overlay: Path, python_version: str) -> str:
    """The digest of RECORD, a package's own list of files, for each package a runtime takes only some files from.

    An install then checks single files against that list. It is read from the index without downloading the package.
    """
    lines = []
    for platform in _PYTHON_NAMES:
        for name, address in _addresses(overlay, partly_used(overlay, platform), platform, python_version).items():
            lines.append(f'{_record_digest(name, address)}  {address.rpartition("/")[2]}\n')
    return ''.join(lines)


def overlay_sizes(overlay: Path, python_version: str) -> str:
    """The bytes ``overlay`` downloads on each platform. Packages of the base list are there before it."""
    base = locked_versions(RUNTIME_LOCK.read_text(encoding='utf-8'))
    added = {name: version for name, version in locked_versions(overlay.read_text(encoding='utf-8')).items()
             if base.get(name) != version}
    lines = []
    for platform in (name for name, overlays in OVERLAYS.items() if overlay.name in overlays):
        in_part = partly_used(overlay, platform) if platform in _PYTHON_NAMES else {}
        wheels = _wheels(overlay, added, platform, python_version)
        if unsized := [name for name, wheel in wheels.items() if name not in in_part and 'size' not in wheel]:
            raise LockError(f'the index gives no size for {unsized[0]}')
        total = sum(_used_bytes(name, wheel['url'], platform) if name in in_part else wheel['size']
                    for name, wheel in wheels.items())
        lines.append(f'{total}  {_SYSTEMS[platform]}\n')
    return ''.join(lines)


def _used_bytes(name: str, address: str, platform: str) -> int:
    """What an install fetches of a package it uses only in part: the files it keeps, as they are packed."""
    from daecore.partial_packages import Package, open_archive
    from daecore.runtime_contracts import unused_package_files

    package = Package(address.rpartition('/')[2], '', unused_package_files(platform=_PYTHON_NAMES[platform])[name])
    _remote, archive = open_archive(address)
    with archive:
        return sum(member.compress_size for member in archive.infolist() if not package.leaves_out(member.filename))


def _addresses(overlay: Path, packages: dict[str, str], platform: str, python_version: str) -> dict[str, str]:
    return {name: wheel['url'] for name, wheel in _wheels(overlay, packages, platform, python_version).items()}


def _wheels(overlay: Path, packages: dict[str, str], platform: str, python_version: str) -> dict[str, dict]:
    """The one wheel of each package that ``platform`` installs, as the index describes it."""
    with tempfile.TemporaryDirectory(prefix='daecore-lock-') as directory:
        wanted = Path(directory) / 'wanted.txt'
        wanted.write_text(locked_subset(overlay.read_text(encoding='utf-8'), tuple(packages), overlay.name),
                          encoding='utf-8')
        done = subprocess.run(
            [sys.executable, '-m', 'uv', 'pip', 'compile', '--no-config', '--quiet', '--no-deps', '--no-header',
             '--format', 'pylock.toml', '--python-platform', platform, '--python-version', python_version, str(wanted)],
            capture_output=True, text=True, encoding='utf-8', cwd=directory, check=False,
            env={**os.environ, 'MACOSX_DEPLOYMENT_TARGET': MACOS_FLOOR})
    if done.returncode:
        raise LockError(f'uv could not find the packages of {overlay.name}: {done.stderr.strip()}')
    return {package['name']: package['wheels'][0] for package in tomllib.loads(done.stdout)['packages']}


def _record_digest(name: str, address: str) -> str:
    from daecore.partial_packages import open_archive

    _remote, archive = open_archive(address)
    with archive:
        listing = next(member for member in archive.namelist() if member.endswith('.dist-info/RECORD'))
        text = archive.read(listing)
        listed = {row[0] for row in csv.reader(text.decode('utf-8').splitlines()) if row[1].startswith('sha256=')}
        if unlisted := set(archive.namelist()) - listed - {listing}:
            raise LockError(f'{name} does not list a digest for {sorted(unlisted)[0]}')
    return hashlib.sha256(text).hexdigest()


def record_problems(overlay: Path) -> list[str]:
    """Why the pinned lists of files do not fit ``overlay``; empty when they do."""
    pinned = [tuple(line.split()[1].split('-')[:2])
              for line in overlay.with_suffix('.records').read_text(encoding='utf-8').splitlines()]
    used = [(name.replace('-', '_'), version) for platform in _PYTHON_NAMES
            for name, version in partly_used(overlay, platform).items()]
    return [] if pinned == used else [f'{overlay.stem}.records no longer matches {overlay.name}']


def problems_with_lock(runtime: str, group: list[str]) -> list[str]:
    """Why ``runtime`` no longer satisfies the runtime group; empty when it does."""
    pinned = locked_versions(runtime)
    problems = (_requirement_problem(raw, pinned) for raw in group if requirement_name(raw) != CORE)
    return [problem for problem in problems if problem is not None]


def _requirement_problem(raw: str, pinned: dict[str, str]) -> str | None:
    from packaging.requirements import Requirement

    requirement = Requirement(raw)
    name = normalized(requirement.name)
    if name in pinned:
        fits = requirement.specifier.contains(pinned[name], prereleases=True)
        return None if fits else f'{name} {pinned[name]} no longer satisfies {requirement.specifier}'
    needed = requirement.marker is None or requirement.marker.evaluate({'sys_platform': 'win32'})
    return f'{name} is missing from the lock' if needed else None


def core_lock_text(wheels: list[Path], requirement: str, *, require_all_platforms: bool) -> str:
    """``core.lock`` for exactly these built wheels."""
    wheels = sorted(wheels, key=lambda path: path.name)
    found = {platform for wheel in wheels for platform in _wheel_platforms(wheel, requirement)}
    missing = [platform for platform in CORE_PLATFORMS if platform not in found]
    if not wheels or (require_all_platforms and missing):
        raise LockError(f'{CORE} wheels are missing for: {", ".join(missing) or "every platform"}')
    hashes = [f'--hash=sha256:{hashlib.sha256(wheel.read_bytes()).hexdigest()}' for wheel in wheels]
    return ' \\\n    '.join([requirement, *hashes]) + '\n'


def _wheel_platforms(wheel: Path, requirement: str) -> list[str]:
    version = requirement.split('==', 1)[1].strip()
    pieces = wheel.name.removesuffix('.whl').split('-')
    if len(pieces) != 5 or normalized(pieces[0]) != CORE or pieces[1] != version:
        raise LockError(f'{wheel.name} is not the {requirement} wheel')
    return [platform for platform in CORE_PLATFORMS if pieces[4].startswith(platform)]


def core_lock_problems(text: str, requirement: str, *, require_hashes: bool) -> list[str]:
    """Why ``text`` is not the core lock this tree must carry; empty when it is."""
    parts = text.replace('\\\n', ' ').split()
    if not parts or parts[0] != requirement:
        return [f'core.lock does not pin {requirement}']
    hashes = parts[1:]
    count = len(hashes)
    if require_hashes and count != len(CORE_PLATFORMS):
        return [f'core.lock names {count} wheels, not one for each of {len(CORE_PLATFORMS)} platforms']
    if len(set(hashes)) != count or any(not re.fullmatch(r'--hash=sha256:[0-9a-f]{64}', h) for h in hashes):
        return ['core.lock needs a distinct SHA-256 hash for each platform wheel']
    return []


def core_build_inputs(root: Path = ROOT) -> list[str]:
    """The files a core wheel is built from, as repository paths; one ending in ``/`` names a folder.

    ``core/pyproject.toml`` owns the list, and the core's build backend builds from exactly these files.
    """
    core = tomllib.loads((root / 'core' / 'pyproject.toml').read_text(encoding='utf-8'))
    return [f'core/{entry}' for entry in core['tool']['daecore-core']['build-inputs']]


def core_tag(root: Path = ROOT) -> str:
    """Compare the checkout to the app's pin, even after the crate version advances."""
    version = re.sub(r'rc(\d+)$', r'-rc.\1', core_requirement(root).split('==')[1])
    return f'core-v{version}'


def _git(root: Path, *arguments: str) -> subprocess.CompletedProcess:
    # A rebase step can point git at a different repository.
    environment = {name: value for name, value in os.environ.items()
                   if name not in ('GIT_DIR', 'GIT_WORK_TREE', 'GIT_INDEX_FILE')}
    return subprocess.run(['git', '-C', str(root), *arguments], capture_output=True, text=True,
                          encoding='utf-8', env=environment, check=False)


def require_core_tag(root: Path = ROOT) -> str:
    """Require the tag for the app's pin, regardless of what this checkout builds."""
    tag = core_tag(root)
    if _git(root, 'rev-parse', '--verify', '--quiet', f'refs/tags/{tag}^{{commit}}').returncode != 0:
        raise LockError(f'core.lock has hashes, but the tag {tag} is not in this clone; fetch the tags')
    return tag


def core_state(root: Path = ROOT) -> tuple[str, list[str]]:
    """Identify which Core source needs compatibility tests alongside the app.

    ``pin-only``  the lock has no hash: a core release is being prepared, and only a core
                  built from the tree exists;
    ``locked``    the lock has its hashes, and no core build input differs from the core's
                  release tag: the locked wheels are this tree's core;
    ``changed``   the app still uses the pinned wheels. Test these changed inputs separately.

    A hashed lock is written from a core pre-release, so its tag exists; a clone that lacks
    it has not fetched the tags, which is an error and not a state.
    """
    text = CORE_LOCK.read_text(encoding='utf-8')
    requirement = core_requirement(root)
    # A local test can write a lock for just its platform. CI must never
    # mistake that partial set for a release or fall back to a source build.
    pin_only = text.strip() == requirement
    problems = core_lock_problems(text, requirement, require_hashes=not pin_only)
    if problems:
        raise LockError(problems[0])
    if pin_only:
        if requirement != source_core_requirement(root):
            raise LockError('a pin without wheel hashes must match the Core built from source')
        return 'pin-only', []
    changed = _changed_core_inputs(root, require_core_tag(root))
    return ('changed', changed) if changed else ('locked', [])


def _changed_core_inputs(root: Path, tag: str) -> list[str]:
    inputs = core_build_inputs(root)
    tracked = _git(root, 'diff', '--name-only', f'refs/tags/{tag}', '--', *inputs)
    untracked = _git(root, 'ls-files', '--others', '--exclude-standard', '--', *inputs)
    for result in (tracked, untracked):
        if result.returncode != 0:
            raise LockError(f'git could not compare the core with {tag}: {result.stderr.strip()}')
    return sorted({line for result in (tracked, untracked) for line in result.stdout.splitlines() if line})


def platform_problems(python_version: str) -> list[str]:
    """Each list a platform cannot install from binary wheels alone; empty when all can."""
    problems = []
    with tempfile.TemporaryDirectory(prefix='daecore-lock-') as directory:
        for platform, overlays in PLATFORMS.items():
            for name in ('runtime.lock', 'tools.lock', *overlays):
                done = subprocess.run(
                    [sys.executable, '-m', 'uv', 'pip', 'install', '--no-config', '--dry-run', '--no-deps',
                     '--python', sys.executable, '--python-platform', platform, '--python-version', python_version,
                     '--require-hashes', '--only-binary', ':all:', '--target', directory, '-r', str(RELEASE / name)],
                    capture_output=True, text=True, encoding='utf-8', cwd=directory, check=False,
                    env={**os.environ, 'MACOSX_DEPLOYMENT_TARGET': MACOS_FLOOR},
                )
                if done.returncode:
                    cause = next((line.strip() for line in done.stderr.splitlines() if 'cause:' in line), done.stderr[-200:])
                    problems.append(f'{platform} {name}: {cause}')
    return problems


def _write(path: Path, text: str) -> None:
    path.write_bytes(text.encode('utf-8'))


def _report(problems: list[str]) -> int:
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


def _lock_problems(requirement: str) -> list[str]:
    runtime = RUNTIME_LOCK.read_text(encoding='utf-8')
    problems = problems_with_lock(runtime, runtime_group())
    problems += core_lock_problems(CORE_LOCK.read_text(encoding='utf-8'), requirement, require_hashes=False)
    if HANDOVER_LOCK.read_text(encoding='utf-8') != handover_list(runtime):
        problems.append('handover.lock no longer matches runtime.lock')
    return problems + record_problems(CUDA_LOCK)


def _index_lists(python_version: str) -> dict[Path, str]:
    """What the index says about the overlays, which the lists above it do not hold."""
    overlays = sorted({RELEASE / name for overlays in OVERLAYS.values() for name in overlays})
    return {CUDA_LOCK.with_suffix('.records'): overlay_records(CUDA_LOCK, python_version),
            **{overlay.with_suffix('.sizes'): overlay_sizes(overlay, python_version) for overlay in overlays}}


def _index_problems(python_version: str) -> list[str]:
    changed = [f'the index serves other files than {path.name}'
               for path, served in _index_lists(python_version).items() if served != path.read_text(encoding='utf-8')]
    return platform_problems(python_version) + changed


def _print_core_state() -> int:
    state, changed = core_state()
    print(state)
    for path in changed:
        print(f'differs from {core_tag()}: {path}', file=sys.stderr)
    return 0


def _write_lists(python_version: str, requirement: str, *, upgrade: bool, move: Sequence[str]) -> int:
    for path, text in compiled_lists(python_version, upgrade=upgrade, move=move).items():
        _write(path, text)
    for path, text in _index_lists(python_version).items():
        _write(path, text)
    if not CORE_LOCK.exists():
        _write(CORE_LOCK, requirement + '\n')
    return 0


def _run(args: argparse.Namespace) -> int:
    requirement = core_requirement()
    if args.core_wheels is not None:
        wheels = sorted(args.core_wheels.glob('daecore_core-*.whl'))
        _write(CORE_LOCK, core_lock_text(wheels, requirement, require_all_platforms=args.require_all_platforms))
        return 0
    if args.core_state:
        return _print_core_state()
    if args.check:
        return _report(_lock_problems(requirement))
    python_version = PYTHON_VERSION.read_text(encoding='utf-8').strip()
    if args.check_platforms:
        return _report(_index_problems(python_version))
    return _write_lists(python_version, requirement, upgrade=args.upgrade, move=args.upgrade_package)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--check', action='store_true', help='Refuse a lock that no longer satisfies pyproject.toml.')
    parser.add_argument('--check-platforms', action='store_true', help='Refuse a list some platform cannot install.')
    parser.add_argument('--core-wheels', type=Path, help='Write core.lock from the wheels in this folder.')
    parser.add_argument('--require-all-platforms', action='store_true', help='Refuse a core lock missing a platform.')
    parser.add_argument('--core-state', action='store_true',
                        help='Print whether this tree\'s core is the one core.lock names: pin-only, locked or changed.')
    newer = parser.add_mutually_exclusive_group()
    newer.add_argument('--upgrade', action='store_true', help='Pick the newest versions, not the locked ones.')
    newer.add_argument('--upgrade-package', action='append', default=[], metavar='NAME',
                       help='Pick the newest version of this package only; repeatable.')
    try:
        return _run(parser.parse_args(argv))
    except LockError as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
