"""Check the core's release files: on every push, and before a publishing job gets credentials.

    check_release.py DIRECTORY --tag core-v<version>   the complete set, and that the tag names it
    check_release.py DIRECTORY                         the complete set a push built, before any tag
    check_release.py DIRECTORY --source-only           the one source archive, before any wheel
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tomllib
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from archive_safety import bounded_tar, bounded_zip, read_member  # noqa: E402

PLATFORMS = ('manylinux', 'win_amd64', 'macosx_arm64')
PYTHONS = ('cp314',)
MAX_INFO_BYTES = 1024 * 1024
# Build inputs named one by one; the Rust and Python sources are found by their folders.
SOURCE_FILES = ('Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml', 'pyproject.toml', 'build-tools.lock',
                'LICENSE', 'NOTICE', 'PYPI.md')


def python_version(cargo_version: str) -> str:
    """The version a wheel carries for a crate version: `0.3.0-rc.1` becomes `0.3.0rc1`."""
    return re.sub(r'-rc\.?(\d+)$', r'rc\1', cargo_version)


def _require(holds: bool, problem: str) -> None:
    if not holds:
        raise ValueError(problem)


def check(directory: Path, version: str) -> None:
    expected = {(python, platform) for python in PYTHONS for platform in PLATFORMS}
    found = set()
    for path in sorted(directory.glob('*.whl')):
        with bounded_zip(path) as archive:
            names = archive.namelist()
            _require(len(names) == len(set(names)) and archive.testzip() is None,
                     f'wheel has duplicate or damaged members: {path.name}')
            identity = _wheel_identity(path, archive, version)
            _require(identity in expected - found, f'unexpected or repeated wheel platform: {path.name}')
            found.add(identity)
            _check_wheel_contents(path, names)
    sources = sorted(directory.glob('*.tar.gz'))
    _require(found == expected and len(sources) == 1,
             f'release needs all {len(expected)} platform wheels and one source archive; missing={sorted(expected-found)}')
    check_source(sources[0], version)


def _wheel_identity(path: Path, archive, version: str) -> tuple[str, str]:
    """The Python and platform of a wheel, once its name, metadata and tags agree."""
    info = _wheel_metadata(archive, 'METADATA', f'wheel metadata is ambiguous: {path.name}')
    _require((info['Name'], info['Version']) == ('daecore-core', version),
             f'wheel identity differs from the release: {path.name}')
    pieces = path.stem.split('-')
    _require(pieces[:2] == ['daecore_core', version] and len(pieces) == 5,
             f'wheel filename differs from its metadata: {path.name}')
    python, abi, platform = pieces[2:]
    _require(abi == python, 'the bundled SQLCipher driver requires a CPython-specific wheel')
    info = _wheel_metadata(archive, 'WHEEL', f'wheel tags are missing or ambiguous: {path.name}')
    _require(set(info.get_all('Tag', [])) == {f'{python}-{abi}-{tag}' for tag in platform.split('.')},
             f'wheel tags differ from its filename: {path.name}')
    return python, _platform_family(platform)


def _wheel_metadata(archive, kind: str, ambiguous: str):
    members = [name for name in archive.namelist() if name.endswith(f'.dist-info/{kind}')]
    if len(members) != 1:
        raise ValueError(ambiguous)
    entry = archive.getinfo(members[0])
    if entry.file_size > MAX_INFO_BYTES:
        raise ValueError('wheel metadata exceeds its byte budget')
    with archive.open(entry) as stream:
        return BytesParser().parsebytes(read_member(stream, entry.file_size))


def _platform_family(platform: str) -> str:
    """A platform tag without the system version it was built for."""
    if platform.startswith('manylinux') and platform.endswith('x86_64'):
        return 'manylinux'
    return re.sub(r'^macosx_\d+_\d+_arm64$', 'macosx_arm64', platform)


def _check_wheel_contents(path: Path, names: list[str]) -> None:
    for component in ('daecore_core/_native', 'daecore_core/sqlcipher/_sqlite3'):
        _require(sum(bool(re.fullmatch(component + r'(\..*)?\.(pyd|so)', name)) for name in names) == 1,
                 f'wheel is missing one of its two native components: {path.name}')
    required = {'daecore_core/sqlcipher/dbapi2.py', 'daecore_core/licenses/attribution.json'}
    _require(required.issubset(names) and any(name.endswith('/licenses/NOTICE') for name in names),
             f'wheel is missing its wrapper or license notices: {path.name}')


def check_source(source: Path, version: str) -> None:
    """Validate a produced source archive against this exact build inventory."""
    folder = f'daecore_core-{version}'
    if source.name != f'{folder}.tar.gz':
        raise ValueError('source archive name differs from the release')
    required = {f'{folder}/{path.relative_to(ROOT).as_posix()}': path for path in _build_inputs()}
    # Tracked files the build may carry into the archive; each must match this tree when present.
    optional = {f'{folder}/{name}': ROOT / name for name in ('.gitignore', 'CHANGELOG.md') if (ROOT / name).is_file()}
    names = _check_source_members(source, required | optional, f'{folder}/PKG-INFO', version)
    if missing := required.keys() - names:
        raise ValueError(f'source archive is missing a build input: {sorted(missing)[0]}')


def _build_inputs() -> list[Path]:
    return [*(ROOT / name for name in SOURCE_FILES), *ROOT.glob('*.py'),
            *(ROOT / 'src').rglob('*.rs'), *(ROOT / 'python').rglob('*.py')]


def _check_source_members(source: Path, inputs: dict[str, Path], metadata: str, version: str) -> set[str]:
    """The names in the archive, once each one is a known file with this tree's content."""
    directories = {str(parent) for name in (*inputs, metadata) for parent in PurePosixPath(name).parents} - {'.'}
    names = set()
    with bounded_tar(source) as archive:
        for member in archive:
            name = member.name.rstrip('/') if member.isdir() else member.name
            _require(name not in names, 'source archive has duplicate members')
            names.add(name)
            if member.isdir() and name in directories:
                continue
            _require(member.isfile() and name in {*inputs, metadata}, f'unexpected source archive member: {name}')
            if name == metadata:
                _check_source_metadata(archive, member, version)
            else:
                _check_source_file(archive, member, inputs[name])
    return names


def _check_source_metadata(archive, member, version: str) -> None:
    if member.size > MAX_INFO_BYTES:
        raise ValueError('source archive metadata exceeds its byte budget')
    with archive.extractfile(member) as stream:
        info = BytesParser().parsebytes(read_member(stream, member.size))
    if info.get_all('Name') != ['daecore-core'] or info.get_all('Version') != [version]:
        raise ValueError('source archive metadata differs from the release')


def _check_source_file(archive, member, path: Path) -> None:
    matches = member.size == path.stat().st_size
    if matches:
        with archive.extractfile(member) as stream:
            matches = read_member(stream, member.size) == path.read_bytes()
    if not matches:
        raise ValueError(f'source archive differs from this release: {member.name}')


def check_source_only(directory: Path, version: str) -> None:
    """Validate the one source archive in ``directory``, before any wheel exists."""
    sources = sorted(directory.glob('*.tar.gz'))
    if len(sources) != 1:
        raise ValueError(f'expected one source archive, found {len(sources)}')
    check_source(sources[0], version)


def _revision(ref: str) -> str:
    return subprocess.check_output(['git', 'rev-parse', '--verify', f'{ref}^{{commit}}'], cwd=ROOT, text=True).strip()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('directory', type=Path)
    parser.add_argument('--tag', help='the release tag: it must name this version and the checked-out commit')
    parser.add_argument('--source-only', action='store_true', help='check only the one source archive')
    args = parser.parse_args(argv)
    version = tomllib.loads((ROOT / 'Cargo.toml').read_text())['package']['version']
    if args.tag is not None:
        if args.tag != f'core-v{version}':
            parser.error('release tag differs from Cargo.toml')
        if _revision(args.tag) != _revision('HEAD'):
            parser.error('release tag does not identify the checked-out source')
    if args.source_only:
        check_source_only(args.directory, python_version(version))
        print('The core source archive passed.')
    else:
        check(args.directory, python_version(version))
        print('All native release artifacts passed.')


if __name__ == '__main__':
    main()
