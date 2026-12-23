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
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from archive_safety import bounded_tar, bounded_zip, read_member  # noqa: E402

PLATFORMS = ('manylinux', 'win_amd64', 'macosx_arm64')
PYTHONS = ('cp314',)


def python_version(cargo_version: str) -> str:
    """The version a wheel carries for a crate version: `0.3.0-rc.1` becomes `0.3.0rc1`."""
    return re.sub(r'-rc\.?(\d+)$', r'rc\1', cargo_version)


def check(directory: Path, version: str) -> None:
    wheels = sorted(directory.glob('*.whl'))
    sources = sorted(directory.glob('*.tar.gz'))
    expected = {(python, platform) for python in PYTHONS for platform in PLATFORMS}
    found = set()
    for path in wheels:
        with bounded_zip(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or archive.testzip() is not None:
                raise ValueError(f'wheel has duplicate or damaged members: {path.name}')
            metadata = [name for name in names if name.endswith('.dist-info/METADATA')]
            if len(metadata) != 1:
                raise ValueError(f'wheel metadata is ambiguous: {path.name}')
            entry = archive.getinfo(metadata[0])
            if entry.file_size > 1024 * 1024:
                raise ValueError('wheel metadata exceeds its byte budget')
            with archive.open(entry) as stream:
                info = BytesParser().parsebytes(read_member(stream, entry.file_size))
            if info['Name'] != 'daecore-core' or info['Version'] != version:
                raise ValueError(f'wheel identity differs from the release: {path.name}')
            pieces = path.name.split('-')
            if pieces[:2] != ['daecore_core', version] or len(pieces) != 5:
                raise ValueError(f'wheel filename differs from its metadata: {path.name}')
            python, abi, platform = pieces[2:]
            if abi != python:
                raise ValueError('the bundled SQLCipher driver requires a CPython-specific wheel')
            wheel_metadata = [name for name in names if name.endswith('.dist-info/WHEEL')]
            if len(wheel_metadata) != 1:
                raise ValueError(f'wheel tags are missing or ambiguous: {path.name}')
            entry = archive.getinfo(wheel_metadata[0])
            if entry.file_size > 1024 * 1024:
                raise ValueError('wheel metadata exceeds its byte budget')
            with archive.open(entry) as stream:
                wheel_info = BytesParser().parsebytes(read_member(stream, entry.file_size))
            tags = {f'{python}-{abi}-{tag}' for tag in platform.removesuffix('.whl').split('.')}
            if set(wheel_info.get_all('Tag', [])) != tags:
                raise ValueError(f'wheel tags differ from its filename: {path.name}')
            if platform.startswith('manylinux') and platform.endswith('x86_64.whl'):
                platform = 'manylinux'
            elif match := re.fullmatch(r'macosx_\d+_\d+_(arm64)\.whl', platform):
                platform = 'macosx_' + match[1]
            else:
                platform = platform.removesuffix('.whl')
            identity = python, platform
            if identity not in expected or identity in found:
                raise ValueError(f'unexpected or repeated wheel platform: {path.name}')
            found.add(identity)
            for prefix in ('daecore_core/_native.', 'daecore_core/sqlcipher/_sqlite3.'):
                if sum(name.startswith(prefix) and name.endswith(('.pyd', '.so')) for name in names) != 1:
                    raise ValueError(f'wheel is missing one of its two native components: {path.name}')
            required = {'daecore_core/sqlcipher/dbapi2.py', 'daecore_core/licenses/attribution.json'}
            if not required.issubset(names) or not any(name.endswith('/licenses/NOTICE') for name in names):
                raise ValueError(f'wheel is missing its wrapper or license notices: {path.name}')
    if found != expected or len(sources) != 1:
        raise ValueError(
            f'release needs all {len(expected)} platform wheels and one source archive; missing={sorted(expected-found)}'
        )
    check_source(sources[0], version)


def check_source(source: Path, version: str) -> None:
    """Validate a produced source archive against this exact build inventory."""
    prefix = f'daecore_core-{version}/'
    if source.name != f'daecore_core-{version}.tar.gz':
        raise ValueError('source archive name differs from the release')
    inputs = [ROOT / name for name in ('Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml', 'pyproject.toml', 'build-tools.lock', 'LICENSE', 'NOTICE', 'PYPI.md')]
    inputs.extend(ROOT.glob('*.py'))
    inputs.extend((ROOT / 'src').rglob('*.rs'))
    inputs.extend((ROOT / 'python').rglob('*.py'))
    expected_inputs = {prefix + path.relative_to(ROOT).as_posix(): path for path in inputs}
    required_names = set(expected_inputs)
    # Tracked files the build may carry into the archive; each must match this tree when present.
    for optional in ('.gitignore', 'CHANGELOG.md'):
        if (ROOT / optional).is_file():
            expected_inputs[prefix + optional] = ROOT / optional
    allowed = set(expected_inputs) | {prefix + 'PKG-INFO'}
    directories = {prefix.rstrip('/')}
    for name in allowed:
        directories.update(str(parent).replace('\\', '/') for parent in Path(name).parents if str(parent) != '.')
    names = set()
    with bounded_tar(source) as archive:
        for member in archive:
            name = member.name.rstrip('/') if member.isdir() else member.name
            if name in names:
                raise ValueError('source archive has duplicate members')
            names.add(name)
            if member.isdir() and name in directories:
                continue
            if not member.isfile() or name not in allowed:
                raise ValueError(f'unexpected source archive member: {name}')
            if name == prefix + 'PKG-INFO':
                if member.size > 1024 * 1024:
                    raise ValueError('source archive metadata exceeds its byte budget')
                with archive.extractfile(member) as stream:
                    metadata = BytesParser().parsebytes(read_member(stream, member.size))
                if metadata.get_all('Name') != ['daecore-core'] or metadata.get_all('Version') != [version]:
                    raise ValueError('source archive metadata differs from the release')
                continue
            path = expected_inputs[name]
            if member.size != path.stat().st_size:
                raise ValueError(f'source archive differs from this release: {name}')
            with archive.extractfile(member) as stream:
                matches = read_member(stream, member.size) == path.read_bytes()
            if not matches:
                raise ValueError(f'source archive differs from this release: {name}')
    if missing := required_names - names:
        raise ValueError(f'source archive is missing a build input: {sorted(missing)[0]}')


def check_source_only(directory: Path, version: str) -> None:
    """Validate the one source archive in ``directory``, before any wheel exists."""
    sources = sorted(directory.glob('*.tar.gz'))
    if len(sources) != 1:
        raise ValueError(f'expected one source archive, found {len(sources)}')
    check_source(sources[0], version)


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
        def revision(ref):
            return subprocess.check_output(['git', 'rev-parse', '--verify', f'{ref}^{{commit}}'], cwd=ROOT, text=True).strip()
        if revision(args.tag) != revision('HEAD'):
            parser.error('release tag does not identify the checked-out source')
    if args.source_only:
        check_source_only(args.directory, python_version(version))
        print('The core source archive passed.')
    else:
        check(args.directory, python_version(version))
        print('All native release artifacts passed.')


if __name__ == '__main__':
    main()
