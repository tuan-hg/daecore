"""Check the complete companion release before its publishing job gets credentials."""
from __future__ import annotations

import argparse
import re
import subprocess
import tarfile
import tomllib
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
PLATFORMS = ('manylinux', 'win_amd64', 'macosx_x86_64', 'macosx_arm64')
PYTHONS = ('cp312', 'cp313', 'cp314')


def check(directory: Path, version: str) -> None:
    wheels = sorted(directory.glob('*.whl'))
    sources = sorted(directory.glob('*.tar.gz'))
    expected = {(python, platform) for python in PYTHONS for platform in PLATFORMS}
    found = set()
    for path in wheels:
        with ZipFile(path) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)) or archive.testzip() is not None:
                raise ValueError(f'wheel has duplicate or damaged members: {path.name}')
            metadata = [name for name in names if name.endswith('.dist-info/METADATA')]
            if len(metadata) != 1:
                raise ValueError(f'wheel metadata is ambiguous: {path.name}')
            info = BytesParser().parsebytes(archive.read(metadata[0]))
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
            wheel_info = BytesParser().parsebytes(archive.read(wheel_metadata[0]))
            tags = {f'{python}-{abi}-{tag}' for tag in platform.removesuffix('.whl').split('.')}
            if set(wheel_info.get_all('Tag', [])) != tags:
                raise ValueError(f'wheel tags differ from its filename: {path.name}')
            if platform.startswith('manylinux') and platform.endswith('x86_64.whl'):
                platform = 'manylinux'
            elif match := re.fullmatch(r'macosx_\d+_\d+_(x86_64|arm64)\.whl', platform):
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
    source = sources[0]
    prefix = f'daecore_core-{version}/'
    if source.name != f'daecore_core-{version}.tar.gz':
        raise ValueError('source archive name differs from the release')
    with tarfile.open(source) as archive:
        names = archive.getnames()
        if len(names) != len(set(names)):
            raise ValueError('source archive has duplicate members')
        inputs = [ROOT / name for name in ('Cargo.toml', 'Cargo.lock', 'rust-toolchain.toml', 'pyproject.toml', 'LICENSE', 'NOTICE', 'README.md')]
        inputs.extend(ROOT.glob('*.py'))
        inputs.extend((ROOT / 'src').rglob('*.rs'))
        inputs.extend((ROOT / 'python').rglob('*.py'))
        for path in inputs:
            name = path.relative_to(ROOT).as_posix()
            try:
                member = archive.getmember(prefix + name)
            except KeyError as exc:
                raise ValueError(f'source archive is missing a build input: {name}') from exc
            if not member.isfile():
                raise ValueError(f'source archive build input is not a regular file: {name}')
            with archive.extractfile(member) as stream:
                matches = stream.read() == path.read_bytes()
            if not matches:
                raise ValueError(f'source archive differs from this release: {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--tag', required=True)
    args = parser.parse_args()
    version = tomllib.loads((ROOT / 'Cargo.toml').read_text())['package']['version']
    if args.tag != f'core-v{version}':
        parser.error('release tag differs from Cargo.toml')
    def revision(ref):
        return subprocess.check_output(['git', 'rev-parse', '--verify', f'{ref}^{{commit}}'], cwd=ROOT, text=True).strip()
    if revision(args.tag) != revision('HEAD'):
        parser.error('release tag does not identify the checked-out source')
    check(args.directory, version)
    print('All native release artifacts passed.')


if __name__ == '__main__':
    main()
