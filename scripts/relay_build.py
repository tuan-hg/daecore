"""Build the Rust relay without touching the Core wheel, its lock or its cache."""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import relay_bundle

ROOT = Path(__file__).resolve().parents[1]


def compiler(root: Path) -> str:
    return tomllib.loads((root / 'relay/rust-toolchain.toml').read_text(encoding='utf-8'))['toolchain']['channel']


def check_pins(root: Path) -> None:
    # A deliberate split needs an explicit review of both platform matrices.
    core = tomllib.loads((root / 'core/rust-toolchain.toml').read_text(encoding='utf-8'))
    if compiler(root) != core['toolchain']['channel']:
        raise ValueError('Core and Relay toolchain pins differ')


def inputs(root: Path) -> dict[str, bytes]:
    """Read the declared inputs once. The same bytes drive the identity and export."""
    crate = root / 'relay'
    manifest = (crate / 'Cargo.toml').read_bytes()
    entries = tomllib.loads(manifest.decode())['package']['metadata']['daecore']['build-inputs']
    if not isinstance(entries, list) or 'Cargo.toml' not in entries:
        raise ValueError('missing Relay build inputs')
    files = {}
    for entry in entries:
        if (not isinstance(entry, str) or not entry or '\\' in entry or ':' in entry
                or any(p in {'', '.', '..'} for p in entry.removesuffix('/').split('/'))):
            raise ValueError(f'invalid Relay build input {entry!r}')
        path = crate / entry
        members = [p for p in path.rglob('*') if not p.is_dir()] if entry.endswith('/') else [path]
        if not members:
            raise ValueError(f'empty Relay build input {entry}')
        for member in members:
            name = member.relative_to(root).as_posix()
            if name in files or not member.is_file() or member.resolve() != member:
                raise ValueError(f'missing, linked or duplicate Relay input {name}')
            files[name] = manifest if member == crate / 'Cargo.toml' else member.read_bytes()
    for name in (relay_bundle.ARTIFACT, 'LICENSE', 'NOTICE'):
        files[name] = (root / name).read_bytes()
    return files


def identity(root: Path) -> str:
    """Source identity only. A built program also depends on its platform and build environment."""
    digest = hashlib.sha256()
    for name, data in sorted(inputs(root).items()):
        digest.update(name.encode() + b'\0' + hashlib.sha256(data).digest())
    return digest.hexdigest()


def check(root: Path) -> None:
    check_pins(root)
    relay_bundle.require_fresh(root)
    print(f'Relay inputs: {identity(root)}', flush=True)
    crate = root / 'relay'
    version = subprocess.check_output(['rustc', '-V'], cwd=crate, text=True)
    if version.split()[1] != compiler(root):
        raise ValueError(f'expected rustc {compiler(root)}, found {version.strip()}')
    env = {**os.environ, 'PYTHON_SYS_EXECUTABLE': sys.executable}
    for args in (
        ['fmt', '--all', '--check'],
        ['clippy', '--locked', '--release', '--all-targets', '--', '-D', 'warnings'],
        ['test', '--locked', '--release'],
        ['build', '--locked', '--release'],
    ):
        subprocess.run(['cargo', *args], cwd=crate, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('check', 'identity', 'compiler'))
    args = parser.parse_args()
    if args.command == 'check':
        check(ROOT)
    elif args.command == 'compiler':
        print(compiler(ROOT))
    else:
        print(identity(ROOT))


if __name__ == '__main__':
    main()
