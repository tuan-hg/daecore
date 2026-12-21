"""Check the two standalone Rust programs shipped in the app wheel."""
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
    checker = tomllib.loads((root / 'filesystem/rust-toolchain.toml').read_text(encoding='utf-8'))
    if compiler(root) != checker['toolchain']['channel']:
        raise ValueError('File checker and Relay toolchain pins differ')
    if compiler(root) != core['toolchain']['channel']:
        raise ValueError('Core and Relay toolchain pins differ')


def inputs(root: Path) -> dict[str, bytes]:
    """Read the declared inputs once. The same bytes drive the identity and export."""
    files = {**_crate_inputs(root, 'relay'), **_crate_inputs(root, 'filesystem')}
    for name in (relay_bundle.ARTIFACT, 'LICENSE', 'NOTICE'):
        files[name] = (root / name).read_bytes()
    return files


def _crate_inputs(root, directory):
    crate = root / directory
    manifest = (crate / 'Cargo.toml').read_bytes()
    entries = tomllib.loads(manifest.decode())['package']['metadata']['daecore']['build-inputs']
    if not isinstance(entries, list) or 'Cargo.toml' not in entries:
        raise ValueError('missing Relay build inputs')
    files = {}
    for entry in entries:
        for member in _members(crate, entry):
            name = member.relative_to(root).as_posix()
            if name in files or not _regular_input(member):
                raise ValueError(f'missing, linked or duplicate Relay input {name}')
            files[name] = manifest if member == crate / 'Cargo.toml' else member.read_bytes()
    return files


def _regular_input(member):
    return member.is_file() and member.resolve() == member


def _members(crate, entry):
    if not isinstance(entry, str) or not entry:
        raise ValueError(f'invalid Relay build input {entry!r}')
    if '\\' in entry or ':' in entry:
        raise ValueError(f'invalid Relay build input {entry!r}')
    if any(p in {'', '.', '..'} for p in entry.removesuffix('/').split('/')):
        raise ValueError(f'invalid Relay build input {entry!r}')
    path = crate / entry
    if not entry.endswith('/'):
        return [path]
    members = [p for p in path.rglob('*') if not p.is_dir()]
    if not members:
        raise ValueError(f'empty Relay build input {entry}')
    return members


def identity(root: Path) -> str:
    """Source identity only. A built program also depends on its platform and build environment."""
    digest = hashlib.sha256()
    for name, data in sorted(inputs(root).items()):
        digest.update(name.encode() + b'\0' + hashlib.sha256(data).digest())
    return digest.hexdigest()


def check(root: Path, *, relay_only: bool = False) -> None:
    check_pins(root)
    relay_bundle.require_fresh(root)
    print(f'Relay inputs: {identity(root)}', flush=True)
    _check_crate(root / 'relay', compiler(root))
    if not relay_only:
        _check_crate(root / 'filesystem', compiler(root))


def _check_crate(crate, pin):
    version = subprocess.check_output(['rustc', '-V'], cwd=crate, text=True)
    if version.split()[1] != pin:
        raise ValueError(f'expected rustc {pin}, found {version.strip()}')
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
    parser.add_argument('--relay-only', action='store_true', help='Run only relay Cargo checks in the shared build.')
    args = parser.parse_args()
    if args.relay_only and args.command != 'check':
        parser.error('--relay-only requires check')
    if args.command == 'check':
        check(ROOT, relay_only=args.relay_only)
    elif args.command == 'compiler':
        print(compiler(ROOT))
    else:
        print(identity(ROOT))


if __name__ == '__main__':
    main()
