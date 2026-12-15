"""Produce and independently verify the standalone Cargo source used by the Relay jobs."""
from __future__ import annotations

import argparse
import hashlib
import io
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from pathlib import Path

import relay_build
import relay_bundle


def source_files(root: Path) -> dict[str, bytes]:
    """The same standalone inputs identify the export and any build made from it."""
    relay_bundle.require_fresh(root)
    inputs = relay_build.inputs(root)
    launcher = inputs.pop(relay_bundle.ARTIFACT)
    files = {name.removeprefix('relay/'): data for name, data in inputs.items()}
    if len(files) != len(inputs) or 'mcp_relay.py' in files:
        raise ValueError('overlapping Relay archive paths')
    files['mcp_relay.py'] = launcher
    # Cargo ignores this private metadata. The contract generator checks it
    # before executing any launcher code, even with a checkout next door.
    digest = hashlib.sha256(launcher).hexdigest()
    files['Cargo.toml'] += f'\n[package.metadata.daecore.snapshot]\nsha256 = "{digest}"\n'.encode()
    return files


def source_archive(root: Path) -> bytes:
    """One crate at the archive root. No absolute paths or builder-specific bytecode."""
    files = source_files(root)
    package = tomllib.loads(files['Cargo.toml'].decode())['package']
    prefix = f"{package['name']}-{package['version']}"
    if not prefix or any(ch not in 'abcdefghijklmnopqrstuvwxyz0123456789-+.' for ch in prefix):
        raise ValueError('invalid Relay source directory')
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w', format=tarfile.USTAR_FORMAT) as archive:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(f'{prefix}/{name}')
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def unpack(root: Path, source: Path, expected: str, destination: Path) -> Path:
    """Authenticate the exact handoff and the tagged tree before writing any member."""
    canonical = source_archive(root)
    if hashlib.sha256(canonical).hexdigest() != expected:
        raise ValueError('Relay source digest differs from this checkout')
    with source.open('rb') as incoming:
        if incoming.read(len(canonical) + 1) != canonical:
            raise ValueError('Relay archive differs from the complete verified source')
    destination.mkdir(exist_ok=False)
    # Only the reconstructed, regular-file archive reaches the extractor.
    with tarfile.open(fileobj=io.BytesIO(canonical), mode='r:') as archive:
        archive.extractall(destination, filter='data')
    crate, = destination.iterdir()
    return crate


def compare(root: Path, built: Path) -> None:
    """Reproduce both generated inputs independently from the clean checkout."""
    relay_bundle.require_fresh(root)
    with tempfile.TemporaryDirectory() as folder:
        expected = Path(folder)
        subprocess.run([sys.executable, '-I', '-S', str(root / 'relay/contract.py'), str(expected / 'wire.rs')],
                       cwd=expected, stdout=subprocess.DEVNULL, check=True)
        for name in ('wire.rs', 'launcher.bin'):
            if (expected / name).read_bytes() != (built / name).read_bytes():
                raise ValueError(f'exported {name} differs from the checkout build')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    create = commands.add_parser('export')
    create.add_argument('archive', type=Path)
    verify = commands.add_parser('unpack')
    verify.add_argument('archive', type=Path)
    verify.add_argument('sha256')
    verify.add_argument('destination', type=Path)
    commands.add_parser('compare').add_argument('built', type=Path)
    args = parser.parse_args()
    if args.command == 'export':
        data = source_archive(relay_build.ROOT)
        with args.archive.open('xb') as f:
            f.write(data)
        print(hashlib.sha256(data).hexdigest())
    elif args.command == 'compare':
        compare(relay_build.ROOT, args.built)
    else:
        print(unpack(relay_build.ROOT, args.archive, args.sha256, args.destination))


if __name__ == '__main__':
    main()
