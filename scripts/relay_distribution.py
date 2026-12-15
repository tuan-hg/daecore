"""Shared app source for the platform rehearsal. The control wheel is never a candidate."""
from __future__ import annotations

import hashlib
import json
import tempfile
import tomllib
from pathlib import Path

import check_artifact_residue as residue
import relay_source
from archive_safety import MAX_METADATA_BYTES, archive_identity
from hatchling.builders.sdist import SdistBuilder
from hatchling.builders.wheel import WheelBuilder
from installation_verifier import equivalence


def inputs(root: Path) -> dict[str, bytes]:
    """Name every extra file and the exact build settings carried by the rehearsal."""
    files = {f'relay/{name}': data for name, data in relay_source.source_files(root).items()}
    for path in ('scripts/relay_artifact.py', 'scripts/relay_build_hook.py', 'scripts/relay_bundle.py'):
        files[path] = (root / path).read_bytes()
    project = (root / 'pyproject.toml').read_bytes()
    section = b'[tool.hatch.build.hooks.custom]'
    if project.count(section) != 1:
        raise ValueError('expected one Daecore build hook')
    # An ordinary wheel build from this archive must never silently drop the program.
    backend = b'build-backend = "hatchling.build"'
    if project.count(backend) != 1:
        raise ValueError('expected the ordinary Hatchling backend')
    project = project.replace(backend, b'build-backend = "relay_build_hook"\nbackend-path = ["scripts"]')
    files['pyproject.toml'] = project.replace(section, section + b'\nplatform-relay = true')
    config = tomllib.loads(files['pyproject.toml'].decode())
    if config['tool']['hatch']['build']['hooks']['custom']['platform-relay'] is not True:
        raise ValueError('missing platform build setting')
    return files


def build(root: Path, packages: Path, files: dict[str, bytes]) -> None:
    """Build one archive and a Python reference for checking every shared wheel member."""
    class SharedSource(SdistBuilder):
        def get_default_build_data(self):
            data = super().get_default_build_data()
            include = data['force_include']
            del include[str(root / 'pyproject.toml')]
            include.update(additions)
            return data

    with tempfile.TemporaryDirectory(dir=packages.parent) as folder:
        additions = {}
        for name, data in files.items():
            path = Path(folder) / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(data)
            additions[str(path)] = name
        list(SharedSource(str(root)).build(directory=str(packages), versions=['standard'], clean=False))
    list(WheelBuilder(str(root)).build(directory=str(packages), versions=['standard'], clean=False))


def read_manifest(path: Path, expected: str, revision: str) -> dict:
    """Check the independent job output before trusting any paths in the handoff."""
    if archive_identity(path)[0] > MAX_METADATA_BYTES:
        raise ValueError('shared manifest is too large')
    with path.open('rb') as stream:
        data = stream.read(MAX_METADATA_BYTES + 1)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError('shared manifest digest mismatch')
    manifest = json.loads(data)
    if (not isinstance(manifest, dict) or manifest.get('source') != {'revision': revision, 'dirty': False}
            or manifest['source']['dirty'] is not False):
        raise ValueError('the shared app source must identify the clean candidate commit')
    if not isinstance(manifest.get('release'), dict) or manifest['release'].get('production_eligible') is not False:
        raise ValueError('expected a rehearsal manifest')
    return manifest


def extract(root: Path, packages: Path, manifest: dict, destination: Path) -> Path:
    """Write only matching regular files, without reopening a mutable manifest or following links."""
    entry = manifest['artifacts']['sdist']
    archive = packages / entry['filename']
    if archive_identity(archive) != (entry['size'], entry['sha256']):
        raise ValueError('shared app source changed after verification')
    expected = {item['path']: item['sha256'] for item in entry['members']}
    destination.mkdir(mode=0o700, exist_ok=False)
    for name, data in residue.sdist_members(archive):
        if hashlib.sha256(data).hexdigest() != expected.pop(name, None):
            raise ValueError(f'shared source member differs from its manifest: {name}')
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(data)
    if expected or equivalence.source_payload(destination) != equivalence.source_payload(root):
        raise ValueError('shared app source differs from the checkout')
    return destination
