"""Bind the installed Relay and source update to the same verified platform wheel."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path

import build_release
import relay_wheel
from archive_safety import archive_identity

from installation_verifier import equivalence


@dataclass(frozen=True)
class RelayWheel:
    path: Path
    sha256: str
    members: dict[str, str]

    @classmethod
    def from_bundle(cls, path: Path, manifest: Path) -> RelayWheel:
        """The release verifier has already checked all platforms, including archive contents."""
        payload = json.loads(manifest.read_bytes())
        entry = equivalence.local_artifacts(payload)['wheel']
        if (payload.get('manifest_version') != 2 or path.name != entry['filename']
                or archive_identity(path)[1] != entry['sha256']):
            raise ValueError('expected the verified wheel for this platform')
        return cls(path, entry['sha256'], equivalence.manifest_payload(manifest, 'wheel'))

    def build_settings(self, folder: Path) -> Path:
        """Give a source-update drill the tested native bytes, even without a compiler.

        Local compiles can differ from a release build. The regular source-build
        qualification exercises Cargo separately. This drill must promote the
        exact candidate or fail its full installed-payload comparison.
        """
        folder.mkdir(mode=0o700)
        if archive_identity(self.path)[1] != self.sha256:
            raise ValueError('the source update wheel changed')
        with zipfile.ZipFile(self.path) as wheel:
            for name in (relay_wheel.program_name(), relay_wheel.NOTICES):
                path = f'{relay_wheel.DIRECTORY}/{name}'
                data = wheel.read(path)
                if hashlib.sha256(data).hexdigest() != self.members[path]:
                    raise ValueError(f'wrong source update input: {name}')
                (folder / name).write_bytes(data)
        config = folder / 'uv.toml'
        config.write_text(f'[config-settings]\ndaecore-relay-reuse = {json.dumps(str(folder))}\n', encoding='utf-8')
        return config

    @classmethod
    def read(cls, path: Path, expected: str) -> RelayWheel:
        """Only accept a trusted platform wheel built from this checkout's app."""
        if not path.is_absolute() or archive_identity(path)[1] != expected:
            raise ValueError('expected an absolute wheel path matching the independent SHA-256')
        version = build_release.package_version()
        wheel = build_release.read_wheel(path, version)
        relay_wheel.verify_metadata(path, version)
        if wheel.sha256 != expected or archive_identity(path)[1] != expected:
            raise ValueError('Relay wheel changed during verification')
        build_release.require_clean_residue(wheel.residue)
        build_release.require_runtime_payload('Relay wheel', wheel.runtime)
        members = {item.path: item.sha256 for item in wheel.runtime}
        source = relay_wheel.platform_payload(equivalence.source_payload(build_release.ROOT))
        additions = {f'{relay_wheel.DIRECTORY}/{name}' for name in (relay_wheel.program_name(), relay_wheel.NOTICES)}
        shared = {name: digest for name, digest in members.items() if name not in additions}
        if not additions <= members.keys() or shared != source:
            raise ValueError('expected the exact source payload plus the Relay program and notices')
        return cls(path, expected, members)

    def installed(self, python: Path) -> tuple[Path, Path]:
        """Recheck disk bytes, even if the installer reports the same version is present."""
        site = equivalence.site_packages_of(python)
        venv = python.parent.parent
        folder = site / relay_wheel.DIRECTORY
        program = folder / relay_wheel.program_name()
        launcher = site / 'daecore' / 'relay.py'
        parts = folder.relative_to(venv).parts
        for depth in range(len(parts) + 1):
            directory = venv.joinpath(*parts[:depth])
            info = directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_reparse_tag', 0):
                raise ValueError('redirected Relay installation directory')
            if os.name != 'nt' and (info.st_uid != os.getuid() or info.st_mode & 0o022):
                raise ValueError('untrusted Relay installation directory')
        if {p.name for p in folder.iterdir()} != {program.name, relay_wheel.NOTICES}:
            raise ValueError('unexpected contents of the installed Relay directory')
        for path in (program, launcher, folder / relay_wheel.NOTICES):
            info = path.lstat()
            if (not stat.S_ISREG(info.st_mode) or getattr(info, 'st_reparse_tag', 0) or info.st_nlink != 1
                    or (os.name != 'nt' and (info.st_uid != os.getuid() or info.st_mode & 0o022))):
                raise ValueError(f'expected a private regular copy of {path.name}')
        if not os.access(program, os.X_OK):
            raise ValueError('the installed Relay is not executable')
        comparison = equivalence.compare('wheel', self.members, 'installed', equivalence.installed_payload(site))
        if not comparison.identical:
            raise ValueError(f'installed payload differs from the Relay wheel: {comparison.as_dict()}')
        return program, launcher
