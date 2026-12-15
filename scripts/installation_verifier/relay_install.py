"""Compare an installed Relay rehearsal with the wheel digest supplied by the build job."""
from __future__ import annotations

import os
import stat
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
        source = equivalence.source_payload(build_release.ROOT)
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
