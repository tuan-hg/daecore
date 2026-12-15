"""Hatch build hook: refuse to package a stale generated relay.

Every wheel and source archive must carry exactly the ``daecore/relay.py`` its source modules generate
(``scripts/relay_bundle.py``). The hook runs the generator's check from the tree being built, which a source
archive includes, and never rewrites the file.
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from hatchling.builders.wheel import WheelBuilder


class RelayFreshness(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        root = Path(self.root)
        spec = importlib.util.spec_from_file_location('relay_bundle', root / 'scripts' / 'relay_bundle.py')
        bundle = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bundle)
        bundle.require_fresh(root)
        if self.target_name == 'wheel' and self.config.get('platform-relay'):
            if build_data.get('pure_python') is not False or version != 'standard':
                raise ValueError('this source archive requires the verified Relay from the platform build')


def platform_wheel(source: Path, files: dict[str, bytes], output: Path, *, tag: str, program: str) -> Path:
    """Give both the release builder and explicit source installs the same wheel layout."""
    class PlatformWheel(WheelBuilder):
        def get_default_build_data(self):
            return {**super().get_default_build_data(), 'tag': tag,
                    'pure_python': False, 'force_include': additions}

    additions = {}
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        for name, data in files.items():
            path = Path(folder) / Path(name).name
            path.write_bytes(data)
            if path.name == program:
                path.chmod(0o700)
            additions[str(path)] = name
        wheel, = PlatformWheel(str(source)).build(directory=str(output), versions=['standard'], clean=False)
    return Path(wheel)


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    """PEP 517 entry in the native source archive only. Refuse an implicit compiler invocation."""
    if (config_settings or {}).get('daecore-relay') != 'build':
        raise ValueError('this source archive requires the verified Relay from the platform build')
    import relay_artifact

    root = Path(__file__).resolve().parents[1]
    crate = root / 'relay'
    if (crate / 'mcp_relay.py').read_bytes() != (root / 'src/daecore/relay.py').read_bytes():
        raise ValueError('the bundled helper differs from the app')
    # This wheel stays on the build machine. Never claim the manylinux
    # release floor for a program linked against a developer's own libc.
    platform = {'win32': 'win_amd64', 'linux': 'linux_x86_64', 'darwin': 'macosx_11_0_arm64'}[sys.platform]
    program = 'daecore-relay.exe' if sys.platform == 'win32' else 'daecore-relay'
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / 'program'
        expected = relay_artifact.build(crate, output, local=True)
        binary = (output / program).read_bytes()
        notices = (output / 'THIRD-PARTY.txt').read_bytes()
        if relay_artifact.build_identity(relay_artifact.crate_files(crate), binary, notices) != expected:
            raise ValueError('the local Relay build changed before packaging')
        files = {f'daecore/_relay/{program}': binary, 'daecore/_relay/THIRD-PARTY.txt': notices}
        return platform_wheel(root, files, Path(wheel_directory), tag=f'py3-none-{platform}', program=program).name
