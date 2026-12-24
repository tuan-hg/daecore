"""Build the platform wheel and its standalone native sources."""
from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

from hatchling.build import build_editable as build_editable
from hatchling.build import get_requires_for_build_editable as get_requires_for_build_editable
from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from hatchling.builders.wheel import WheelBuilder

# The compiled GPU libraries in `daecore/inference` that each platform's wheel carries.
_LINUX_LIBRARIES = ('_scoring/scorer.so', '_cuda/libcufft.so', '_cuda/libcurand.so')
_LIBRARIES = {
    'win_amd64': ('_scoring/scorer.dll', '_cuda/cufft64_11.dll'),
    'linux_x86_64': _LINUX_LIBRARIES,
    'manylinux_2_28_x86_64': _LINUX_LIBRARIES,
}
# The model graphs that a wheel with GPU libraries carries.
_GRAPHS = ('_scoring/ettin.onnx', '_scoring/ettin-vulkan.onnx', '_cuda/search.onnx')


class RelayFreshness(BuildHookInterface):
    def initialize(self, version: str, build_data: dict) -> None:
        root = Path(self.root)
        spec = importlib.util.spec_from_file_location('relay_bundle', root / 'scripts' / 'relay_bundle.py')
        bundle = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bundle)
        bundle.require_fresh(root)
        # Editable environments import the working tree for development.
        # Only platform wheels can supply an installed runtime.
        if self.target_name == 'wheel' and version != 'editable' and not build_data.get('reference_only'):
            if build_data.get('pure_python') is not False or version != 'standard':
                raise ValueError('this source archive requires the verified Relay from the platform build')


def platform_wheel(source: Path, files: dict[str, bytes], output: Path, *, tag: str, program: str) -> Path:
    """Give both the release builder and explicit source installs the same wheel layout."""
    class PlatformWheel(WheelBuilder):
        def get_default_build_data(self):
            return {**super().get_default_build_data(), 'tag': tag,
                    'pure_python': False, 'force_include': additions}

        def recurse_included_files(self):
            # The source archive and private reference carry all inputs. A Windows or Linux wheel gets all model
            # graphs and its own libraries, a Mac's none of them.
            libraries = _LIBRARIES.get(tag.rsplit('-', 1)[-1], ())
            missing = {*libraries, *_GRAPHS} if libraries else set()
            for member in super().recurse_included_files():
                file = member.distribution_path.replace('\\', '/').removeprefix('daecore/inference/')
                if file.startswith(('_scoring/', '_cuda/')):
                    if file not in missing:
                        continue
                    missing.remove(file)
                yield member
            if missing:
                raise ValueError(f'GPU files missing from {tag}: {sorted(missing)}')

    import relay_artifact

    additions = {}
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        for name, data in files.items():
            path = Path(folder) / Path(name).name
            path.write_bytes(data)
            if path.name in {program, relay_artifact.checker_name()}:
                path.chmod(0o700)
            additions[str(path)] = name
        wheel, = PlatformWheel(str(source)).build(directory=str(output), versions=['standard'], clean=False)
    return Path(wheel)


def build_sdist(sdist_directory, config_settings=None):
    """Export only declared Rust inputs alongside the public Python sources."""
    import relay_distribution

    root = Path(__file__).resolve().parents[1]
    return relay_distribution.build_source(root, Path(sdist_directory), relay_distribution.inputs(root)).name


def _crate(root: Path, staging: Path) -> Path:
    """Build the exact exported crate even when the caller starts in the checkout."""
    if (root / 'scripts/relay_source.py').is_file():
        import relay_source

        crate = staging / 'crate'
        for name, data in relay_source.source_files(root).items():
            target = crate / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        return crate
    crate = root / 'relay'
    if (crate / 'mcp_relay.py').read_bytes() != (root / 'src/daecore/relay.py').read_bytes():
        raise ValueError('the bundled helper differs from the app')
    return crate


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    """The checkout and source archive share one platform build."""
    import relay_artifact

    root = Path(__file__).resolve().parents[1]
    # This wheel stays on the build machine. Never claim the manylinux
    # release floor for a program linked against a developer's own libc.
    platform = {'win32': 'win_amd64', 'linux': 'linux_x86_64', 'darwin': 'macosx_11_0_arm64'}[sys.platform]
    program = 'daecore-relay.exe' if sys.platform == 'win32' else 'daecore-relay'
    with tempfile.TemporaryDirectory() as directory:
        crate = _crate(root, Path(directory))
        reuse = (config_settings or {}).get('daecore-relay-reuse')
        output = Path(reuse) if reuse else Path(directory) / 'program'
        expected = None if reuse else relay_artifact.build(crate, output, local=True)
        binary = (output / program).read_bytes()
        checker = relay_artifact.checker_name()
        worker = (output / checker).read_bytes()
        notices = (output / 'THIRD-PARTY.txt').read_bytes()
        if reuse:
            # The updater verifies these bytes against the selected installation
            # before staging them and checks the wheel again before installing.
            relay_artifact.check_target(binary, sys.platform)
            relay_artifact.check_target(worker, sys.platform)
        elif relay_artifact.build_identity(relay_artifact.crate_files(crate), binary, notices, checker=worker) != expected:
            raise ValueError('the local Relay build changed before packaging')
        files = {f'daecore/_relay/{program}': binary, 'daecore/_relay/THIRD-PARTY.txt': notices}
        files[f'daecore/_relay/{checker}'] = worker
        return platform_wheel(root, files, Path(wheel_directory), tag=f'py3-none-{platform}', program=program).name
