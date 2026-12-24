"""Package metadata checks for runtime dependencies."""
from __future__ import annotations

import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest
import relay_build_hook
from hatchling.builders.sdist import SdistBuilder
from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]


def test_mcp_qualifies_one_exact_runtime_release() -> None:
    """SDK transport seams qualify one exact release; a fresh resolver must not
    select another release or the incompatible v1 FastMCP package line.
    """
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    dependencies = [
        Requirement(raw)
        for raw in data['dependency-groups']['runtime']
    ]
    mcp = next(dep for dep in dependencies if dep.name == 'mcp')
    (pin,) = mcp.specifier
    assert pin.operator == '==' and Version(pin.version).major == 2
    assert not mcp.specifier.contains('1.29.0')


def test_direct_runtime_imports_are_declared_directly() -> None:
    """Runtime modules must not rely on another package's dependency graph.

    These libraries are imported by Daecore itself.  Keeping them explicit
    prevents an otherwise-compatible MCP or questionary release
    from removing a transitive dependency that the runtime still needs.
    """
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    declared = {
        Requirement(raw).name
        for raw in data['dependency-groups']['runtime']
    }
    assert {
        'anyio',
        'cryptography',
        'huggingface-hub',
        'onnxruntime',
        'prompt-toolkit',
        'starlette',
        'tokenizers',
    } <= declared


def test_cpu_onnx_runtime_matches_the_execution_profile_contract() -> None:
    """The pin and the execution-profile constant move together, and only with
    a newly qualified reranker score mapping: the runtime version is part of
    the Vulkan realization's serving identity, which binds the packaged
    calibration (test_rerank_profile_staging.py).
    """
    from daecore.inference.hardware import ONNX_RUNTIME_BASE_REQUIREMENT

    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
    dependencies = {
        Requirement(raw).name: Requirement(raw)
        for raw in data['dependency-groups']['runtime']
    }

    expected = Requirement(ONNX_RUNTIME_BASE_REQUIREMENT)
    assert dependencies['onnxruntime'].specifier == expected.specifier


def test_rich_is_declared_as_base_runtime_dependency() -> None:
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    deps = data['dependency-groups']['runtime']
    assert any(dep.startswith('rich>=') for dep in deps)


def test_compiled_core_is_one_pinned_runtime_dependency() -> None:
    """Encryption and keyword search ship together, with no alternate driver."""
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    deps = {Requirement(raw).name: Requirement(raw) for raw in data['dependency-groups']['runtime']}
    core = deps['daecore-core']
    (pin,) = core.specifier
    assert pin.operator == '==' and pin.version == str(Version(pin.version))
    assert core.marker is None and not core.extras
    lock = (ROOT / 'src/daecore/_release/core.lock').read_text(encoding='utf-8')
    assert lock.split()[0] == str(core)
    assert not core.specifier.contains('0.1.0'), 'the predecessor has an incompatible native API'
    assert {'sqlcipher3', 'sqlcipher3-wheels', 'tantivy'}.isdisjoint(deps)


def test_uv_is_declared_as_base_runtime_dependency() -> None:
    """uv is the launcher's one dependency, because it fetches Python and every
    package. A runtime carries it too, for its own locked installs.
    """
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    assert [Requirement(raw).name for raw in data['project']['dependencies']] == ['uv']
    assert any(dep.startswith('uv>=') for dep in data['dependency-groups']['runtime'])


def test_retired_optional_runtime_surfaces_are_absent() -> None:
    """The wheel declares no extras, because the locked lists own the runtime.

    A GPU extra would let an installer place overlapping ONNX Runtime
    distributions in an undefined order and could not prove the provider before
    activation. The compiled core ships its own driver, the browser UI is gone,
    and the training toolchain belongs to the evaluation scripts.
    """
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    assert 'optional-dependencies' not in data['project']


def test_release_wheel_artifacts_cover_setup_and_launcher() -> None:
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    artifacts = set(data['tool']['hatch']['build']['targets']['wheel']['artifacts'])
    assert {
        'src/daecore/setup/templates/**',
        'src/daecore/scripts/**',
    } <= artifacts
    assert not any('/ui/' in artifact for artifact in artifacts)


def _copy_relay_build_inputs(root: Path, bundle) -> set[str]:
    """Copy the relay generator and every source it names, with their exact bytes.

    The real pyproject runs the relay freshness hook, so a build needs all of
    them; the generator refuses the carriage returns text mode would add.
    """
    names = set((
        'scripts/relay_build_hook.py', 'scripts/relay_bundle.py', 'src/_daecore_entry.py',
        'src/daecore/relay_support/__init__.py', bundle.ARTIFACT, bundle.BOOTSTRAP, bundle.FILE_PROBE,
        bundle.RUNTIME_USE, *(source for source, _names, _prefix in bundle.RUNTIME_CONTROL_SOURCES),
        *(source for source, _names in bundle.HOME_RENAME_SOURCES),
        *bundle.SOURCES,
    ))
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    return names


@pytest.mark.parametrize("vcs_ignore_available", [True, False])
def test_release_sdist_selects_public_roots_without_nested_namesakes(
    tmp_path: Path, vcs_ignore_available: bool, relay_bundle,
) -> None:
    """Use the real backend: a README pattern can also match private READMEs."""
    public = {
        'src/daecore/__init__.py': '',
        'src/daecore/_version.py': "__version__ = '0.2.0'\n",
        'src/daecore/setup/templates/agent.md': 'Public agent template',
        'src/_daecore_entry.py': '',
        'pyproject.toml': (ROOT / 'pyproject.toml').read_text(encoding='utf-8'),
        '.gitignore': (
            (ROOT / '.gitignore').read_text(encoding='utf-8') if vcs_ignore_available else ''
        ),
        'README.md': 'Public readme',
        'LICENSE': 'Public license',
        'NOTICE': 'Public attributions',
        'CHANGELOG.md': 'Public changes',
        'docs/limitations.md': 'Public limitations',
        'docs/guide.md': 'Public documentation',
    }
    private = {
        'tools/local-recovery/README.md',
        'private/LICENSE',
        'private/pyproject.toml',
        'private/src/daecore/secret.py',
        'private/docs/secret.md',
        'docs/master-design/README.md',
        'docs/master-design/specs/data.toml',
        'docs/master-design/archive/notes.txt',
        'docs/development/tests.md',
        'docs/development/nested/data.json',
        'LIMITATIONS.md',
    }
    for name, content in public.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
    for name in private:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('Private material', encoding='utf-8')
    # Local Git excludes are not a distribution boundary for Hatchling.
    local_excludes = tmp_path / '.git/info/exclude'
    local_excludes.parent.mkdir(parents=True)
    local_excludes.write_text('/tools/\n/private/\n', encoding='utf-8')
    relay = _copy_relay_build_inputs(tmp_path, relay_bundle)

    archive, = SdistBuilder(str(tmp_path)).build(directory=str(tmp_path / 'dist'))
    with tarfile.open(archive) as sdist:
        members = {
            member.name.split('/', 1)[1]
            for member in sdist.getmembers() if member.isfile()
        }

    assert set(public) <= members
    assert members == set(public) | relay | {'PKG-INFO'}


def test_distributions_leave_out_evaluation_code(tmp_path: Path, relay_bundle) -> None:
    """Evaluation code sits beside the source tree, so neither archive carries it."""
    files = {
        'src/daecore/__init__.py': '',
        'src/daecore/inference/_scoring/scorer.so': 'Library',
        'src/daecore/inference/_scoring/ettin.onnx': 'Graph',
        'src/daecore/inference/_scoring/ettin-vulkan.onnx': 'Graph',
        'src/daecore/inference/_cuda/libcufft.so': 'Library',
        'src/daecore/inference/_cuda/libcurand.so': 'Library',
        'src/daecore/inference/_cuda/search.onnx': 'Graph',
        'src/daecore/_version.py': "__version__ = '0.2.0'\n",
        'eval/__init__.py': '',
        'eval/memory.py': 'SCORE = 1\n',
        'docs/development/tests.md': 'Development guide',
        'docs/development/nested/rules.md': 'Nested development guide',
        'src/_daecore_entry.py': '',
        'pyproject.toml': (ROOT / 'pyproject.toml').read_text(encoding='utf-8'),
        'README.md': 'Public readme',
        'LICENSE': 'Public license',
        'NOTICE': 'Public attributions',
    }
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')
    _copy_relay_build_inputs(tmp_path, relay_bundle)

    program = 'daecore-relay'
    wheel = relay_build_hook.platform_wheel(
        tmp_path, {'daecore/_relay/daecore-relay': b'fixture', 'daecore/_relay/THIRD-PARTY.txt': b'licenses'},
        tmp_path / 'dist', tag='py3-none-linux_x86_64', program=program,
    )
    sdist, = SdistBuilder(str(tmp_path)).build(directory=str(tmp_path / 'dist'))
    with zipfile.ZipFile(wheel) as archive:
        wheel_names = archive.namelist()
        wheel_metadata = archive.read(next(name for name in wheel_names if name.endswith('/METADATA')))
    with tarfile.open(sdist) as archive:
        sdist_names = [member.name.split('/', 1)[1] for member in archive.getmembers() if member.isfile()]
        member = next(member for member in archive.getmembers() if member.name.endswith('/PKG-INFO'))
        sdist_metadata = archive.extractfile(member).read()
    for metadata in (wheel_metadata, sdist_metadata):
        headers = metadata.split(b'\n\n', 1)[0].splitlines()
        assert b'Author: Tuan Hoang' in headers
        assert b'Maintainer: Tuan Hoang' in headers
        assert not any(line.startswith((b'Author-email:', b'Maintainer-email:')) for line in headers)

    assert 'daecore/__init__.py' in wheel_names and 'src/daecore/__init__.py' in sdist_names
    assert not [name for name in (*wheel_names, *sdist_names)
                if name.startswith(('eval/', 'docs/development/'))]


def test_gpu_wheels_carry_the_graphs_and_only_their_own_libraries(tmp_path, relay_bundle):
    _copy_relay_build_inputs(tmp_path, relay_bundle)
    for name in ('pyproject.toml', 'LICENSE', 'NOTICE', 'README.md', 'src/daecore/_version.py',
                 'src/daecore/__init__.py'):
        (tmp_path / name).write_bytes((ROOT / name).read_bytes())
    package = 'daecore/inference'
    files = {f'{package}/{name}': name.encode() for name in (
        '_scoring/scorer.dll', '_scoring/scorer.so', '_scoring/ettin.onnx', '_scoring/ettin-vulkan.onnx',
        '_cuda/cufft64_11.dll', '_cuda/libcufft.so', '_cuda/libcurand.so', '_cuda/search.onnx')}
    for path, data in files.items():
        (tmp_path / 'src' / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / 'src' / path).write_bytes(data)

    def build(tag):
        program = 'daecore-relay.exe' if tag == 'win_amd64' else 'daecore-relay'
        return relay_build_hook.platform_wheel(
            tmp_path, {f'daecore/_relay/{program}': b'fixture'}, tmp_path / 'dist',
            tag=f'py3-none-{tag}', program=program,
        )

    for tag in ('win_amd64', 'linux_x86_64', 'manylinux_2_28_x86_64', 'macosx_11_0_arm64'):
        extension = '.dll' if tag == 'win_amd64' else '.so'
        wanted = {} if tag.startswith('macosx') else {
            k: v for k, v in files.items() if k.endswith((extension, '.onnx'))
        }
        with zipfile.ZipFile(build(tag)) as wheel:
            assert {k: wheel.read(k) for k in wheel.namelist() if k.startswith(package)} == wanted
    for name, tag in (('_scoring/ettin-vulkan.onnx', 'linux_x86_64'), ('_scoring/scorer.dll', 'win_amd64'),
                      ('_cuda/cufft64_11.dll', 'win_amd64'), ('_scoring/scorer.so', 'manylinux_2_28_x86_64'),
                      ('_cuda/libcurand.so', 'manylinux_2_28_x86_64'), ('_cuda/search.onnx', 'win_amd64')):
        path = tmp_path / 'src' / package / name
        path.unlink()
        with pytest.raises(ValueError, match=f"'{name}'"):
            build(tag)
        path.write_bytes(name.encode())


def test_readme_documents_canonical_install_and_language_limit() -> None:
    text = (ROOT / 'README.md').read_text(encoding='utf-8')

    assert 'uv tool install daecore\ndaecore setup' in text
    assert 'pipx install daecore\ndaecore setup' in text
    assert 'daecore install' not in text
    assert 'English-focused' in text
    assert 'docs/limitations.md' in text
    assert 'huggingface.co/Daecore/embeddinggemma-300m-memory-ft-v2' in text
    assert 'huggingface.co/Daecore/ettin-150m-memory-reranker-ft-v1' in text
