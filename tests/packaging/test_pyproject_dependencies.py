"""Package metadata checks for runtime dependencies."""
from __future__ import annotations

import tarfile
import tomllib
import zipfile
from pathlib import Path

import pytest
from hatchling.builders.sdist import SdistBuilder
from hatchling.builders.wheel import WheelBuilder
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
        for raw in data['project']['dependencies']
    ]
    mcp = next(dep for dep in dependencies if dep.name == 'mcp')
    (pin,) = mcp.specifier
    assert pin.operator == '==' and Version(pin.version).major == 2
    assert not mcp.specifier.contains('1.29.0')


def test_direct_runtime_imports_are_declared_directly() -> None:
    """Runtime modules must not rely on another package's dependency graph.

    These libraries are imported by Daecore itself.  Keeping them explicit
    prevents an otherwise-compatible MCP, fastembed, or questionary release
    from removing a transitive dependency that the runtime still needs.
    """
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    declared = {
        Requirement(raw).name
        for raw in data['project']['dependencies']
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
        for raw in data['project']['dependencies']
    }

    expected = Requirement(ONNX_RUNTIME_BASE_REQUIREMENT)
    assert dependencies['onnxruntime'].specifier == expected.specifier


def test_rich_is_declared_as_base_runtime_dependency() -> None:
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    deps = data['project']['dependencies']
    assert any(dep.startswith('rich>=') for dep in deps)


def test_native_storage_is_one_pinned_runtime_dependency() -> None:
    """Encryption and keyword search ship together, with no alternate driver."""
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    deps = {Requirement(raw).name: Requirement(raw) for raw in data['project']['dependencies']}
    native = tomllib.loads((ROOT / 'core' / 'Cargo.toml').read_text(encoding='utf-8'))
    assert str(deps['daecore-core'].specifier) == f"=={native['package']['version']}"
    assert {'sqlcipher3', 'sqlcipher3-wheels', 'tantivy'}.isdisjoint(deps)


def test_uv_is_declared_as_base_runtime_dependency() -> None:
    """uv is a base dep so `daecore update` always has the fast hardlink
    installer in the venv, even when the operator has no uv on PATH. The CLI
    and all runtime package installs share that cache without operator setup.
    """
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    deps = data['project']['dependencies']
    assert any(dep.startswith('uv>=') for dep in deps)


def test_sqlcipher_extra_is_retired() -> None:
    """The historical ``[sqlcipher]`` extra used to gate the driver
    behind ``pip install daecore[sqlcipher]``; with the driver promoted
    to a base dep the extra no longer exists.
    """
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    extras = data['project'].get('optional-dependencies', {})
    assert 'sqlcipher' not in extras


def test_retired_optional_runtime_surfaces_are_absent() -> None:
    """GPU runtimes install only through the verified promotion path.

    A package extra lets pip place overlapping ONNX Runtime distributions in
    an undefined order and cannot prove the provider before activation.
    The retired browser UI likewise has no compatibility extra, and the
    training toolchain, which only the evaluation scripts use, is not declared.
    """
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    extras = data['project'].get('optional-dependencies', {})
    assert {'gpu-vulkan', 'gpu-cuda', 'ui', 'training'}.isdisjoint(extras)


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


def test_distributions_leave_out_the_evaluation_package(tmp_path: Path, relay_bundle) -> None:
    """Evaluation code serves source-tree development, so neither archive carries it."""
    files = {
        'src/daecore/__init__.py': '',
        'src/daecore/_version.py': "__version__ = '0.2.0'\n",
        'src/daecore/eval/__init__.py': '',
        'src/daecore/eval/memory.py': 'SCORE = 1\n',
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

    wheel, = WheelBuilder(str(tmp_path)).build(directory=str(tmp_path / 'dist'))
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
                if 'daecore/eval' in name or name.startswith('docs/development/')]


def test_readme_documents_canonical_install_and_language_limit() -> None:
    text = (ROOT / 'README.md').read_text(encoding='utf-8')

    assert 'uv tool install --python 3.13 daecore\ndaecore setup' in text
    assert 'pipx install --python 3.13 --fetch-python=missing daecore\ndaecore setup' in text
    assert 'daecore install' not in text
    assert 'English-focused' in text
    assert 'docs/limitations.md' in text
    assert 'eval/retrieval/cards/embeddinggemma-300m-memory-retriever-v2.md' in text
    assert 'eval/retrieval/cards/ettin-150m-memory-reranker-v1.md' in text
