"""Package metadata checks for runtime dependencies."""
from __future__ import annotations

import tomllib
from pathlib import Path

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[2]


def test_mcp_v2_is_the_supported_runtime_line() -> None:
    """The server uses MCP v2's MCPServer API, so a fresh resolver must not
    select the incompatible v1 FastMCP package line.
    """
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    dependencies = [
        Requirement(raw)
        for raw in data['project']['dependencies']
    ]
    mcp = next(dep for dep in dependencies if dep.name == 'mcp')
    assert mcp.specifier.contains('2.0.0')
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
    from daecore.inference.accelerator import ONNX_RUNTIME_BASE_REQUIREMENT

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
    native = tomllib.loads((ROOT / 'native' / 'Cargo.toml').read_text(encoding='utf-8'))
    assert str(deps['daecore-core'].specifier) == f"=={native['package']['version']}"
    assert {'sqlcipher3', 'sqlcipher3-wheels', 'tantivy'}.isdisjoint(deps)


def test_uv_is_declared_as_base_runtime_dependency() -> None:
    """uv is a base dep so `daecore update` always has the fast hardlink
    installer in the venv, even when the operator has no uv on PATH. The CLI
    resolves a venv-local uv via `_uv_exe`; shipping it guarantees the
    `incremental · uv` path for every install with zero operator action.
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
    The retired browser UI likewise has no compatibility extra.
    """
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    extras = data['project'].get('optional-dependencies', {})
    assert {'gpu-directml', 'gpu-cuda', 'ui'}.isdisjoint(extras)


def test_canonical_source_paths_json_is_included_in_wheel_artifacts() -> None:
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    artifacts = data['tool']['hatch']['build']['targets']['wheel']['artifacts']
    assert 'src/daecore/setup/canonical_source_paths.json' in artifacts


def test_release_wheel_artifacts_cover_setup_and_launcher() -> None:
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    artifacts = set(data['tool']['hatch']['build']['targets']['wheel']['artifacts'])
    assert {
        'src/daecore/setup/canonical_source_paths.json',
        'src/daecore/setup/templates/**',
        'src/daecore/scripts/**',
    } <= artifacts
    assert not any('/ui/' in artifact for artifact in artifacts)


def test_release_sdist_includes_public_docs_without_ui_artifacts() -> None:
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    sdist = data['tool']['hatch']['build']['targets']['sdist']
    includes = set(sdist['include'])
    assert {
        'src/daecore/**',
        'src/_daecore_entry.py',
        'README.md',
        'LICENSE',
        'CHANGELOG.md',
        'LIMITATIONS.md',
        'docs/**',
    } <= includes
    assert 'artifacts' not in sdist


def test_readme_documents_canonical_install_and_language_limit() -> None:
    text = (ROOT / 'README.md').read_text(encoding='utf-8')

    assert 'pipx upgrade --install daecore' in text
    assert 'pipx install daecore' not in text
    assert 'daecore update' in text
    assert 'daecore install --host detected --yes' in text
    assert 'Language note: the release uses the fine-tuned Gemma embedder and Ettin' in text
    assert 'English-focused' in text
    assert 'daecore/embeddinggemma-300m-memory-ft-v1' in text
    assert 'daecore/ettin-150m-memory-reranker-ft-v1' in text
