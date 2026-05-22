"""Package metadata checks for runtime dependencies."""
from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_rich_is_declared_as_base_runtime_dependency() -> None:
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    deps = data['project']['dependencies']
    assert any(dep.startswith('rich>=') for dep in deps)


def test_canonical_source_paths_json_is_included_in_wheel_artifacts() -> None:
    data = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    artifacts = data['tool']['hatch']['build']['targets']['wheel']['artifacts']
    assert 'src/daecore/setup/canonical_source_paths.json' in artifacts
