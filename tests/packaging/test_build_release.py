"""Release-builder payload floor: what a wheel must always carry."""
from __future__ import annotations

import importlib.util
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_build_release():
    spec = importlib.util.spec_from_file_location(
        'daecore_build_release',
        ROOT / 'scripts' / 'build_release.py',
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _runtime(build_release, *, drop: str = '') -> list:
    paths = [*build_release.REQUIRED_RUNTIME_FILES, 'daecore/setup/templates/AGENTS.md.tmpl']
    return [build_release.Member(path, 'hash') for path in paths if path != drop]


def test_release_builder_accepts_required_wheel_payload() -> None:
    build_release = _load_build_release()

    assert build_release.require_runtime_payload('wheel', _runtime(build_release)) is None


def test_release_builder_rejects_missing_setup_payload() -> None:
    build_release = _load_build_release()
    runtime = _runtime(build_release, drop='daecore/scripts/mcp_launcher.py')

    with pytest.raises(build_release.ReleaseError) as exc:
        build_release.require_runtime_payload('wheel', runtime)

    assert 'daecore/scripts/mcp_launcher.py' in str(exc.value)


def test_release_builder_rejects_an_empty_payload() -> None:
    build_release = _load_build_release()

    with pytest.raises(build_release.ReleaseError, match='no runtime payload'):
        build_release.require_runtime_payload('wheel', [])


def test_pyproject_still_declares_every_required_runtime_asset() -> None:
    build_release = _load_build_release()
    pyproject = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    assert build_release.require_declarations_cover_required_payload(pyproject) is None
