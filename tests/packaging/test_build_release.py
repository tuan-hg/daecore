"""Release-builder payload floor: what a wheel must always carry."""
from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _runtime(build_release, *, drop: str = '') -> list:
    paths = [*build_release.REQUIRED_RUNTIME_FILES, 'daecore/setup/templates/constitution-section.md.tmpl']
    return [build_release.Member(path, 'hash') for path in paths if path != drop]


def test_release_builder_accepts_required_wheel_payload(build_release) -> None:
    assert build_release.require_runtime_payload('wheel', _runtime(build_release)) is None


def test_release_builder_rejects_missing_setup_payload(build_release) -> None:
    runtime = _runtime(build_release, drop='daecore/scripts/mcp_launcher.py')

    with pytest.raises(build_release.ReleaseError) as exc:
        build_release.require_runtime_payload('wheel', runtime)

    assert 'daecore/scripts/mcp_launcher.py' in str(exc.value)


def test_release_builder_rejects_an_empty_payload(build_release) -> None:
    with pytest.raises(build_release.ReleaseError, match='no runtime payload'):
        build_release.require_runtime_payload('wheel', [])


def test_pyproject_still_declares_every_required_runtime_asset(build_release) -> None:
    pyproject = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    assert build_release.require_declarations_cover_required_payload(pyproject) is None
