"""Release-builder packaging guardrails."""
from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_build_release():
    spec = importlib.util.spec_from_file_location(
        'daecore_build_release',
        ROOT / 'scripts' / 'build_release.py',
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_wheel(path: Path, names: list[str]) -> None:
    with zipfile.ZipFile(path, 'w') as zf:
        for name in names:
            zf.writestr(name, 'x')


def test_release_builder_accepts_required_wheel_payload(tmp_path: Path) -> None:
    build_release = _load_build_release()
    wheel = tmp_path / 'daecore-0.0.0-py3-none-any.whl'
    _write_wheel(
        wheel,
        [
            'daecore/setup/canonical_source_paths.json',
            'daecore/setup/templates/AGENTS.md.tmpl',
            'daecore/scripts/mcp_launcher.py',
            'daecore/ui/static/dist/index.html',
        ],
    )

    assert build_release._require_wheel_payload(wheel) == 1


def test_release_builder_rejects_missing_setup_payload(tmp_path: Path) -> None:
    build_release = _load_build_release()
    wheel = tmp_path / 'daecore-0.0.0-py3-none-any.whl'
    _write_wheel(
        wheel,
        [
            'daecore/setup/canonical_source_paths.json',
            'daecore/setup/templates/AGENTS.md.tmpl',
            'daecore/ui/static/dist/index.html',
        ],
    )

    with pytest.raises(SystemExit) as exc:
        build_release._require_wheel_payload(wheel)

    assert 'daecore/scripts/mcp_launcher.py' in str(exc.value)
