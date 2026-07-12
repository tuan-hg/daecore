from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_default_install_includes_live_reindex_watcher() -> None:
    payload = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    dependencies = payload['project']['dependencies']
    extras = payload['project']['optional-dependencies']

    assert 'watchdog>=4.0' in dependencies
    assert 'live' not in extras
