from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_default_install_includes_live_reindex_watcher() -> None:
    payload = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))

    assert 'watchdog>=7.1' in payload['dependency-groups']['runtime']
    assert 'optional-dependencies' not in payload['project']
